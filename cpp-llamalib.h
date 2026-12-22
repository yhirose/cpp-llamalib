//
//  cpp-llamalib.h
//
//  Copyright (c) 2026 Yuji Hirose. All rights reserved.
//  MIT License
//

#ifndef CPP_LLAMALIB_H
#define CPP_LLAMALIB_H

#include "llama.h"
#include "llama-cpp.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace llamalib {

namespace detail {
inline std::atomic<int> &backend_refcount() {
  static std::atomic<int> count{0};
  return count;
}
inline void backend_init() {
  if (backend_refcount().fetch_add(1) == 0) { llama_backend_init(); }
}
inline void backend_free() {
  if (backend_refcount().fetch_sub(1) == 1) { llama_backend_free(); }
}

// llama.cpp's pick for a model given no device list (llama_model_load_from_file_impl;
// no public call returns it, so it is copied here and the tests compare it with
// what llama.cpp logs): every discrete GPU, one per device id, else the
// integrated GPUs of the first backend that has any. RPC servers, which it
// would put first, are left out.
inline std::vector<ggml_backend_dev_t> default_gpus() {
  std::vector<ggml_backend_dev_t> gpus, igpus;
  std::vector<std::string> ids;  // gpus' device ids, "" when a device has none
  for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
    auto dev = ggml_backend_dev_get(i);
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto type = ggml_backend_dev_type(dev);
    if (type == GGML_BACKEND_DEVICE_TYPE_GPU) {
      if (std::string_view(ggml_backend_reg_name(reg)) == "RPC") { continue; }
      ggml_backend_dev_props props;
      ggml_backend_dev_get_props(dev, &props);
      std::string id = props.device_id ? props.device_id : "";
      if (id.empty() || std::find(ids.begin(), ids.end(), id) == ids.end()) {
        gpus.push_back(dev);
        ids.push_back(std::move(id));
      }
    } else if (type == GGML_BACKEND_DEVICE_TYPE_IGPU &&
               (igpus.empty() || reg == ggml_backend_dev_backend_reg(igpus.back()))) {
      igpus.push_back(dev);
    }
  }
  return gpus.empty() ? igpus : gpus;
}
} // namespace detail

// Everything this library throws is an Error, which is a std::runtime_error.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// The model file could not be loaded, or a context could not be made for it.
struct ModelLoadError : Error {
  using Error::Error;
};
// The prompt, with the tokens asked for, does not fit the context.
struct ContextOverflowError : Error {
  using Error::Error;
};
// The model's chat template could not be applied (see Options::strict_chat_template).
struct TemplateError : Error {
  using Error::Error;
};
// llama_decode failed.
struct DecodeError : Error {
  using Error::Error;
};

// Callback to stream tokens during generation. Return false to stop early.
using StreamCallback = std::function<bool(std::string_view token)>;

// Callback to configure the sampler chain. Receives an empty chain;
// add samplers (e.g. temp, dist, penalties) as needed.
using SamplerConfig = std::function<void(llama_sampler *chain)>;

struct Message {
  std::string role;
  std::string content;
};

struct GenerateOptions {
  int max_tokens = -1;
  std::string grammar;       // GBNF grammar string (empty = no constraint)
  std::string grammar_root;  // Root rule name (default "root")
  std::vector<std::string> stop;  // Stop sequences (generation stops when any appears)
  // For this call only. With either of these, the call samples with a chain of
  // its own (temperature, then a seeded draw) in place of the one the model was
  // made with; the temperature then defaults to Options::temperature.
  std::optional<float> temperature;
  std::optional<uint32_t> seed;
  // For this call only: the whole sampler chain, as Options::sampler_config.
  // It wins over temperature and seed.
  SamplerConfig sampler_config = nullptr;
  // Start from an empty cache. A prompt the cache already holds is decoded
  // again from its last token alone, which can differ in the last digits from
  // decoding it whole; with false, the same prompt and settings give the same
  // text however many calls came before.
  bool reuse_cache = true;
};

struct Options {
  int n_gpu_layers = 99;
  int n_ctx = 2048;
  float temperature = 0.3f;
  int n_slots = 1;
  SamplerConfig sampler_config = nullptr;
  // The GPUs the model may use, in order; an empty list keeps it on the CPU.
  // Unset, the ones llama.cpp would pick by itself (see Llama::devices()).
  std::optional<std::vector<ggml_backend_dev_t>> devices;
  // Throw TemplateError when the chat template cannot be applied, instead of
  // joining the messages' contents as they are.
  bool strict_chat_template = false;
  // Tokens decoded at a time (0 = llama.cpp's default). A longer prompt is
  // decoded in pieces of this size.
  int n_batch = 0;
};

// Why a generation ended.
enum class FinishReason {
  end,      // the model produced an end-of-generation token
  length,   // max_tokens (or the context) ran out
  stop,     // a stop sequence appeared; it is not in the text
  aborted,  // the stream callback returned false
};

struct Result {
  std::string text;
  FinishReason finish = FinishReason::end;
  int prompt_tokens = 0;      // the prompt's tokens, whether or not the cache held them
  int completion_tokens = 0;  // tokens generated, not counting the end-of-generation token
};

class ChatSession;

class Llama {
public:
  Llama(const std::string &model_path, const Options &params = {})
      : params_(params) {
    detail::backend_init();

    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = params.n_gpu_layers;
    // A null-terminated list of the devices the model may use; the CPU is
    // always available, so an empty list keeps the model off the GPUs.
    devices_ = params.devices ? *params.devices : detail::default_gpus();
    std::vector<ggml_backend_dev_t> device_list = devices_;
    device_list.push_back(nullptr);
    model_params.devices = device_list.data();
    model_ = llama_model_ptr{
        llama_model_load_from_file(model_path.c_str(), model_params)};
    if (!model_) { throw ModelLoadError("Failed to load model"); }

    for (auto i = 0; i < params.n_slots; i++) {
      auto ctx_params = llama_context_default_params();
      ctx_params.n_ctx = params.n_ctx;
      if (params.n_batch > 0) { ctx_params.n_batch = params.n_batch; }
      auto ctx =
          llama_context_ptr{llama_init_from_model(model_.get(), ctx_params)};
      if (!ctx) { throw ModelLoadError("Failed to create context"); }
      n_ctx_ = static_cast<int>(llama_n_ctx(ctx.get()));
      n_batch_ = static_cast<int>(llama_n_batch(ctx.get()));

      auto smpl = llama_sampler_ptr{
          llama_sampler_chain_init(llama_sampler_chain_default_params())};
      if (params.sampler_config) {
        params.sampler_config(smpl.get());
      } else {
        llama_sampler_chain_add(smpl.get(),
                                llama_sampler_init_temp(params.temperature));
        llama_sampler_chain_add(smpl.get(),
                                llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
      }

      slots_.push({std::move(ctx), std::move(smpl)});
    }
  }

  ~Llama() {
    if (model_) { detail::backend_free(); }
  }

  Llama(const Llama &) = delete;
  Llama &operator=(const Llama &) = delete;

  Llama(Llama &&other) noexcept
      : params_(other.params_),
        n_ctx_(other.n_ctx_),
        n_batch_(other.n_batch_),
        devices_(std::move(other.devices_)),
        model_(std::move(other.model_)),
        slots_(std::move(other.slots_)) {}

  Llama &operator=(Llama &&other) noexcept {
    if (this != &other) {
      // Destroy slots before model (contexts reference the model).
      slots_ = {};
      if (model_) { detail::backend_free(); }
      model_.reset();
      params_ = other.params_;
      n_ctx_ = other.n_ctx_;
      n_batch_ = other.n_batch_;
      devices_ = std::move(other.devices_);
      model_ = std::move(other.model_);
      slots_ = std::move(other.slots_);
    }
    return *this;
  }

  // The model, for what this library does not wrap. The contexts are not
  // offered: each belongs to a slot that a running call holds.
  const llama_model *model() const { return model_.get(); }

  // The context size the model got, which llama.cpp may round up from
  // Options::n_ctx.
  int n_ctx() const { return n_ctx_; }

  // Tokens decoded at a time, as the context has it.
  int n_batch() const { return n_batch_; }

  // The GPUs the model was given (Options::devices, or llama.cpp's own pick
  // resolved before the load, so never a guess); empty when it is on the CPU only.
  const std::vector<ggml_backend_dev_t> &devices() const { return devices_; }

  // The text, and how the generation ended. With a callback, the text is
  // streamed to it as well.
  Result complete(const std::string &prompt, const GenerateOptions &opts = {},
                  const StreamCallback &callback = nullptr) {
    auto guard = slot_guard();
    return run_inference(guard.slot, prompt, opts, callback);
  }

  Result chat_complete(const std::vector<Message> &messages,
                       const GenerateOptions &opts = {},
                       const StreamCallback &callback = nullptr) {
    return complete(format_chat(messages), opts, callback);
  }

  std::string generate(const std::string &prompt,
                       const GenerateOptions &opts = {}) {
    return complete(prompt, opts).text;
  }

  void generate(const std::string &prompt, const StreamCallback &callback) {
    generate(prompt, {}, callback);
  }

  void generate(const std::string &prompt, const GenerateOptions &opts,
                const StreamCallback &callback) {
    complete(prompt, opts, callback);
  }

  std::vector<llama_token> tokenize(const std::string &text) const {
    auto vocab = llama_model_get_vocab(model_.get());
    return tokenize_text(vocab, text);
  }

  size_t token_count(const std::string &text) const {
    return tokenize(text).size();
  }

  // The prompt the model's chat template makes of the messages, ready for
  // generate or token_count.
  std::string format_chat(const std::vector<Message> &messages) const {
    return apply_chat_template(messages);
  }

  inline ChatSession session(const std::string &system_prompt = "");

  void clear_cache() {
    std::lock_guard lock(mutex_);
    auto n = slots_.size();
    for (size_t i = 0; i < n; i++) {
      auto slot = std::move(slots_.front());
      slots_.pop();
      llama_memory_clear(llama_get_memory(slot.ctx.get()), true);
      slot.cached_tokens.clear();
      slots_.push(std::move(slot));
    }
  }

  std::string chat(const std::string &message,
                   const GenerateOptions &opts = {}) {
    return chat(std::vector<Message>{{"user", message}}, opts);
  }

  void chat(const std::string &message, const StreamCallback &callback) {
    chat(std::vector<Message>{{"user", message}}, callback);
  }

  void chat(const std::string &message, const GenerateOptions &opts,
            const StreamCallback &callback) {
    chat(std::vector<Message>{{"user", message}}, opts, callback);
  }

  std::string chat(const std::vector<Message> &messages,
                   const GenerateOptions &opts = {}) {
    return chat_complete(messages, opts).text;
  }

  void chat(const std::vector<Message> &messages,
            const StreamCallback &callback) {
    chat(messages, {}, callback);
  }

  void chat(const std::vector<Message> &messages, const GenerateOptions &opts,
            const StreamCallback &callback) {
    chat_complete(messages, opts, callback);
  }

private:
  struct Slot {
    llama_context_ptr ctx;
    llama_sampler_ptr smpl;
    std::vector<llama_token> cached_tokens;
  };

  struct SlotGuard {
    Slot slot;
    Llama &owner;
    explicit SlotGuard(Llama &o) : slot(o.acquire_slot()), owner(o) {}
    ~SlotGuard() { owner.release_slot(std::move(slot)); }
    SlotGuard(const SlotGuard &) = delete;
    SlotGuard &operator=(const SlotGuard &) = delete;
  };

  SlotGuard slot_guard() { return SlotGuard(*this); }

  Slot acquire_slot() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return !slots_.empty(); });
    auto slot = std::move(slots_.front());
    slots_.pop();
    return slot;
  }

  void release_slot(Slot slot) {
    std::lock_guard lock(mutex_);
    slots_.push(std::move(slot));
    cv_.notify_one();
  }

  static std::vector<llama_token> tokenize_text(const llama_vocab *vocab,
                                                  const std::string &text) {
    std::vector<llama_token> tokens(text.size() + 16);
    auto n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), tokens.data(),
                            static_cast<int32_t>(tokens.size()), true, true);
    if (n < 0) {
      tokens.resize(static_cast<size_t>(-n));
      n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), tokens.data(),
                          static_cast<int32_t>(tokens.size()), true, true);
      if (n < 0) {
        throw Error("Failed to tokenize text");
      }
    }
    tokens.resize(static_cast<size_t>(n));
    return tokens;
  }

  static std::string concat_contents(const std::vector<Message> &messages) {
    size_t total = 0;
    for (const auto &m : messages) { total += m.content.size(); }
    std::string result;
    result.reserve(total);
    for (const auto &m : messages) { result += m.content; }
    return result;
  }

  std::string apply_chat_template(const std::vector<Message> &messages) const {
    // Falls back to raw concatenation if the model has no chat template, or
    // throws when Options::strict_chat_template asks for that.
    auto fallback = [&](const char *why) {
      if (params_.strict_chat_template) { throw TemplateError(why); }
      return concat_contents(messages);
    };

    auto tmpl = llama_model_chat_template(model_.get(), nullptr);
    if (!tmpl) { return fallback("The model has no chat template"); }

    std::vector<llama_chat_message> chat_msgs;
    chat_msgs.reserve(messages.size());
    for (const auto &m : messages) {
      chat_msgs.push_back({m.role.c_str(), m.content.c_str()});
    }

    auto len = llama_chat_apply_template(
        tmpl, chat_msgs.data(), chat_msgs.size(), true, nullptr, 0);
    if (len < 0) { return fallback("The chat template is not one this library can apply"); }

    std::string formatted(static_cast<size_t>(len), '\0');
    auto written = llama_chat_apply_template(
        tmpl, chat_msgs.data(), chat_msgs.size(), true, formatted.data(),
        static_cast<int32_t>(formatted.size()));
    if (written < 0) { return fallback("The chat template could not be applied"); }
    formatted.resize(static_cast<size_t>(written));
    return formatted;
  }

  Result run_inference(Slot &slot, const std::string &prompt,
                       const GenerateOptions &opts,
                       const StreamCallback &callback) {
    // The sampler for this call: the slot's own, unless the call brings one.
    llama_sampler_ptr own;
    llama_sampler *smpl = slot.smpl.get();
    if (opts.sampler_config || opts.temperature || opts.seed) {
      own = llama_sampler_ptr{
          llama_sampler_chain_init(llama_sampler_chain_default_params())};
      if (opts.sampler_config) {
        opts.sampler_config(own.get());
      } else {
        llama_sampler_chain_add(
            own.get(), llama_sampler_init_temp(
                           opts.temperature.value_or(params_.temperature)));
        llama_sampler_chain_add(
            own.get(),
            llama_sampler_init_dist(opts.seed.value_or(LLAMA_DEFAULT_SEED)));
      }
      smpl = own.get();
    }
    llama_sampler_reset(smpl);
    auto vocab = llama_model_get_vocab(model_.get());

    auto tokens = tokenize_text(vocab, prompt);

    Result result;
    result.prompt_tokens = static_cast<int>(tokens.size());

    auto n_ctx = llama_n_ctx(slot.ctx.get());
    auto max_tokens = opts.max_tokens;
    if (max_tokens < 0) {
      // -1 means generate until EOS or context limit
      max_tokens = static_cast<int>(n_ctx - tokens.size());
      if (max_tokens <= 0) {
        throw ContextOverflowError(
            "Prompt too long: " + std::to_string(tokens.size()) +
            " prompt tokens fills the entire context of " +
            std::to_string(n_ctx));
      }
    } else if (tokens.size() + max_tokens > n_ctx) {
      throw ContextOverflowError(
          "Prompt too long: " + std::to_string(tokens.size()) +
          " prompt tokens + " + std::to_string(max_tokens) +
          " max_tokens exceeds context size " + std::to_string(n_ctx));
    }

    if (!opts.reuse_cache) { slot.cached_tokens.clear(); }

    // KV cache reuse: find common prefix with cached tokens
    size_t prefix_len = 0;
    {
      auto limit = std::min(slot.cached_tokens.size(), tokens.size());
      while (prefix_len < limit &&
             slot.cached_tokens[prefix_len] == tokens[prefix_len]) {
        ++prefix_len;
      }
    }

    // Always re-decode at least the last prompt token to get fresh logits
    if (prefix_len > 0 && prefix_len == tokens.size()) {
      --prefix_len;
    }

    if (prefix_len == 0) {
      llama_memory_clear(llama_get_memory(slot.ctx.get()), true);
    } else {
      // Remove everything after prefix (stale prompt tokens + generated tokens)
      llama_memory_seq_rm(llama_get_memory(slot.ctx.get()), 0,
                          static_cast<llama_pos>(prefix_len), -1);
    }

    // A batch holds at most n_batch tokens; llama.cpp aborts on a longer one.
    const size_t piece_size = std::max<size_t>(1, llama_n_batch(slot.ctx.get()));
    for (size_t at = prefix_len; at < tokens.size(); at += piece_size) {
      auto n = static_cast<int32_t>(std::min(piece_size, tokens.size() - at));
      const auto batch = llama_batch_ext_ptr(llama_batch_ext_init(slot.ctx.get()));
      const auto pos_0 = llama_memory_seq_pos_max(llama_get_memory(slot.ctx.get()), 0) + 1;
      for (auto ix = 0; ix < n; ++ix) {
        const auto pos = pos_0 + ix;
        llama_batch_ext_set_pos(batch.get(), llama_batch_ext_add_token(batch.get(), 0, tokens[at + ix]), &pos);
      }
      llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
      if (llama_process(slot.ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw DecodeError("llama_decode failed on prompt");
      }
    }
    slot.cached_tokens = std::move(tokens);

    // Grammar sampler is inserted at position 0 (before temp/dist)
    bool has_grammar = !opts.grammar.empty();
    if (has_grammar) {
      auto root =
          opts.grammar_root.empty() ? "root" : opts.grammar_root.c_str();
      auto *grammar =
          llama_sampler_init_grammar(vocab, opts.grammar.c_str(), root);
      auto n_samplers = llama_sampler_chain_n(smpl);
      std::vector<llama_sampler *> existing;
      for (int si = n_samplers - 1; si >= 0; --si) {
        existing.push_back(llama_sampler_chain_remove(smpl, si));
      }
      llama_sampler_chain_add(smpl, grammar);
      for (auto it = existing.rbegin(); it != existing.rend(); ++it) {
        llama_sampler_chain_add(smpl, *it);
      }
    }

    struct GrammarGuard {
      llama_sampler *chain;
      bool active;
      ~GrammarGuard() {
        if (active) {
          auto *removed = llama_sampler_chain_remove(chain, 0);
          llama_sampler_free(removed);
        }
      }
    } grammar_guard{smpl, has_grammar};

    // Compute the max length among stop sequences for buffer management
    size_t max_stop_len = 0;
    for (const auto &s : opts.stop) {
      if (s.size() > max_stop_len) max_stop_len = s.size();
    }
    bool has_stop = max_stop_len > 0;

    // Text goes into the result, and to the callback when there is one.
    auto emit = [&](std::string_view s) {
      result.text.append(s);
      return callback ? callback(s) : true;
    };

    std::string pending;  // Buffer for partial stop-sequence matching
    std::string piece;
    result.finish = FinishReason::length;  // unless something below ends it
    for (auto i = 0; i < max_tokens; i++) {
      auto new_token = llama_sampler_sample(smpl, slot.ctx.get(), -1);
      if (llama_vocab_is_eog(vocab, new_token)) {
        result.finish = FinishReason::end;
        break;
      }

      char buf[256];
      auto len =
          llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, true);
      if (len < 0) {
        piece.resize(static_cast<size_t>(-len));
        len = llama_token_to_piece(vocab, new_token, piece.data(),
                                   static_cast<int32_t>(piece.size()), 0, true);
      }
      if (len <= 0) continue;
      result.completion_tokens++;

      std::string_view sv = (len <= static_cast<int>(sizeof(buf)))
                                 ? std::string_view(buf, static_cast<size_t>(len))
                                 : std::string_view(piece.data(), static_cast<size_t>(len));

      if (has_stop) {
        pending.append(sv);

        // Check for complete stop sequence match
        bool found_stop = false;
        for (const auto &s : opts.stop) {
          if (s.empty()) continue;
          auto pos = pending.find(s);
          if (pos != std::string::npos) {
            // Emit text before the stop sequence
            auto before = std::string_view(pending.data(), pos);
            if (!before.empty()) emit(before);
            found_stop = true;
            break;
          }
        }
        if (found_stop) {
          pending.clear();
          result.finish = FinishReason::stop;
          break;
        }

        // Flush confirmed-safe bytes that can't be part of a stop sequence
        if (pending.size() > max_stop_len) {
          auto safe = pending.size() - max_stop_len;
          auto flushed = std::string_view(pending.data(), safe);
          if (!emit(flushed)) {
            pending.clear();
            result.finish = FinishReason::aborted;
            break;
          }
          pending.erase(0, safe);
        }
      } else if (!emit(sv)) {
        result.finish = FinishReason::aborted;
        break;
      }

      const auto batch = llama_batch_ext_ptr(llama_batch_ext_init(slot.ctx.get()));
      const auto pos_0 = llama_memory_seq_pos_max(llama_get_memory(slot.ctx.get()), 0) + 1;
      llama_batch_ext_set_pos(batch.get(), llama_batch_ext_add_token(batch.get(), 0, new_token), &pos_0);
      llama_batch_ext_set_output_logits(batch.get(), 0, true);
      if (llama_process(slot.ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
         throw DecodeError("llama_decode failed during generation");
      }
    }

    // Flush remaining pending buffer (no stop sequence matched)
    if (!pending.empty()) { emit(pending); }

    return result;
  }

  Options params_;
  int n_ctx_ = 0;
  int n_batch_ = 0;
  std::vector<ggml_backend_dev_t> devices_;
  llama_model_ptr model_;
  std::queue<Slot> slots_;
  std::mutex mutex_;
  std::condition_variable cv_;
};

class ChatSession {
public:
  ChatSession(Llama &llm, const std::string &system_prompt = "")
      : llm_(llm) {
    if (!system_prompt.empty()) {
      history_.push_back({"system", system_prompt});
    }
  }

  std::string say(const std::string &message,
                  const GenerateOptions &opts = {}) {
    return say_impl(message, [&] { return llm_.chat(history_, opts); });
  }

  void say(const std::string &message, const StreamCallback &callback) {
    say(message, {}, callback);
  }

  void say(const std::string &message, const GenerateOptions &opts,
           const StreamCallback &callback) {
    say_impl(message, [&] {
      std::string reply;
      llm_.chat(history_, opts, [&](std::string_view token) {
        reply += token;
        return callback(token);
      });
      return reply;
    });
  }

  const std::vector<Message> &history() const { return history_; }

  void clear() {
    std::string system_prompt;
    if (!history_.empty() && history_.front().role == "system") {
      system_prompt = std::move(history_.front().content);
    }
    history_.clear();
    if (!system_prompt.empty()) {
      history_.push_back({"system", system_prompt});
    }
  }

private:
  template <typename ChatFn>
  std::string say_impl(const std::string &message, ChatFn &&chat_fn) {
    history_.push_back({"user", message});
    try {
      auto reply = chat_fn();
      history_.push_back({"assistant", reply});
      return reply;
    } catch (...) {
      history_.pop_back();
      throw;
    }
  }

  Llama &llm_;
  std::vector<Message> history_;
};

inline ChatSession Llama::session(const std::string &system_prompt) {
  return ChatSession(*this, system_prompt);
}

} // namespace llamalib

#endif // CPP_LLAMALIB_H
