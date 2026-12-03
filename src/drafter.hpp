#pragma once
// Block-diffusion speculative drafters (DSpark, DSpine, DFlash2) loaded from a
// sidecar GGUF and executed on the engine's backend against captured target
// hidden states.
#include "internal.hpp"

#include <map>
#include <string>
#include <vector>

namespace tidal {

enum class MarkovHeadType { Vanilla, Gated, RNN };

struct DrafterConfig {
    DrafterType type = DrafterType::Auto;
    std::string arch;
    int layers = 0, hidden = 0, ffn = 0, q_heads = 0, kv_heads = 0, head_dim = 0;
    int vocab = 0, draft_vocab = 0, context = 0;
    int block_size = 0, mask_token_id = -1, sliding_window = 0;
    float eps = 1e-6f, rope_base = 10000000.0f;
    bool causal_block = false;
    std::vector<int> target_layers; // 0-based target layer indices

    // DSpark
    MarkovHeadType markov_type = MarkovHeadType::Vanilla;
    int markov_rank = 0;
    bool sample_from_anchor = true;
    bool has_confidence_head = false;
    bool has_mask_embd = false;
    float confidence_threshold = 0.0f;

    // DFlash2
    int conv_kernel_size = 0, conv_group_size = 0;
    int selector_rank = 0, selector_top_k = 0;

    // DSpine
    int bridge_code_size = 0, bridge_rank = 0, head_topk = 0;
    float bridge_eps = 1e-6f;
};

class BlockDrafter {
public:
    BlockDrafter(const std::string & path, const Options & options, const Config & target,
                 ggml_backend_t backend, ggml_tensor * target_embd, ggml_tensor * target_head);
    ~BlockDrafter();
    BlockDrafter(const BlockDrafter &) = delete;
    BlockDrafter & operator=(const BlockDrafter &) = delete;

    const DrafterConfig & config() const { return config_; }
    const std::vector<int> & target_layers() const { return config_.target_layers; }
    // Slot index in [0, target_layers.size()) if `layer` is captured, else -1.
    int target_slot(int layer) const;
    DrafterInfo info() const;
    void placements(std::vector<TensorPlacement> & out) const;
    int synced_positions() const { return synced_; }

    void reset();
    void truncate(int positions);
    // Projects concatenated target hidden states [target_layers * hidden, count]
    // for positions [first, first + count) and appends their K/V to the drafter
    // cache.
    void append_context(ggml_tensor * features, int first, int count,
                        Statistics & stats, Profiler & profiler);
    // Produces up to `count` greedy draft tokens following `anchor_token` (the
    // sampled, not-yet-consumed token at position `synced_`).
    std::vector<int32_t> draft(int32_t anchor_token, int count,
                               Statistics & stats, Profiler & profiler);

private:
    DrafterConfig config_;
    ggml_backend_t backend_ = nullptr;
    bool gpu_ = false;
    ggml_tensor * target_embd_ = nullptr;
    ggml_tensor * target_head_ = nullptr;

    Context weights_ctx_{nullptr, ggml_free};
    Buffer weights_{nullptr, ggml_backend_buffer_free};
    std::map<std::string, ggml_tensor *> tensors_;
    std::vector<std::string> order_;
    std::map<int, int> layer_to_slot_;

    Context kv_ctx_{nullptr, ggml_free};
    Buffer kv_buffer_{nullptr, ggml_backend_buffer_free};
    std::vector<ggml_tensor *> kv_keys_, kv_values_;
    int synced_ = 0;
    int kv_capacity_ = 0;

    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator_{nullptr, ggml_gallocr_free};
    uint64_t parameters_ = 0, weight_bytes_ = 0, kv_bytes_ = 0;

    int attn_dim() const { return config_.head_dim <= 64 ? 64 : config_.head_dim <= 128 ? 128 : 256; }
    ggml_tensor * at(const std::string & name) const;
    ggml_tensor * opt(const std::string & name) const;
    ggml_tensor * tok_embd() const;
    ggml_tensor * lm_head() const;

    std::vector<int32_t> draft_dspark(int32_t anchor_token, int count, Statistics & stats, Profiler & profiler);
    std::vector<int32_t> draft_dflash2(int32_t anchor_token, int count, Statistics & stats, Profiler & profiler);
    std::vector<int32_t> draft_dspine(int32_t anchor_token, int count, Statistics & stats, Profiler & profiler);
};

} // namespace tidal
