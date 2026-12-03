#include "drafter.hpp"
#include "profiler.hpp"
#include "ggml-cpu.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

namespace tidal {
namespace {

using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

const gguf_context * gguf_ptr(const Gguf & f) { return f.get(); }

int64_t find_key(const gguf_context * f, const std::string & name) {
    return gguf_find_key(f, name.c_str());
}

int64_t find_key_any(const gguf_context * f, const std::string & primary, const std::string & fallback = {}) {
    if (const auto id = find_key(f, primary); id >= 0) return id;
    if (!fallback.empty()) return find_key(f, fallback);
    return -1;
}

std::string key_string(const gguf_context * f, const std::string & name, const std::string & fallback = {}) {
    const auto id = find_key_any(f, name, fallback);
    if (id < 0 || gguf_get_kv_type(f, id) != GGUF_TYPE_STRING) return {};
    return gguf_get_val_str(f, id);
}

int64_t key_int(const gguf_context * f, const std::string & name, int64_t fallback_val,
                const std::string & alt_key = {}) {
    const auto id = find_key_any(f, name, alt_key);
    if (id < 0) return fallback_val;
    switch (gguf_get_kv_type(f, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(f, id);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(f, id);
        case GGUF_TYPE_UINT64: return int64_t(gguf_get_val_u64(f, id));
        case GGUF_TYPE_INT64:  return gguf_get_val_i64(f, id);
        default: throw std::invalid_argument("Expected integer GGUF metadata key: " + name);
    }
}

int64_t key_int_req(const gguf_context * f, const std::string & name, const std::string & alt_key = {}) {
    const auto id = find_key_any(f, name, alt_key);
    if (id < 0) throw std::invalid_argument("Drafter GGUF lacks required metadata key: " + name);
    return key_int(f, name, 0, alt_key);
}

float key_float(const gguf_context * f, const std::string & name, float fallback_val,
                const std::string & alt_key = {}) {
    const auto id = find_key_any(f, name, alt_key);
    if (id < 0) return fallback_val;
    switch (gguf_get_kv_type(f, id)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(f, id);
        case GGUF_TYPE_FLOAT64: return float(gguf_get_val_f64(f, id));
        default: throw std::invalid_argument("Expected float GGUF metadata key: " + name);
    }
}

bool key_bool(const gguf_context * f, const std::string & name, bool fallback_val,
              const std::string & alt_key = {}) {
    const auto id = find_key_any(f, name, alt_key);
    if (id < 0) return fallback_val;
    if (gguf_get_kv_type(f, id) != GGUF_TYPE_BOOL)
        throw std::invalid_argument("Expected bool GGUF metadata key: " + name);
    return gguf_get_val_bool(f, id);
}

std::vector<int> key_int_array(const gguf_context * f, const std::string & name, const std::string & alt_key = {}) {
    const auto id = find_key_any(f, name, alt_key);
    if (id < 0) throw std::invalid_argument("Drafter GGUF lacks required array metadata key: " + name);
    if (gguf_get_kv_type(f, id) != GGUF_TYPE_ARRAY)
        throw std::invalid_argument("Expected array GGUF metadata key: " + name);
    const size_t n = gguf_get_arr_n(f, id);
    const auto elem = gguf_get_arr_type(f, id);
    std::vector<int> out;
    out.reserve(n);
    if (elem == GGUF_TYPE_INT32) {
        const auto * p = static_cast<const int32_t *>(gguf_get_arr_data(f, id));
        for (size_t i = 0; i < n; ++i) out.push_back(int(p[i]));
    } else if (elem == GGUF_TYPE_UINT32) {
        const auto * p = static_cast<const uint32_t *>(gguf_get_arr_data(f, id));
        for (size_t i = 0; i < n; ++i) out.push_back(int(p[i]));
    } else if (elem == GGUF_TYPE_INT64) {
        const auto * p = static_cast<const int64_t *>(gguf_get_arr_data(f, id));
        for (size_t i = 0; i < n; ++i) out.push_back(int(p[i]));
    } else if (elem == GGUF_TYPE_UINT64) {
        const auto * p = static_cast<const uint64_t *>(gguf_get_arr_data(f, id));
        for (size_t i = 0; i < n; ++i) out.push_back(int(p[i]));
    } else {
        throw std::invalid_argument("Unsupported integer array type for GGUF key: " + name);
    }
    return out;
}

Context make_ctx(size_t bytes) {
    Context c(ggml_init({bytes, nullptr, true}), ggml_free);
    if (!c) throw std::runtime_error("Cannot initialize drafter ggml context");
    return c;
}

bool native_matrix(ggml_backend_t backend, const ggml_tensor * stored, int64_t cols) {
    if (stored->type == GGML_TYPE_F32) return true;
    auto probe = make_ctx(16 * 1024);
    auto * w = ggml_new_tensor_2d(probe.get(), stored->type, cols, stored->ne[1]);
    auto * x = ggml_new_tensor_1d(probe.get(), GGML_TYPE_F32, cols);
    auto * mm = ggml_mul_mat(probe.get(), w, x);
    ggml_prec_set_acc(mm, GGML_PREC_F32);
    return ggml_backend_supports_op(backend, mm);
}

ggml_tensor * draft_mm(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x) {
    auto * out = ggml_mul_mat(ctx, w, x);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

ggml_tensor * draft_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

ggml_tensor * draft_rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pos,
                         int head_dim, int context, float rope_base) {
    return ggml_rope_ext(ctx, x, pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                         context, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

// DFlash2 grouped dynamic causal convolution over a single draft block of length
// `block_size`. `hidden` is [H, B], `dynamic` is [2 * K * G, B], `base` is [H, K, 2],
// and `side` is 0 (pre-sublayer) or 1 (post-sublayer).
ggml_tensor * build_dflash2_conv(ggml_context * ctx, ggml_tensor * hidden, ggml_tensor * dynamic,
                                 ggml_tensor * base, int side, int kernel_size, int group_size) {
    const int64_t H = hidden->ne[0];
    const int64_t B = hidden->ne[1];
    const int64_t G = H / group_size;
    if (!ggml_is_contiguous(hidden)) hidden = ggml_cont_2d(ctx, hidden, H, B);
    if (!ggml_is_contiguous(dynamic)) dynamic = ggml_cont_2d(ctx, dynamic, dynamic->ne[0], B);

    // dynamic: [G, K, 2, B] -> take slice `side` -> [G, K, B] -> broadcast across group_size -> [group_size, G, K, B]
    auto * coeffs = ggml_reshape_4d(ctx, dynamic, G, kernel_size, 2, B);
    auto * coeffs_side = ggml_cont(ctx, ggml_view_3d(ctx, coeffs, G, kernel_size, B,
        coeffs->nb[1], coeffs->nb[3], size_t(side) * coeffs->nb[2]));
    auto * coeff_all = ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, coeffs_side, 1, G, kernel_size, B),
        group_size, G, kernel_size, B);
    auto * base_side = ggml_reshape_4d(ctx,
        ggml_view_1d(ctx, base, H * kernel_size, size_t(side) * base->nb[2]),
        group_size, G, kernel_size, 1);
    auto * weight_all = ggml_add(ctx, coeff_all, base_side);

    const int64_t n_taps = std::min<int64_t>(kernel_size, B);
    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = hidden;
        if (tap > 0) {
            auto * zeros = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, tap), 0.0f);
            auto * prev = ggml_view_2d(ctx, hidden, H, B - tap, hidden->nb[1], 0);
            values = ggml_concat(ctx, zeros, prev, 1);
        }
        auto * w = ggml_reshape_2d(ctx,
            ggml_cont(ctx, ggml_view_4d(ctx, weight_all, group_size, G, 1, B,
                weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], size_t(tap) * weight_all->nb[2])),
            H, B);
        auto * term = ggml_mul(ctx, w, values);
        result = result ? ggml_add(ctx, result, term) : term;
    }
    return result;
}

// Builds a [padded_kv, padded_q] F16 FlashAttention mask for a draft block of B
// queries at absolute positions [synced, synced + B) attending to keys
// [win_start, synced + B).
std::vector<ggml_fp16_t> build_draft_mask(int win_start, int synced, int B, int padded_kv, int padded_q,
                                          int sliding_window, bool causal_block) {
    const int total_keys = synced + B - win_start;
    std::vector<float> f32(size_t(padded_kv) * size_t(padded_q), -INFINITY);
    for (int q = 0; q < B; ++q) {
        const int pos_q = synced + q;
        float * row = f32.data() + size_t(q) * padded_kv;
        for (int idx = 0; idx < total_keys; ++idx) {
            const int pos_k = win_start + idx;
            const bool causal_ok = causal_block ? (pos_k <= pos_q) : (pos_k < synced + B);
            const bool window_ok = (sliding_window <= 0) || (pos_k > pos_q - sliding_window);
            if (causal_ok && window_ok) row[idx] = 0.0f;
        }
    }
    std::vector<ggml_fp16_t> f16(f32.size());
    ggml_fp32_to_fp16_row(f32.data(), f16.data(), int64_t(f32.size()));
    return f16;
}

// Helper to run a small one-shot drafter graph on `backend` using `allocator`.
struct DrafterGraph {
    ggml_backend_t backend;
    ggml_gallocr_t allocator;
    Statistics & stats;
    Profiler & profiler;
    bool gpu;
    std::string phase;
    int position;
    Context ctx;
    ggml_cgraph * graph = nullptr;
    std::vector<std::function<void()>> uploads;

    DrafterGraph(ggml_backend_t b, ggml_gallocr_t alloc, Statistics & s, Profiler & p,
                 bool is_gpu, std::string ph, int pos, size_t max_nodes = 8192)
        : backend(b), allocator(alloc), stats(s), profiler(p), gpu(is_gpu),
          phase(std::move(ph)), position(pos),
          ctx(make_ctx(max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + 256 * 1024)) {
        graph = ggml_new_graph_custom(ctx.get(), max_nodes, false);
    }
    ggml_context * c() { return ctx.get(); }
    void add(ggml_tensor * t) { ggml_build_forward_expand(graph, t); }
    void output(ggml_tensor * t) { ggml_set_output(t); add(t); }

    ggml_tensor * integers(const std::vector<int32_t> & values) {
        auto * t = ggml_new_tensor_1d(c(), GGML_TYPE_I32, int64_t(values.size()));
        ggml_set_input(t);
        uploads.emplace_back([this, t, values] {
            ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(int32_t));
            if (gpu) stats.host_to_device_bytes += values.size() * sizeof(int32_t);
        });
        return t;
    }

    ggml_tensor * f16_2d(int64_t ne0, int64_t ne1, std::vector<ggml_fp16_t> values) {
        auto * t = ggml_new_tensor_2d(c(), GGML_TYPE_F16, ne0, ne1);
        ggml_set_input(t);
        uploads.emplace_back([this, t, values = std::move(values)] {
            ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(ggml_fp16_t));
            if (gpu) stats.host_to_device_bytes += values.size() * sizeof(ggml_fp16_t);
        });
        return t;
    }

    void run() {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(backend, node))
                throw std::runtime_error(std::string(ggml_backend_name(backend)) + " does not support drafter op " +
                                         ggml_op_name(node->op));
        }
        if (!ggml_gallocr_alloc_graph(allocator, graph))
            throw std::runtime_error("Drafter graph allocation failed");
        for (auto & u : uploads) u();
        ProfileScope scope(&profiler, "graph", "compute", phase, position, -1, ggml_backend_name(backend));
        const auto start = Clock::now();
        const auto status = ggml_backend_graph_compute(backend, graph);
        ggml_backend_synchronize(backend);
        stats.graph_ms += elapsed_ms(start);
        if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("Drafter graph execution failed");
        stats.device_graph_nodes += ggml_graph_n_nodes(graph);
    }

    template<class T>
    std::vector<T> get(ggml_tensor * t) {
        std::vector<T> out(size_t(ggml_nelements(t)));
        if (out.size() * sizeof(T) != ggml_nbytes(t) || !ggml_is_contiguous(t))
            throw std::logic_error("Drafter readback must be contiguous with matching type");
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
        if (gpu) stats.device_to_host_bytes += ggml_nbytes(t);
        return out;
    }
};

} // namespace

const char * drafter_type_name(DrafterType type) {
    switch (type) {
        case DrafterType::Auto:    return "auto";
        case DrafterType::DSpark:  return "dspark";
        case DrafterType::DSpine:  return "dspine";
        case DrafterType::DFlash2: return "dflash2";
    }
    throw std::invalid_argument("Unknown drafter type");
}

DrafterType parse_drafter_type(const std::string & name) {
    if (name.empty() || name == "auto") return DrafterType::Auto;
    if (name == "dspark") return DrafterType::DSpark;
    if (name == "dspine") return DrafterType::DSpine;
    if (name == "dflash2") return DrafterType::DFlash2;
    throw std::invalid_argument("Unsupported drafter type '" + name + "' (expected auto, dspark, dspine, or dflash2)");
}

BlockDrafter::BlockDrafter(const std::string & path, const Options & options, const Config & target,
                           ggml_backend_t backend, ggml_tensor * target_embd, ggml_tensor * target_head)
    : backend_(backend), gpu_(!ggml_backend_is_cpu(backend)),
      target_embd_(target_embd), target_head_(target_head) {
    if (options.draft_confidence_threshold < 0.0f || options.draft_confidence_threshold >= 1.0f ||
        !std::isfinite(options.draft_confidence_threshold))
        throw std::invalid_argument("draft_confidence_threshold must be in [0, 1)");
    ggml_context * raw = nullptr;
    Gguf file(gguf_init_from_file(path.c_str(), {true, &raw}), gguf_free);
    Context meta(raw, ggml_free);
    if (!file || !meta) throw std::runtime_error("Cannot read drafter GGUF: " + path);
    const auto * f = gguf_ptr(file);

    const std::string arch = key_string(f, "general.architecture");
    if (arch != "dflash" && arch != "dspine")
        throw std::invalid_argument("Drafter GGUF architecture must be 'dflash' or 'dspine' (got '" + arch + "')");

    auto & c = config_;
    c.arch = arch;
    const std::string p = arch + ".";
    const std::string d = "dflash.";
    c.layers = int(key_int_req(f, p + "block_count", d + "block_count"));
    c.hidden = int(key_int_req(f, p + "embedding_length", d + "embedding_length"));
    c.ffn = int(key_int_req(f, p + "feed_forward_length", d + "feed_forward_length"));
    c.q_heads = int(key_int_req(f, p + "attention.head_count", d + "attention.head_count"));
    c.kv_heads = int(key_int_req(f, p + "attention.head_count_kv", d + "attention.head_count_kv"));
    c.head_dim = int(key_int(f, p + "attention.key_length", c.q_heads > 0 ? c.hidden / c.q_heads : 0, d + "attention.key_length"));
    c.eps = key_float(f, p + "attention.layer_norm_rms_epsilon", 1e-6f, d + "attention.layer_norm_rms_epsilon");
    c.rope_base = key_float(f, p + "rope.freq_base", target.rope_base, d + "rope.freq_base");
    c.sliding_window = int(key_int(f, p + "attention.sliding_window", 0, d + "attention.sliding_window"));
    c.block_size = int(key_int_req(f, p + "block_size", d + "block_size"));
    c.vocab = int(key_int(f, p + "vocab_size", target.vocab, d + "vocab_size"));
    c.context = target.context;
    c.target_layers = key_int_array(f, p + "target_layers", d + "target_layers");
    c.confidence_threshold = options.draft_confidence_threshold;

    if (c.layers < 1 || c.layers > 64 || c.hidden != target.hidden || c.ffn < 1 ||
        c.q_heads < 1 || c.kv_heads < 1 || c.q_heads % c.kv_heads != 0 ||
        c.head_dim < 4 || c.head_dim > 256 || c.head_dim % 2 != 0 ||
        !(c.eps > 0) || !(c.rope_base > 0) || c.sliding_window < 0 ||
        c.block_size < 2 || c.vocab != target.vocab)
        throw std::invalid_argument("Invalid or target-mismatched drafter dimensions in " + path);

    if (c.target_layers.empty())
        throw std::invalid_argument("Drafter target_layers must not be empty");
    std::set<int> seen_layers;
    for (int i = 0; i < int(c.target_layers.size()); ++i) {
        const int lid = c.target_layers[size_t(i)];
        if (lid < 0 || lid >= target.layers || !seen_layers.insert(lid).second)
            throw std::invalid_argument("Drafter target_layers contains out-of-range or duplicate layer id " + std::to_string(lid));
        layer_to_slot_[lid] = i;
    }

    auto has_stored = [&](const std::string & name) { return ggml_get_tensor(meta.get(), name.c_str()) != nullptr; };
    const bool has_markov = has_stored("markov_w1.weight");
    const bool has_selector = has_stored("selector_hidden.weight");
    const bool has_bridge = has_stored("bridge.codebook") || find_key(f, "dspine.bridge_code_size") >= 0;
    const int matched = int(has_markov) + int(has_selector) + int(has_bridge);
    if (matched != 1)
        throw std::invalid_argument("Drafter GGUF must identify exactly one variant (dspark, dspine, or dflash2)");

    if (has_markov) c.type = DrafterType::DSpark;
    else if (has_selector) c.type = DrafterType::DFlash2;
    else c.type = DrafterType::DSpine;

    if (options.draft_type != DrafterType::Auto && options.draft_type != c.type)
        throw std::invalid_argument(std::string("Drafter GGUF variant '") + drafter_type_name(c.type) +
                                    "' does not match requested --drafter '" + drafter_type_name(options.draft_type) + "'");

    // Optional reduced draft vocabulary via d2t mapping.
    c.draft_vocab = c.vocab;
    if (auto * d2t_meta = ggml_get_tensor(meta.get(), "d2t")) {
        if (d2t_meta->type != GGML_TYPE_I64 || d2t_meta->ne[0] < 1 || d2t_meta->ne[0] > c.vocab)
            throw std::invalid_argument("Invalid drafter d2t tensor");
        c.draft_vocab = int(d2t_meta->ne[0]);
    }

    c.has_mask_embd = has_stored("mask_embd.weight");
    c.mask_token_id = int(key_int(f, p + "mask_token_id", -1, d + "mask_token_id"));
    if (!c.has_mask_embd && (c.mask_token_id < 0 || c.mask_token_id >= c.vocab))
        throw std::invalid_argument("Drafter GGUF requires valid mask_token_id when mask_embd.weight is absent");

    struct Spec { std::string name; std::vector<int64_t> shape; bool matrix; bool optional = false; bool integer = false; };
    std::vector<Spec> specs;
    const int64_t concat_hidden = int64_t(c.target_layers.size()) * c.hidden;

    // Shared DFlash backbone tensors.
    specs.push_back({"token_embd.weight", {c.hidden, c.vocab}, true, true});
    specs.push_back({"token_embd_norm.weight", {c.hidden}, false, true});
    specs.push_back({"d2t", {c.draft_vocab}, false, true, true});
    specs.push_back({"fc.weight", {concat_hidden, c.hidden}, true});
    specs.push_back({"enc.output_norm.weight", {c.hidden}, false});
    specs.push_back({"output_norm.weight", {c.hidden}, false});
    specs.push_back({"output.weight", {c.hidden, c.draft_vocab}, true, c.draft_vocab == c.vocab});

    for (int l = 0; l < c.layers; ++l) {
        const auto bp = "blk." + std::to_string(l) + ".";
        specs.push_back({bp + "attn_norm.weight", {c.hidden}, false});
        specs.push_back({bp + "attn_q.weight", {c.hidden, int64_t(c.q_heads) * c.head_dim}, true});
        specs.push_back({bp + "attn_k.weight", {c.hidden, int64_t(c.kv_heads) * c.head_dim}, true});
        specs.push_back({bp + "attn_v.weight", {c.hidden, int64_t(c.kv_heads) * c.head_dim}, true, true});
        specs.push_back({bp + "attn_output.weight", {int64_t(c.q_heads) * c.head_dim, c.hidden}, true});
        specs.push_back({bp + "attn_q_norm.weight", {c.head_dim}, false});
        specs.push_back({bp + "attn_k_norm.weight", {c.head_dim}, false});
        specs.push_back({bp + "ffn_norm.weight", {c.hidden}, false});
        specs.push_back({bp + "ffn_gate.weight", {c.hidden, c.ffn}, true});
        specs.push_back({bp + "ffn_up.weight", {c.hidden, c.ffn}, true});
        specs.push_back({bp + "ffn_down.weight", {c.ffn, c.hidden}, true});
    }

    if (c.type == DrafterType::DSpark) {
        c.causal_block = key_bool(f, p + "draft_block_causal", false, d + "draft_block_causal");
        c.sample_from_anchor = key_bool(f, p + "sample_from_anchor", true, d + "sample_from_anchor");
        auto * w1_meta = ggml_get_tensor(meta.get(), "markov_w1.weight");
        c.markov_rank = int(w1_meta->ne[0]);
        if (c.markov_rank < 1) throw std::invalid_argument("Invalid DSpark markov_rank");

        const std::string mtype = key_string(f, p + "markov_head_type", d + "markov_head_type");
        if (!mtype.empty()) {
            if (mtype == "vanilla") c.markov_type = MarkovHeadType::Vanilla;
            else if (mtype == "gated") c.markov_type = MarkovHeadType::Gated;
            else if (mtype == "rnn") c.markov_type = MarkovHeadType::RNN;
            else throw std::invalid_argument("Unsupported DSpark markov_head_type: " + mtype);
        } else if (has_stored("joint_proj.weight")) {
            c.markov_type = MarkovHeadType::RNN;
        } else if (has_stored("markov_gate_proj.weight")) {
            c.markov_type = MarkovHeadType::Gated;
        } else {
            c.markov_type = MarkovHeadType::Vanilla;
        }

        specs.push_back({"markov_w1.weight", {c.markov_rank, c.vocab}, true});
        specs.push_back({"markov_w2.weight", {c.markov_rank, c.draft_vocab}, true});
        specs.push_back({"markov_w2.bias", {c.draft_vocab}, false, true});
        if (c.markov_type == MarkovHeadType::Gated) {
            specs.push_back({"markov_gate_proj.weight", {c.hidden + c.markov_rank, c.markov_rank}, true});
            specs.push_back({"markov_gate_proj.bias", {c.markov_rank}, false, true});
        } else if (c.markov_type == MarkovHeadType::RNN) {
            specs.push_back({"joint_proj.weight", {2 * c.markov_rank + c.hidden, 3 * c.markov_rank}, true});
            specs.push_back({"joint_proj.bias", {3 * c.markov_rank}, false});
        }
        c.has_confidence_head = has_stored("conf_proj.weight");
        specs.push_back({"conf_proj.weight", {c.hidden + c.markov_rank, 1}, true, true});
        specs.push_back({"conf_proj.bias", {1}, false, true});
        specs.push_back({"mask_embd.weight", {c.hidden, c.block_size - 1}, false, true});
    } else if (c.type == DrafterType::DFlash2) {
        c.causal_block = false;
        c.conv_kernel_size = int(key_int_req(f, p + "conv_kernel_size", d + "conv_kernel_size"));
        c.conv_group_size = int(key_int_req(f, p + "conv_group_size", d + "conv_group_size"));
        c.selector_rank = int(key_int_req(f, p + "selector_rank", d + "selector_rank"));
        c.selector_top_k = int(key_int_req(f, p + "selector_top_k", d + "selector_top_k"));
        if (c.conv_kernel_size < 1 || c.conv_group_size < 1 || c.hidden % c.conv_group_size != 0 ||
            c.selector_rank < 1 || c.selector_top_k < 2 || c.selector_top_k > c.vocab)
            throw std::invalid_argument("Invalid DFlash2 conv/selector metadata");
        if (c.draft_vocab != c.vocab)
            throw std::invalid_argument("DFlash2 reduced draft vocabulary (d2t) is not supported");
        specs.push_back({"selector_predecessor.weight", {c.selector_rank, c.vocab}, true});
        specs.push_back({"selector_successor.weight", {c.selector_rank, c.vocab}, true});
        specs.push_back({"selector_hidden.weight", {c.hidden, c.selector_rank}, true});
        const int64_t projected = 2 * int64_t(c.conv_kernel_size) * (c.hidden / c.conv_group_size);
        for (int l = 0; l < c.layers; ++l) {
            const auto bp = "blk." + std::to_string(l) + ".";
            specs.push_back({bp + "attn_conv_base", {c.hidden, c.conv_kernel_size, 2}, false});
            specs.push_back({bp + "attn_conv_proj.weight", {c.hidden, projected}, true});
            specs.push_back({bp + "ffn_conv_base", {c.hidden, c.conv_kernel_size, 2}, false});
            specs.push_back({bp + "ffn_conv_proj.weight", {c.hidden, projected}, true});
        }
    } else if (c.type == DrafterType::DSpine) {
        c.causal_block = key_bool(f, "dspine.draft_block_causal", true, d + "draft_block_causal");
        if (!c.causal_block)
            throw std::invalid_argument("DSpine requires draft_block_causal = true");
        c.bridge_code_size = int(key_int_req(f, "dspine.bridge_code_size", d + "bridge_code_size"));
        c.bridge_rank = int(key_int_req(f, "dspine.bridge_rank", d + "bridge_rank"));
        c.bridge_eps = key_float(f, "dspine.bridge_eps", 1e-6f, d + "bridge_eps");
        c.head_topk = int(key_int_req(f, "dspine.head_topk", d + "head_topk"));
        if (c.bridge_code_size < 1 || c.bridge_rank < 1 || !(c.bridge_eps > 0) ||
            c.head_topk < 2 || c.head_topk > 64 || (c.head_topk & (c.head_topk - 1)) != 0 ||
            c.head_topk > c.vocab)
            throw std::invalid_argument("Invalid DSpine bridge/head_topk metadata");
        if (c.draft_vocab != c.vocab)
            throw std::invalid_argument("DSpine reduced draft vocabulary (d2t) is not supported");
        specs.push_back({"bridge.prev.weight", {c.bridge_code_size, c.bridge_rank}, true});
        specs.push_back({"bridge.gate.weight", {c.bridge_code_size, c.bridge_rank}, true});
        specs.push_back({"bridge.gate.bias", {c.bridge_rank}, false});
        specs.push_back({"bridge.predecessor_gate.weight", {c.bridge_code_size, c.bridge_rank}, true});
        specs.push_back({"bridge.read.weight", {c.hidden, c.bridge_code_size}, true});
        if (c.layers > 1)
            specs.push_back({"bridge.early_read.weight", {c.hidden, c.bridge_code_size, c.layers - 1}, true});
        specs.push_back({"bridge.feature_write.weight", {c.bridge_rank, c.hidden, c.layers}, true});
        specs.push_back({"bridge.codebook", {c.bridge_code_size, c.vocab}, true});
    }
    if (c.confidence_threshold > 0.0f && !c.has_confidence_head)
        throw std::invalid_argument("draft_confidence_threshold > 0 requires a DSpark model with conf_proj.weight");

    // Allocate resident weight tensors.
    weights_ctx_ = make_ctx((specs.size() + 8) * ggml_tensor_overhead());
    std::map<std::string, std::pair<ggml_tensor *, ggml_tensor *>> sources;
    for (const auto & spec : specs) {
        auto * stored = ggml_get_tensor(meta.get(), spec.name.c_str());
        if (!stored) {
            if (spec.optional) continue;
            throw std::invalid_argument("Drafter GGUF lacks required tensor: " + spec.name);
        }
        int64_t expected_elements = 1;
        for (auto d_val : spec.shape) expected_elements *= d_val;
        bool shape_ok = ggml_nelements(stored) == expected_elements;
        for (size_t i = 0; i < spec.shape.size(); ++i)
            shape_ok = shape_ok && stored->ne[i] == spec.shape[i];
        if (!shape_ok)
            throw std::invalid_argument("Unexpected drafter tensor shape: " + spec.name);

        ggml_type res_type = GGML_TYPE_F32;
        if (spec.integer) {
            if (stored->type != GGML_TYPE_I64)
                throw std::invalid_argument("Expected I64 drafter tensor: " + spec.name);
            res_type = GGML_TYPE_I64;
        } else {
            if (!storage_type(stored->type))
                throw std::invalid_argument("Unsupported drafter tensor type: " + spec.name);
            res_type = spec.matrix && spec.shape.size() == 2 && native_matrix(backend_, stored, spec.shape[0])
                ? stored->type : GGML_TYPE_F32;
        }

        ggml_tensor * t = nullptr;
        if (spec.shape.size() == 1) t = ggml_new_tensor_1d(weights_ctx_.get(), res_type, spec.shape[0]);
        else if (spec.shape.size() == 2) t = ggml_new_tensor_2d(weights_ctx_.get(), res_type, spec.shape[0], spec.shape[1]);
        else if (spec.shape.size() == 3) t = ggml_new_tensor_3d(weights_ctx_.get(), res_type, spec.shape[0], spec.shape[1], spec.shape[2]);
        else throw std::logic_error("Unsupported drafter tensor rank");
        ggml_set_name(t, spec.name.c_str());
        tensors_[spec.name] = t;
        order_.push_back(spec.name);
        sources[spec.name] = {t, stored};
        parameters_ += uint64_t(expected_elements);
        weight_bytes_ += ggml_nbytes(t);
    }

    // Strict check: reject unknown tensors in the drafter GGUF.
    for (int64_t id = 0; id < gguf_get_n_tensors(f); ++id) {
        const std::string name = gguf_get_tensor_name(f, id);
        if (!tensors_.contains(name))
            throw std::invalid_argument("Unsupported tensor in drafter GGUF: " + name);
    }

    weights_.reset(ggml_backend_alloc_ctx_tensors(weights_ctx_.get(), backend_));
    if (!weights_) throw std::runtime_error("Cannot allocate drafter weights on backend");
    ggml_backend_buffer_set_usage(weights_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open drafter GGUF: " + path);
    const uint64_t base = gguf_get_data_offset(f);
    std::vector<char> bytes;
    std::vector<float> values;
    for (const auto & [name, pair] : sources) {
        auto [t, stored] = pair;
        const auto id = gguf_find_tensor(f, name.c_str());
        bytes.resize(ggml_nbytes(stored));
        input.seekg(std::streamoff(base + gguf_get_tensor_offset(f, id)));
        input.read(bytes.data(), std::streamsize(bytes.size()));
        if (!input) throw std::runtime_error("Truncated drafter tensor: " + name);
        if (name == "d2t") {
            const auto * ids = reinterpret_cast<const int64_t *>(bytes.data());
            std::vector<uint8_t> seen(size_t(c.vocab), 0);
            for (int64_t k = 0; k < ggml_nelements(stored); ++k) {
                if (ids[k] < 0 || ids[k] >= c.vocab || seen[size_t(ids[k])])
                    throw std::invalid_argument("Drafter d2t contains out-of-range or duplicate target token id");
                seen[size_t(ids[k])] = 1;
            }
        }
        if (t->type == stored->type) {
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        } else {
            values.resize(size_t(ggml_nelements(stored)));
            dequantize(stored->type, bytes.data(), values.data(), ggml_nelements(stored));
            ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(float));
        }
    }

    // Persistent drafter KV cache (committed context [0..synced) + transient block [synced..synced+B)).
    const auto kv_type = options.prefill_precision == PrefillPrecision::FP16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    kv_capacity_ = ((c.context + c.block_size + 255) / 256) * 256;
    kv_ctx_ = make_ctx(size_t(2 * c.layers + 4) * ggml_tensor_overhead());
    kv_keys_.resize(size_t(c.layers));
    kv_values_.resize(size_t(c.layers));
    const int adim = attn_dim();
    for (int l = 0; l < c.layers; ++l) {
        kv_keys_[size_t(l)] = ggml_new_tensor_3d(kv_ctx_.get(), kv_type, adim, kv_capacity_, c.kv_heads);
        kv_values_[size_t(l)] = ggml_new_tensor_3d(kv_ctx_.get(), kv_type, adim, kv_capacity_, c.kv_heads);
        ggml_set_name(kv_keys_[size_t(l)], ("draft.blk." + std::to_string(l) + ".kv_cache.k").c_str());
        ggml_set_name(kv_values_[size_t(l)], ("draft.blk." + std::to_string(l) + ".kv_cache.v").c_str());
        kv_bytes_ += ggml_nbytes(kv_keys_[size_t(l)]) + ggml_nbytes(kv_values_[size_t(l)]);
    }
    kv_buffer_.reset(ggml_backend_alloc_ctx_tensors(kv_ctx_.get(), backend_));
    if (!kv_buffer_) throw std::runtime_error("Cannot allocate drafter KV cache on backend");
    ggml_backend_buffer_clear(kv_buffer_.get(), 0);

    allocator_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)));
    if (!allocator_) throw std::runtime_error("Cannot create drafter graph allocator");
}

BlockDrafter::~BlockDrafter() = default;

int BlockDrafter::target_slot(int layer) const {
    const auto it = layer_to_slot_.find(layer);
    return it == layer_to_slot_.end() ? -1 : it->second;
}

ggml_tensor * BlockDrafter::at(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::logic_error("Missing drafter tensor: " + name);
    return it->second;
}

ggml_tensor * BlockDrafter::opt(const std::string & name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : it->second;
}

ggml_tensor * BlockDrafter::tok_embd() const {
    if (auto * t = opt("token_embd.weight")) return t;
    if (!target_embd_) throw std::logic_error("Drafter requires target token_embd.weight");
    return target_embd_;
}

ggml_tensor * BlockDrafter::lm_head() const {
    if (auto * t = opt("output.weight")) return t;
    if (!target_head_) throw std::logic_error("Drafter requires target output.weight");
    return target_head_;
}

DrafterInfo BlockDrafter::info() const {
    return {true, drafter_type_name(config_.type), config_.layers, config_.hidden,
            config_.block_size, config_.target_layers, parameters_, weight_bytes_, kv_bytes_};
}

void BlockDrafter::placements(std::vector<TensorPlacement> & out) const {
    const std::string device = ggml_backend_name(backend_);
    const std::string wmem = ggml_backend_buffer_name(weights_.get());
    const std::string kvmem = ggml_backend_buffer_name(kv_buffer_.get());
    auto shape_of = [](const ggml_tensor * t) {
        std::vector<int64_t> dims;
        for (int i = 0; i < ggml_n_dims(t); ++i) dims.push_back(t->ne[i]);
        return dims;
    };
    for (const auto & name : order_) {
        const auto * t = tensors_.at(name);
        out.push_back({name, "draft", "weight", "draft", ggml_type_name(t->type),
                       shape_of(t), ggml_nbytes(t), true, wmem, device});
    }
    for (int l = 0; l < config_.layers; ++l) {
        const auto p = "draft.blk." + std::to_string(l) + ".";
        const auto * k = kv_keys_[size_t(l)], * v = kv_values_[size_t(l)];
        out.push_back({p + "kv_cache.k", "draft", "kv_cache", p + "attention", ggml_type_name(k->type),
                       shape_of(k), ggml_nbytes(k), true, kvmem, device});
        out.push_back({p + "kv_cache.v", "draft", "kv_cache", p + "attention", ggml_type_name(v->type),
                       shape_of(v), ggml_nbytes(v), true, kvmem, device});
    }
}

void BlockDrafter::reset() {
    ggml_backend_synchronize(backend_);
    ggml_backend_buffer_clear(kv_buffer_.get(), 0);
    synced_ = 0;
}

void BlockDrafter::truncate(int positions) {
    if (positions < 0 || positions > synced_)
        throw std::out_of_range("Drafter KV truncation beyond synced positions");
    synced_ = positions;
}

void BlockDrafter::append_context(ggml_tensor * features, int first, int count,
                                  Statistics & stats, Profiler & profiler) {
    if (count <= 0) return;
    if (first != synced_)
        throw std::logic_error("Drafter context KV prefix is inconsistent (expected " +
                               std::to_string(synced_) + ", got " + std::to_string(first) + ")");
    if (first + count > config_.context)
        throw std::out_of_range("Drafter context capacity exceeded");

    const auto & c = config_;
    const int adim = attn_dim();
    const int64_t concat_hidden = int64_t(c.target_layers.size()) * c.hidden;
    const size_t col_stride = features->ne[0] == concat_hidden ? features->nb[1] : features->nb[2];
    if (col_stride != size_t(concat_hidden) * sizeof(float))
        throw std::invalid_argument("Drafter context features must have contiguous per-token columns");

    ProfileScope scope(&profiler, "draft", "context_inject", "draft.context", first, -1, ggml_backend_name(backend_));
    constexpr int chunk_limit = 512;
    for (int offset = 0; offset < count; offset += chunk_limit) {
        const int n = std::min(chunk_limit, count - offset);
        DrafterGraph g(backend_, allocator_.get(), stats, profiler, gpu_, "draft.context", first + offset, 2048);

        std::vector<int32_t> positions(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) positions[size_t(i)] = first + offset + i;
        auto * pos = g.integers(positions);
        auto * feat_view = ggml_view_2d(g.c(), features, concat_hidden, n, col_stride, size_t(offset) * col_stride);

        auto * ctx_h = draft_norm(g.c(), draft_mm(g.c(), at("fc.weight"), feat_view),
                                  at("enc.output_norm.weight"), c.eps);

        for (int l = 0; l < c.layers; ++l) {
            const auto bp = "blk." + std::to_string(l) + ".";
            auto * k = draft_mm(g.c(), at(bp + "attn_k.weight"), ctx_h);
            auto * wv = opt(bp + "attn_v.weight");
            auto * v = wv ? draft_mm(g.c(), wv, ctx_h) : k;

            k = ggml_reshape_3d(g.c(), k, c.head_dim, c.kv_heads, n);
            v = ggml_reshape_3d(g.c(), v, c.head_dim, c.kv_heads, n);
            k = draft_norm(g.c(), k, at(bp + "attn_k_norm.weight"), c.eps);
            if (!wv) v = ggml_rms_norm(g.c(), v, c.eps);
            k = draft_rope(g.c(), k, pos, c.head_dim, c.context, c.rope_base);

            auto write_kv = [&](ggml_tensor * src, ggml_tensor * dst_cache) {
                src = ggml_cont(g.c(), ggml_permute(g.c(), src, 0, 2, 1, 3)); // [head_dim, n, kv_heads]
                if (adim != c.head_dim) src = ggml_pad(g.c(), src, adim - c.head_dim, 0, 0, 0);
                auto * dst = ggml_view_3d(g.c(), dst_cache, adim, n, c.kv_heads,
                    dst_cache->nb[1], dst_cache->nb[2], size_t(first + offset) * dst_cache->nb[1]);
                g.add(ggml_cpy(g.c(), src, dst));
            };
            write_kv(k, kv_keys_[size_t(l)]);
            write_kv(v, kv_values_[size_t(l)]);
        }
        g.run();
    }
    synced_ = first + count;
}

std::vector<int32_t> BlockDrafter::draft(int32_t anchor_token, int count,
                                         Statistics & stats, Profiler & profiler) {
    if (count < 1) return {};
    if (anchor_token < 0 || anchor_token >= config_.vocab)
        throw std::out_of_range("Anchor token ID outside vocabulary");
    if (synced_ < 1)
        throw std::logic_error("Consume at least one token before block drafting");
    const int max_block_drafts = config_.type == DrafterType::DSpark && config_.sample_from_anchor
        ? config_.block_size
        : config_.block_size - 1;
    count = std::min(count, max_block_drafts);
    if (count < 1) return {};

    switch (config_.type) {
        case DrafterType::DSpark:  return draft_dspark(anchor_token, count, stats, profiler);
        case DrafterType::DFlash2: return draft_dflash2(anchor_token, count, stats, profiler);
        case DrafterType::DSpine:  return draft_dspine(anchor_token, count, stats, profiler);
        case DrafterType::Auto:    break;
    }
    throw std::logic_error("Drafter variant not initialized");
}

// Shared block input embedding builder: [anchor, mask, ..., mask] (or learned mask_embd).
namespace {
ggml_tensor * build_block_input(DrafterGraph & g, const DrafterConfig & c, ggml_tensor * tok_embd,
                                ggml_tensor * tok_norm, ggml_tensor * mask_embd,
                                int32_t anchor_token, int B, ggml_tensor *& anchor_id_out) {
    anchor_id_out = g.integers({anchor_token});
    if (mask_embd) {
        auto * anchor = ggml_get_rows(g.c(), tok_embd, anchor_id_out);
        if (tok_norm) anchor = draft_norm(g.c(), anchor, tok_norm, c.eps);
        if (B == 1) return anchor;
        auto * masks = ggml_view_2d(g.c(), mask_embd, c.hidden, B - 1, mask_embd->nb[1], 0);
        return ggml_concat(g.c(), anchor, masks, 1);
    }
    std::vector<int32_t> ids(size_t(B), c.mask_token_id);
    ids[0] = anchor_token;
    auto * x = ggml_get_rows(g.c(), tok_embd, g.integers(ids));
    if (tok_norm) x = draft_norm(g.c(), x, tok_norm, c.eps);
    return x;
}
} // namespace

std::vector<int32_t> BlockDrafter::draft_dspark(int32_t anchor_token, int count,
                                                Statistics & stats, Profiler & profiler) {
    const auto & c = config_;
    // When sample_from_anchor is true (default), slot 0 predicts draft 0, ..., slot B-1 predicts draft B-1.
    // When sample_from_anchor is false (SpecForge bonus-anchor layout), slot 0 is anchor and slots 1..B-1 predict drafts.
    const int draft_beg = c.sample_from_anchor ? 0 : 1;
    const int B = std::min(c.block_size, count + draft_beg);
    const int n_drafts = B - draft_beg;
    if (n_drafts < 1) return {};

    const int adim = attn_dim();
    const int win_start = c.sliding_window > 0 ? (std::max(0, synced_ - (c.sliding_window - 1)) / 256) * 256 : 0;
    const int total_keys = synced_ + B - win_start;
    const int padded_kv = ((total_keys + 255) / 256) * 256;
    const int padded_q = ((B + 63) / 64) * 64;
    const float kq_scale = 1.0f / std::sqrt(float(c.head_dim));

    ProfileScope scope(&profiler, "token", "dspark_draft", "draft.dspark", synced_, -1, ggml_backend_name(backend_));
    DrafterGraph g(backend_, allocator_.get(), stats, profiler, gpu_, "draft.dspark", synced_, 16384);

    std::vector<int32_t> positions(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) positions[size_t(i)] = synced_ + i;
    auto * pos = g.integers(positions);
    auto * mask = g.f16_2d(padded_kv, padded_q,
        build_draft_mask(win_start, synced_, B, padded_kv, padded_q, c.sliding_window, c.causal_block));

    ggml_tensor * anchor_id = nullptr;
    auto * h = build_block_input(g, c, tok_embd(), opt("token_embd_norm.weight"), opt("mask_embd.weight"),
                                 anchor_token, B, anchor_id);

    for (int l = 0; l < c.layers; ++l) {
        const auto bp = "blk." + std::to_string(l) + ".";
        auto * x = draft_norm(g.c(), h, at(bp + "attn_norm.weight"), c.eps);
        auto * q = draft_mm(g.c(), at(bp + "attn_q.weight"), x);
        auto * k = draft_mm(g.c(), at(bp + "attn_k.weight"), x);
        auto * wv = opt(bp + "attn_v.weight");
        auto * v = wv ? draft_mm(g.c(), wv, x) : k;

        q = ggml_reshape_3d(g.c(), q, c.head_dim, c.q_heads, B);
        k = ggml_reshape_3d(g.c(), k, c.head_dim, c.kv_heads, B);
        v = ggml_reshape_3d(g.c(), v, c.head_dim, c.kv_heads, B);
        q = draft_norm(g.c(), q, at(bp + "attn_q_norm.weight"), c.eps);
        k = draft_norm(g.c(), k, at(bp + "attn_k_norm.weight"), c.eps);
        if (!wv) v = ggml_rms_norm(g.c(), v, c.eps);
        q = draft_rope(g.c(), q, pos, c.head_dim, c.context, c.rope_base);
        k = draft_rope(g.c(), k, pos, c.head_dim, c.context, c.rope_base);

        // Write transient block K/V at [synced_, synced_ + B) (synced_ is NOT incremented).
        auto write_block_kv = [&](ggml_tensor * src, ggml_tensor * cache) {
            src = ggml_cont(g.c(), ggml_permute(g.c(), src, 0, 2, 1, 3));
            if (adim != c.head_dim) src = ggml_pad(g.c(), src, adim - c.head_dim, 0, 0, 0);
            auto * dst = ggml_view_3d(g.c(), cache, adim, B, c.kv_heads,
                cache->nb[1], cache->nb[2], size_t(synced_) * cache->nb[1]);
            g.add(ggml_cpy(g.c(), src, dst));
        };
        write_block_kv(k, kv_keys_[size_t(l)]);
        write_block_kv(v, kv_values_[size_t(l)]);

        auto kv_window = [&](ggml_tensor * cache) {
            return ggml_view_3d(g.c(), cache, adim, padded_kv, c.kv_heads,
                cache->nb[1], cache->nb[2], size_t(win_start) * cache->nb[1]);
        };
        auto * q_fa = ggml_permute(g.c(), q, 0, 2, 1, 3);
        if (adim != c.head_dim) q_fa = ggml_pad(g.c(), ggml_cont(g.c(), q_fa), adim - c.head_dim, 0, 0, 0);
        auto * fa = ggml_flash_attn_ext(g.c(), q_fa, kv_window(kv_keys_[size_t(l)]),
            kv_window(kv_values_[size_t(l)]), mask, kq_scale, 0.0f, 0.0f);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        if (adim != c.head_dim)
            fa = ggml_cont(g.c(), ggml_view_3d(g.c(), fa, c.head_dim, c.q_heads, B, fa->nb[1], fa->nb[2], 0));
        auto * attn_out = draft_mm(g.c(), at(bp + "attn_output.weight"),
            ggml_reshape_2d(g.c(), fa, int64_t(c.q_heads) * c.head_dim, B));
        h = ggml_add(g.c(), h, attn_out);

        auto * fn = draft_norm(g.c(), h, at(bp + "ffn_norm.weight"), c.eps);
        auto * active = ggml_swiglu_split(g.c(),
            draft_mm(g.c(), at(bp + "ffn_gate.weight"), fn),
            draft_mm(g.c(), at(bp + "ffn_up.weight"), fn));
        h = ggml_add(g.c(), h, draft_mm(g.c(), at(bp + "ffn_down.weight"), active));
    }

    auto * embd = draft_norm(g.c(), h, at("output_norm.weight"), c.eps); // [H, B]
    auto * base = draft_mm(g.c(), lm_head(), embd);                       // [draft_vocab, B]
    auto * d2t = opt("d2t");
    if (d2t) {
        auto * full = ggml_fill(g.c(), ggml_new_tensor_3d(g.c(), GGML_TYPE_F32, 1, c.vocab, B), -INFINITY);
        base = ggml_reshape_2d(g.c(),
            ggml_set_rows(g.c(), full, ggml_reshape_3d(g.c(), base, 1, c.draft_vocab, B),
                          ggml_reshape_3d(g.c(), d2t, c.draft_vocab, 1, 1)),
            c.vocab, B);
    }

    // Sequential Markov head (+ optional Confidence head).
    auto * w1 = at("markov_w1.weight");
    auto * w2 = at("markov_w2.weight");
    auto * w2_b = opt("markov_w2.bias");
    auto * gate_w = opt("markov_gate_proj.weight");
    auto * gate_b = opt("markov_gate_proj.bias");
    auto * joint_w = opt("joint_proj.weight");
    auto * joint_b = opt("joint_proj.bias");
    auto * conf_w = opt("conf_proj.weight");
    auto * conf_b = opt("conf_proj.bias");

    ggml_tensor * prev = anchor_id; // [1] I32
    ggml_tensor * rnn_state = nullptr;
    ggml_tensor * draft_ids = nullptr;
    ggml_tensor * conf_all = nullptr;

    for (int i = draft_beg; i < B; ++i) {
        auto * w1_prev = ggml_get_rows(g.c(), w1, prev); // [R, 1]
        auto * embd_i = ggml_cont(g.c(), ggml_view_2d(g.c(), embd, c.hidden, 1, embd->nb[1], size_t(i) * embd->nb[1]));
        ggml_tensor * markov = w1_prev;

        if (c.markov_type == MarkovHeadType::Gated) {
            auto * gate_in = ggml_concat(g.c(), embd_i, w1_prev, 0); // [H + R, 1]
            auto * gate_lin = draft_mm(g.c(), gate_w, gate_in);
            if (gate_b) gate_lin = ggml_add(g.c(), gate_lin, gate_b);
            markov = ggml_mul(g.c(), ggml_sigmoid(g.c(), gate_lin), w1_prev);
        } else if (c.markov_type == MarkovHeadType::RNN) {
            if (!rnn_state)
                rnn_state = ggml_fill(g.c(), ggml_new_tensor_2d(g.c(), GGML_TYPE_F32, c.markov_rank, 1), 0.0f);
            auto * z = ggml_concat(g.c(), ggml_concat(g.c(), rnn_state, w1_prev, 0), embd_i, 0);
            auto * proj = ggml_add(g.c(), draft_mm(g.c(), joint_w, z), joint_b); // [3R, 1]
            auto chunk = [&](int k) {
                return ggml_cont(g.c(), ggml_view_2d(g.c(), proj, c.markov_rank, 1, proj->nb[1],
                    size_t(k) * size_t(c.markov_rank) * sizeof(float)));
            };
            auto * gate = ggml_sigmoid(g.c(), chunk(0));
            auto * cand = ggml_tanh(g.c(), chunk(1));
            rnn_state = ggml_add(g.c(), cand, ggml_mul(g.c(), gate, ggml_sub(g.c(), rnn_state, cand)));
            markov = ggml_tanh(g.c(), chunk(2));
        }

        auto * bias = draft_mm(g.c(), w2, markov); // [draft_vocab, 1]
        if (w2_b) bias = ggml_add(g.c(), bias, w2_b);
        if (d2t) {
            auto * full = ggml_fill(g.c(), ggml_new_tensor_3d(g.c(), GGML_TYPE_F32, 1, c.vocab, 1), 0.0f);
            bias = ggml_reshape_2d(g.c(),
                ggml_set_rows(g.c(), full, ggml_reshape_3d(g.c(), bias, 1, c.draft_vocab, 1),
                              ggml_reshape_3d(g.c(), d2t, c.draft_vocab, 1, 1)),
                c.vocab, 1);
        }
        auto * base_i = ggml_cont(g.c(), ggml_view_2d(g.c(), base, c.vocab, 1, base->nb[1], size_t(i) * base->nb[1]));
        auto * col = ggml_add(g.c(), base_i, bias);
        auto * tok = ggml_argmax(g.c(), col); // [1] I32
        draft_ids = draft_ids ? ggml_concat(g.c(), draft_ids, tok, 0) : tok;
        prev = tok;

        if (conf_w) {
            auto * feat = ggml_concat(g.c(), embd_i, markov, 0);
            auto * conf = draft_mm(g.c(), conf_w, feat);
            if (conf_b) conf = ggml_add(g.c(), conf, conf_b);
            conf = ggml_sigmoid(g.c(), conf);
            conf_all = conf_all ? ggml_concat(g.c(), conf_all, conf, 0) : conf;
        }
    }

    g.output(draft_ids);
    if (conf_all) g.output(conf_all);
    g.run();

    auto drafts = g.get<int32_t>(draft_ids);
    if (conf_all && c.confidence_threshold > 0.0f) {
        const auto confs = g.get<float>(conf_all);
        size_t keep = 0;
        while (keep < drafts.size() && confs[keep] >= c.confidence_threshold) ++keep;
        drafts.resize(keep);
    }
    return drafts;
}

std::vector<int32_t> BlockDrafter::draft_dflash2(int32_t anchor_token, int count,
                                                 Statistics & stats, Profiler & profiler) {
    const auto & c = config_;
    const int B = std::min(c.block_size, count + 1);
    const int n_drafts = B - 1;
    if (n_drafts < 1) return {};

    const int adim = attn_dim();
    const int win_start = c.sliding_window > 0 ? (std::max(0, synced_ - (c.sliding_window - 1)) / 256) * 256 : 0;
    const int total_keys = synced_ + B - win_start;
    const int padded_kv = ((total_keys + 255) / 256) * 256;
    const int padded_q = ((B + 63) / 64) * 64;
    const float kq_scale = 1.0f / std::sqrt(float(c.head_dim));

    ProfileScope scope(&profiler, "token", "dflash2_draft", "draft.dflash2", synced_, -1, ggml_backend_name(backend_));
    DrafterGraph g(backend_, allocator_.get(), stats, profiler, gpu_, "draft.dflash2", synced_, 16384);

    std::vector<int32_t> positions(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) positions[size_t(i)] = synced_ + i;
    auto * pos = g.integers(positions);
    auto * mask = g.f16_2d(padded_kv, padded_q,
        build_draft_mask(win_start, synced_, B, padded_kv, padded_q, c.sliding_window, false));

    ggml_tensor * anchor_id = nullptr;
    auto * h = build_block_input(g, c, tok_embd(), opt("token_embd_norm.weight"), nullptr,
                                 anchor_token, B, anchor_id);

    for (int l = 0; l < c.layers; ++l) {
        const auto bp = "blk." + std::to_string(l) + ".";
        auto * x = draft_norm(g.c(), h, at(bp + "attn_norm.weight"), c.eps);
        auto * attn_dyn = draft_mm(g.c(), at(bp + "attn_conv_proj.weight"), x);
        x = build_dflash2_conv(g.c(), x, attn_dyn, at(bp + "attn_conv_base"), 0, c.conv_kernel_size, c.conv_group_size);

        auto * q = draft_mm(g.c(), at(bp + "attn_q.weight"), x);
        auto * k = draft_mm(g.c(), at(bp + "attn_k.weight"), x);
        auto * wv = opt(bp + "attn_v.weight");
        auto * v = wv ? draft_mm(g.c(), wv, x) : k;

        q = ggml_reshape_3d(g.c(), q, c.head_dim, c.q_heads, B);
        k = ggml_reshape_3d(g.c(), k, c.head_dim, c.kv_heads, B);
        v = ggml_reshape_3d(g.c(), v, c.head_dim, c.kv_heads, B);
        q = draft_norm(g.c(), q, at(bp + "attn_q_norm.weight"), c.eps);
        k = draft_norm(g.c(), k, at(bp + "attn_k_norm.weight"), c.eps);
        if (!wv) v = ggml_rms_norm(g.c(), v, c.eps);
        q = draft_rope(g.c(), q, pos, c.head_dim, c.context, c.rope_base);
        k = draft_rope(g.c(), k, pos, c.head_dim, c.context, c.rope_base);

        auto write_block_kv = [&](ggml_tensor * src, ggml_tensor * cache) {
            src = ggml_cont(g.c(), ggml_permute(g.c(), src, 0, 2, 1, 3));
            if (adim != c.head_dim) src = ggml_pad(g.c(), src, adim - c.head_dim, 0, 0, 0);
            auto * dst = ggml_view_3d(g.c(), cache, adim, B, c.kv_heads,
                cache->nb[1], cache->nb[2], size_t(synced_) * cache->nb[1]);
            g.add(ggml_cpy(g.c(), src, dst));
        };
        write_block_kv(k, kv_keys_[size_t(l)]);
        write_block_kv(v, kv_values_[size_t(l)]);

        auto kv_window = [&](ggml_tensor * cache) {
            return ggml_view_3d(g.c(), cache, adim, padded_kv, c.kv_heads,
                cache->nb[1], cache->nb[2], size_t(win_start) * cache->nb[1]);
        };
        auto * q_fa = ggml_permute(g.c(), q, 0, 2, 1, 3);
        if (adim != c.head_dim) q_fa = ggml_pad(g.c(), ggml_cont(g.c(), q_fa), adim - c.head_dim, 0, 0, 0);
        auto * fa = ggml_flash_attn_ext(g.c(), q_fa, kv_window(kv_keys_[size_t(l)]),
            kv_window(kv_values_[size_t(l)]), mask, kq_scale, 0.0f, 0.0f);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        if (adim != c.head_dim)
            fa = ggml_cont(g.c(), ggml_view_3d(g.c(), fa, c.head_dim, c.q_heads, B, fa->nb[1], fa->nb[2], 0));
        auto * attn_out = draft_mm(g.c(), at(bp + "attn_output.weight"),
            ggml_reshape_2d(g.c(), fa, int64_t(c.q_heads) * c.head_dim, B));
        attn_out = build_dflash2_conv(g.c(), attn_out, attn_dyn, at(bp + "attn_conv_base"), 1, c.conv_kernel_size, c.conv_group_size);
        h = ggml_add(g.c(), h, attn_out);

        auto * fn = draft_norm(g.c(), h, at(bp + "ffn_norm.weight"), c.eps);
        auto * ffn_dyn = draft_mm(g.c(), at(bp + "ffn_conv_proj.weight"), fn);
        fn = build_dflash2_conv(g.c(), fn, ffn_dyn, at(bp + "ffn_conv_base"), 0, c.conv_kernel_size, c.conv_group_size);
        auto * active = ggml_swiglu_split(g.c(),
            draft_mm(g.c(), at(bp + "ffn_gate.weight"), fn),
            draft_mm(g.c(), at(bp + "ffn_up.weight"), fn));
        auto * ffn_out = draft_mm(g.c(), at(bp + "ffn_down.weight"), active);
        ffn_out = build_dflash2_conv(g.c(), ffn_out, ffn_dyn, at(bp + "ffn_conv_base"), 1, c.conv_kernel_size, c.conv_group_size);
        h = ggml_add(g.c(), h, ffn_out);
    }

    auto * embd = draft_norm(g.c(), h, at("output_norm.weight"), c.eps); // [H, B]
    auto * embd_prop = ggml_cont(g.c(), ggml_view_2d(g.c(), embd, c.hidden, n_drafts, embd->nb[1], embd->nb[1]));
    auto * logits_prop = draft_mm(g.c(), lm_head(), embd_prop);           // [V, n_drafts]

    const int K = c.selector_top_k;
    const int R = c.selector_rank;
    auto * candidates = ggml_cont(g.c(), ggml_top_k(g.c(), logits_prop, K)); // [K, n_drafts] I32
    auto * unary = ggml_reshape_2d(g.c(),
        ggml_get_rows(g.c(), ggml_reshape_3d(g.c(), logits_prop, 1, c.vocab, n_drafts), candidates),
        K, n_drafts);
    auto * gate = draft_mm(g.c(), at("selector_hidden.weight"), embd_prop);  // [R, n_drafts]

    auto * prev_book = at("selector_predecessor.weight");
    auto * next_book = at("selector_successor.weight");

    // Score positions [beg, beg + n_pos) in one batched matmul.
    // Returns [K, K, n_pos] F32 where entry (k, j, p) = U[p, k] + <A(pred[j]) * gate[p], B(cand[p, k])>.
    auto score_run = [&](int beg, int n_pos, ggml_tensor * pred_ids) {
        auto * cand_run = ggml_cont(g.c(), ggml_view_2d(g.c(), candidates, K, n_pos,
            candidates->nb[1], size_t(beg) * candidates->nb[1]));
        auto * unary_run = ggml_cont(g.c(), ggml_view_2d(g.c(), unary, K, n_pos,
            unary->nb[1], size_t(beg) * unary->nb[1]));
        auto * gate_run = ggml_cont(g.c(), ggml_view_2d(g.c(), gate, R, n_pos,
            gate->nb[1], size_t(beg) * gate->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / n_pos;
        auto * succ = ggml_reshape_3d(g.c(), ggml_get_rows(g.c(), next_book, ggml_reshape_1d(g.c(), cand_run, int64_t(K) * n_pos)),
            R, K, n_pos);
        auto * pred = ggml_reshape_3d(g.c(), ggml_get_rows(g.c(), prev_book, pred_ids), R, n_pred, n_pos);
        auto * cond = ggml_mul(g.c(), pred, ggml_repeat(g.c(), ggml_reshape_3d(g.c(), gate_run, R, 1, n_pos), pred));
        auto * score = draft_mm(g.c(), succ, cond); // [K, n_pred, n_pos]
        if (n_pred == 1) score = ggml_repeat_4d(g.c(), score, K, K, n_pos, 1);
        score = ggml_add(g.c(), score, ggml_repeat(g.c(), ggml_reshape_3d(g.c(), unary_run, K, 1, n_pos), score));
        return score;
    };

    auto * scores = score_run(0, 1, anchor_id); // [K, K, 1]
    if (n_drafts > 1) {
        auto * prev_ids = ggml_reshape_1d(g.c(),
            ggml_cont(g.c(), ggml_view_2d(g.c(), candidates, K, n_drafts - 1, candidates->nb[1], 0)),
            int64_t(K) * (n_drafts - 1));
        scores = ggml_concat(g.c(), scores, score_run(1, n_drafts - 1, prev_ids), 2); // [K, K, n_drafts]
    }
    scores = ggml_cont(g.c(), scores);
    g.output(candidates);
    g.output(scores);
    g.run();

    const auto cand_host = g.get<int32_t>(candidates);
    const auto score_host = g.get<float>(scores);

    // Greedy walk across the selector lattice (exact match to llama.cpp DFlash2).
    std::vector<int32_t> drafts;
    drafts.reserve(size_t(n_drafts));
    int pred_idx = 0;
    for (int p = 0; p < n_drafts; ++p) {
        const int32_t * cand_p = cand_host.data() + size_t(p) * K;
        const float * row = score_host.data() + (size_t(p) * K + size_t(pred_idx)) * K;
        int best = 0;
        for (int k = 1; k < K; ++k) {
            if (row[k] > row[best] || (row[k] == row[best] && cand_p[k] < cand_p[best]))
                best = k;
        }
        pred_idx = best;
        drafts.push_back(cand_p[best]);
    }
    return drafts;
}

std::vector<int32_t> BlockDrafter::draft_dspine(int32_t anchor_token, int count,
                                                Statistics & stats, Profiler & profiler) {
    const auto & c = config_;
    const int B = std::min(c.block_size, count + 1);
    const int n_drafts = B - 1;
    if (n_drafts < 1) return {};

    const int adim = attn_dim();
    const int win_start = c.sliding_window > 0 ? (std::max(0, synced_ - (c.sliding_window - 1)) / 256) * 256 : 0;
    const int total_keys = synced_ + B - win_start;
    const int padded_kv = ((total_keys + 255) / 256) * 256;
    const int padded_q = ((B + 63) / 64) * 64;
    const float kq_scale = 1.0f / std::sqrt(float(c.head_dim));
    const float sqrt_c = std::sqrt(float(c.bridge_code_size));

    ProfileScope scope(&profiler, "token", "dspine_draft", "draft.dspine", synced_, -1, ggml_backend_name(backend_));
    DrafterGraph g(backend_, allocator_.get(), stats, profiler, gpu_, "draft.dspine", synced_, 16384);

    std::vector<int32_t> positions(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) positions[size_t(i)] = synced_ + i;
    auto * pos = g.integers(positions);
    auto * mask = g.f16_2d(padded_kv, padded_q,
        build_draft_mask(win_start, synced_, B, padded_kv, padded_q, c.sliding_window, true));

    ggml_tensor * anchor_id = nullptr;
    auto * residual = build_block_input(g, c, tok_embd(), opt("token_embd_norm.weight"), nullptr,
                                        anchor_token, B, anchor_id);
    auto * x_in = draft_norm(g.c(), residual, at("blk.0.attn_norm.weight"), c.eps);

    auto * b_prev = at("bridge.prev.weight");
    auto * b_gate = at("bridge.gate.weight");
    auto * b_gate_b = at("bridge.gate.bias");
    auto * b_pred_gate = at("bridge.predecessor_gate.weight");
    auto * b_read_last = at("bridge.read.weight");
    auto * b_early_read = opt("bridge.early_read.weight");
    auto * b_write_all = at("bridge.feature_write.weight");
    auto * b_codebook = at("bridge.codebook");

    // Anchor code [C, 1] reused in every bridge write.
    auto * anchor_code = ggml_scale(g.c(), ggml_get_rows(g.c(), b_codebook, anchor_id), sqrt_c);

    ggml_tensor * stash_raw = nullptr, * stash_rms = nullptr, * stash_q = nullptr;

    for (int l = 0; l < c.layers; ++l) {
        const auto bp = "blk." + std::to_string(l) + ".";
        auto * q = draft_mm(g.c(), at(bp + "attn_q.weight"), x_in);
        auto * k = draft_mm(g.c(), at(bp + "attn_k.weight"), x_in);
        auto * wv = opt(bp + "attn_v.weight");
        auto * v = wv ? draft_mm(g.c(), wv, x_in) : k;

        q = ggml_reshape_3d(g.c(), q, c.head_dim, c.q_heads, B);
        k = ggml_reshape_3d(g.c(), k, c.head_dim, c.kv_heads, B);
        v = ggml_reshape_3d(g.c(), v, c.head_dim, c.kv_heads, B);
        q = draft_norm(g.c(), q, at(bp + "attn_q_norm.weight"), c.eps);
        k = draft_norm(g.c(), k, at(bp + "attn_k_norm.weight"), c.eps);
        if (!wv) v = ggml_rms_norm(g.c(), v, c.eps);
        q = draft_rope(g.c(), q, pos, c.head_dim, c.context, c.rope_base);
        k = draft_rope(g.c(), k, pos, c.head_dim, c.context, c.rope_base);

        auto write_block_kv = [&](ggml_tensor * src, ggml_tensor * cache) {
            src = ggml_cont(g.c(), ggml_permute(g.c(), src, 0, 2, 1, 3));
            if (adim != c.head_dim) src = ggml_pad(g.c(), src, adim - c.head_dim, 0, 0, 0);
            auto * dst = ggml_view_3d(g.c(), cache, adim, B, c.kv_heads,
                cache->nb[1], cache->nb[2], size_t(synced_) * cache->nb[1]);
            g.add(ggml_cpy(g.c(), src, dst));
        };
        write_block_kv(k, kv_keys_[size_t(l)]);
        write_block_kv(v, kv_values_[size_t(l)]);

        auto kv_window = [&](ggml_tensor * cache) {
            return ggml_view_3d(g.c(), cache, adim, padded_kv, c.kv_heads,
                cache->nb[1], cache->nb[2], size_t(win_start) * cache->nb[1]);
        };
        auto * q_fa = ggml_permute(g.c(), q, 0, 2, 1, 3);
        if (adim != c.head_dim) q_fa = ggml_pad(g.c(), ggml_cont(g.c(), q_fa), adim - c.head_dim, 0, 0, 0);
        auto * fa = ggml_flash_attn_ext(g.c(), q_fa, kv_window(kv_keys_[size_t(l)]),
            kv_window(kv_values_[size_t(l)]), mask, kq_scale, 0.0f, 0.0f);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        if (adim != c.head_dim)
            fa = ggml_cont(g.c(), ggml_view_3d(g.c(), fa, c.head_dim, c.q_heads, B, fa->nb[1], fa->nb[2], 0));
        auto * attn_out = draft_mm(g.c(), at(bp + "attn_output.weight"),
            ggml_reshape_2d(g.c(), fa, int64_t(c.q_heads) * c.head_dim, B));
        auto * h = ggml_add(g.c(), residual, attn_out);

        auto * fn = draft_norm(g.c(), h, at(bp + "ffn_norm.weight"), c.eps);
        auto * active = ggml_swiglu_split(g.c(),
            draft_mm(g.c(), at(bp + "ffn_gate.weight"), fn),
            draft_mm(g.c(), at(bp + "ffn_up.weight"), fn));
        auto * raw = ggml_add(g.c(), h, draft_mm(g.c(), at(bp + "ffn_down.weight"), active)); // [H, B]

        // DSpineCodeBridge write (mirrors Tencent/DSpine bridge.py).
        auto * rms = ggml_sqrt(g.c(), ggml_clamp(g.c(), ggml_mean(g.c(), ggml_sqr(g.c(), raw)), FLT_MIN, INFINITY)); // [1, B]
        auto * normalized = ggml_div(g.c(), raw, ggml_scale_bias(g.c(), rms, 1.0f, c.bridge_eps));
        auto * read_w = (l == c.layers - 1) ? b_read_last
            : ggml_view_2d(g.c(), b_early_read, c.hidden, c.bridge_code_size,
                           b_early_read->nb[1], size_t(l) * b_early_read->nb[2]);
        auto * projected = draft_mm(g.c(), read_w, normalized); // [C, B]
        auto * proj_norm = ggml_sqrt(g.c(), ggml_sum_rows(g.c(), ggml_sqr(g.c(), projected))); // [1, B]
        auto * codes = ggml_scale(g.c(), ggml_div(g.c(), projected, ggml_scale_bias(g.c(), proj_norm, 1.0f, c.bridge_eps)), sqrt_c);
        // Position 0 uses the exact anchor codebook vector.
        auto * codes_tail = ggml_view_2d(g.c(), codes, c.bridge_code_size, B - 1, codes->nb[1], codes->nb[1]);
        codes = ggml_concat(g.c(), anchor_code, codes_tail, 1);

        auto * bq = draft_mm(g.c(), b_gate, codes);      // [R, B]
        auto * bs = draft_mm(g.c(), b_pred_gate, codes); // [R, B]
        auto * bv = draft_mm(g.c(), b_prev, codes);      // [R, B]

        if (l == c.layers - 1) {
            stash_raw = raw;
            stash_rms = rms;
            stash_q = bq;
        }

        auto * q_tail = ggml_cont(g.c(), ggml_view_2d(g.c(), bq, c.bridge_rank, B - 1, bq->nb[1], bq->nb[1]));
        auto * s_prev = ggml_cont(g.c(), ggml_view_2d(g.c(), bs, c.bridge_rank, B - 1, bs->nb[1], 0));
        auto * v_prev = ggml_cont(g.c(), ggml_view_2d(g.c(), bv, c.bridge_rank, B - 1, bv->nb[1], 0));
        auto * gate_val = ggml_sigmoid(g.c(), ggml_add(g.c(), ggml_add(g.c(), q_tail, s_prev), b_gate_b));
        auto * msg = ggml_mul(g.c(), gate_val, v_prev); // [R, B - 1]
        auto * write_w = ggml_view_2d(g.c(), b_write_all, c.bridge_rank, c.hidden,
                                      b_write_all->nb[1], size_t(l) * b_write_all->nb[2]);
        auto * delta = draft_mm(g.c(), write_w, msg);   // [H, B - 1]
        auto * rms_tail = ggml_cont(g.c(), ggml_view_2d(g.c(), rms, 1, B - 1, rms->nb[1], rms->nb[1]));
        auto * raw_tail = ggml_cont(g.c(), ggml_view_2d(g.c(), raw, c.hidden, B - 1, raw->nb[1], raw->nb[1]));
        auto * out_tail = ggml_add(g.c(), raw_tail, ggml_mul(g.c(), delta, rms_tail));
        auto * raw_head = ggml_view_2d(g.c(), raw, c.hidden, 1, raw->nb[1], 0);
        residual = ggml_concat(g.c(), raw_head, out_tail, 1);

        auto * next_norm = (l + 1 < c.layers)
            ? at("blk." + std::to_string(l + 1) + ".attn_norm.weight")
            : at("output_norm.weight");
        x_in = draft_norm(g.c(), residual, next_norm, c.eps);
    }

    // Serial last-write refinement tail (exact match to Tencent/DSpine propose.py:RefinementTail).
    const int K = c.head_topk;
    const int R = c.bridge_rank;
    auto * rows = ggml_cont(g.c(), ggml_view_2d(g.c(), x_in, c.hidden, n_drafts, x_in->nb[1], x_in->nb[1]));
    auto * draft_logits = draft_mm(g.c(), lm_head(), rows); // [V, n_drafts]
    auto * cand = ggml_cont(g.c(), ggml_top_k(g.c(), draft_logits, K)); // [K, n_drafts] I32

    auto * raw_prop = ggml_cont(g.c(), ggml_view_2d(g.c(), stash_raw, c.hidden, n_drafts, stash_raw->nb[1], stash_raw->nb[1]));
    auto * rms_prop = ggml_cont(g.c(), ggml_view_2d(g.c(), stash_rms, 1, n_drafts, stash_rms->nb[1], stash_rms->nb[1]));
    auto * q_prop = ggml_cont(g.c(), ggml_view_2d(g.c(), stash_q, R, n_drafts, stash_q->nb[1], stash_q->nb[1]));
    auto * write_last = ggml_view_2d(g.c(), b_write_all, R, c.hidden,
        b_write_all->nb[1], size_t(c.layers - 1) * b_write_all->nb[2]);
    auto * out_norm_w = at("output_norm.weight");

    auto score_refine = [&](int beg, int n_pos, ggml_tensor * sender_ids) {
        auto * cand_run = ggml_cont(g.c(), ggml_view_2d(g.c(), cand, K, n_pos,
            cand->nb[1], size_t(beg) * cand->nb[1]));
        auto * raw_run = ggml_cont(g.c(), ggml_view_2d(g.c(), raw_prop, c.hidden, n_pos,
            raw_prop->nb[1], size_t(beg) * raw_prop->nb[1]));
        auto * rms_run = ggml_cont(g.c(), ggml_view_2d(g.c(), rms_prop, 1, n_pos,
            rms_prop->nb[1], size_t(beg) * rms_prop->nb[1]));
        auto * q_run = ggml_cont(g.c(), ggml_view_2d(g.c(), q_prop, R, n_pos,
            q_prop->nb[1], size_t(beg) * q_prop->nb[1]));

        const int64_t n_send = sender_ids->ne[0] / n_pos;
        auto * e = ggml_scale(g.c(), ggml_get_rows(g.c(), b_codebook, sender_ids), sqrt_c); // [C, n_send * n_pos]
        auto * tvg = ggml_reshape_3d(g.c(), draft_mm(g.c(), b_pred_gate, e), R, n_send, n_pos);
        auto * tvv = ggml_reshape_3d(g.c(), draft_mm(g.c(), b_prev, e), R, n_send, n_pos);
        auto * q_bcast = ggml_reshape_3d(g.c(), q_run, R, 1, n_pos);
        auto * m = ggml_mul(g.c(),
            ggml_sigmoid(g.c(), ggml_add(g.c(), ggml_add(g.c(), tvg, q_bcast), b_gate_b)),
            tvv); // [R, n_send, n_pos]
        auto * delta = draft_mm(g.c(), write_last, m); // [H, n_send, n_pos]
        auto * scaled_delta = ggml_mul(g.c(), delta, ggml_reshape_3d(g.c(), rms_run, 1, 1, n_pos));
        auto * refined = ggml_add(g.c(), scaled_delta,
            ggml_reshape_3d(g.c(), raw_run, c.hidden, 1, n_pos)); // [H, n_send, n_pos]
        auto * normed = draft_norm(g.c(), refined, out_norm_w, c.eps); // [H, n_send, n_pos]
        auto * head_rows = ggml_reshape_3d(g.c(),
            ggml_get_rows(g.c(), lm_head(), ggml_reshape_1d(g.c(), cand_run, int64_t(K) * n_pos)),
            c.hidden, K, n_pos);
        auto * table = draft_mm(g.c(), head_rows, normed); // [K, n_send, n_pos]
        if (n_send == 1) table = ggml_repeat_4d(g.c(), table, K, K, n_pos, 1);
        return table;
    };

    auto * table = score_refine(0, 1, anchor_id); // [K, K, 1]
    if (n_drafts > 1) {
        auto * prev_ids = ggml_reshape_1d(g.c(),
            ggml_cont(g.c(), ggml_view_2d(g.c(), cand, K, n_drafts - 1, cand->nb[1], 0)),
            int64_t(K) * (n_drafts - 1));
        table = ggml_concat(g.c(), table, score_refine(1, n_drafts - 1, prev_ids), 2); // [K, K, n_drafts]
    }
    table = ggml_cont(g.c(), table);
    g.output(cand);
    g.output(table);
    g.run();

    const auto cand_host = g.get<int32_t>(cand);
    const auto table_host = g.get<float>(table);

    std::vector<int32_t> drafts;
    drafts.reserve(size_t(n_drafts));
    int sender = 0;
    for (int p = 0; p < n_drafts; ++p) {
        const int32_t * cand_p = cand_host.data() + size_t(p) * K;
        const float * row = table_host.data() + (size_t(p) * K + size_t(sender)) * K;
        int best = 0;
        for (int k = 1; k < K; ++k) {
            if (row[k] > row[best] || (row[k] == row[best] && cand_p[k] < cand_p[best]))
                best = k;
        }
        sender = best;
        drafts.push_back(cand_p[best]);
    }
    return drafts;
}

} // namespace tidal
