#include "internal.hpp"
#include "cache_store.hpp"
#include "sampling.hpp"
#include "prefill_tensor.hpp"
#include "prefill_chunks.hpp"
#include "kv_export.hpp"
#include "profiler.hpp"
#include "vision.hpp"
#include "drafter.hpp"
#include "device.hpp"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <deque>
#include <filesystem>
#include <map>
#include <numeric>
#include <optional>

namespace tidal {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
Context context(size_t bytes) {
    Context result(ggml_init({bytes, nullptr, true}), ggml_free);
    if (!result) throw std::runtime_error("Cannot allocate ggml context");
    return result;
}
Backend make_backend(const Options & opts) {
    if (opts.kv_placement != KVPlacement::CPU && opts.kv_placement != KVPlacement::GPU)
        throw std::invalid_argument("Invalid KV placement");
    if (opts.kv_placement == KVPlacement::GPU && !gpu_backend(opts.backend))
        throw std::invalid_argument("GPU KV placement requires a GPU backend (--backend cuda or vulkan); no CPU fallback");
    if (opts.threads < 1 || opts.threads > 256 || opts.device < 0)
        throw std::invalid_argument("Invalid thread count or device index");
    return init_backend(opts.backend, opts.device, opts.threads);
}

// Each phase owns its graph storage. All nodes go to one backend; no scheduler
// capable of silently moving an unsupported GPU operation to the CPU is used.
class Graph {
public:
    Profiler & profiler;
    std::string phase, backend_label;
    int position, layer;
    ProfileScope build_scope;
    Context ctx;
    Buffer storage{nullptr, ggml_backend_buffer_free};
    ggml_cgraph * graph;
    ggml_backend_t backend;
    PrefillMemory * memory = nullptr;
    // Decode graphs borrow an engine-owned allocator so each token reuses one
    // device compute buffer instead of allocating and freeing per graph.
    ggml_gallocr * shared = nullptr;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{nullptr, ggml_gallocr_free};
    size_t allocated_bytes = 0;
    bool memory_graph = false;
    bool reserved = false;
    std::function<void()> before_compute;
    Statistics & stats;
    bool device;
    std::vector<std::function<void()>> uploads;
    Graph(ggml_backend_t b, Statistics & s, bool d, Profiler & p,
          std::string ph, int pos, int l, PrefillMemory * mem = nullptr, ggml_gallocr * alloc = nullptr, size_t nodes = 2048)
        : profiler(p), phase(std::move(ph)), backend_label(ggml_backend_name(b)), position(pos), layer(l),
          build_scope(&p, "host", "graph_build", phase, pos, l, "CPU"),
          ctx(context(std::max<size_t>(4, nodes / 512) * 1024 * 1024)),
          graph(ggml_new_graph_custom(ctx.get(), nodes, false)),
          backend(b), memory(mem), shared(alloc), stats(s), device(d) {}
    ~Graph() {
        if (launched) ggml_backend_synchronize(backend);
        ProfileScope release(&profiler, "host", "graph_free", phase, position, layer, "CPU");
        storage.reset();
        allocator.reset();
        if (memory_graph) memory->end_graph();
        if (memory && allocated_bytes) memory->release(allocated_bytes);
        ctx.reset();
    }
    ggml_context * c() { return ctx.get(); }
    void add(ggml_tensor * t) { if (memory) ggml_set_output(t); ggml_build_forward_expand(graph, t); }
    // Read back after run(): a shared allocator may otherwise reuse its memory.
    void output(ggml_tensor * t) { ggml_set_output(t); ggml_build_forward_expand(graph, t); }
    // Fused graphs attribute node ranges to their original phase and layer so
    // node profiles stay comparable with per-sublayer graphs.
    struct Section { int end; std::string phase; int layer; };
    std::vector<Section> sections;
    void mark(ggml_tensor * t, std::string ph, int l) {
        if (t) ggml_build_forward_expand(graph, t);
        const int n = ggml_graph_n_nodes(graph);
        if (n > (sections.empty() ? 0 : sections.back().end)) sections.push_back({n, std::move(ph), l});
    }
    bool allocated_inputs() const { return memory || shared; }
    // Per-token data of a reusable decode graph. Their values change between
    // runs while the graph topology does not.
    ggml_tensor * token_input = nullptr, * position_input = nullptr, * kv_row_input = nullptr, * mask_input = nullptr;
    ggml_tensor * finite = nullptr;
    int kv_padded = 0;
    // Reusable CPU-KV decode segments: one I32 input carries the per-token
    // scalars {position, index-cache row, raw-index ring row}, another the
    // MRoPE position {t, h, w, t} of the current block's first token. RoPE
    // positions must start a buffer-aligned tensor: Vulkan's RoPE ignores the
    // offset of a position view that is not aligned to its storage buffer.
    ggml_tensor * scalars = nullptr, * block_positions = nullptr;
    ggml_tensor * block_mask = nullptr;   // 0 for complete QSA blocks, -inf beyond
    ggml_tensor * extra_input = nullptr;  // tail token indices for native top_k_mask
    ggml_tensor * open_input = nullptr;   // -inf for complete QSA blocks, 0 beyond (composed mask)
    int qsa_padded = 0;                   // scored block count, fixed per graph
    int qsa_complete = -1;                // complete block count last uploaded into block_mask/open_input
    ggml_tensor * input(ggml_type type, int64_t n) {
        auto * t = ggml_new_tensor_1d(c(), type, n);
        ggml_set_input(t);
        return t;
    }
    ggml_tensor * integer(int32_t value) {
        return integers({value});
    }
    ggml_tensor * integers(const std::vector<int32_t> & values) {
        auto * t = ggml_new_tensor_1d(c(), GGML_TYPE_I32, int64_t(values.size()));
        if (allocated_inputs()) ggml_set_input(t);
        uploads.emplace_back([this, t, values] { put(t, values.data(), values.size() * sizeof(int32_t)); });
        return t;
    }
    ggml_tensor * floats(const std::vector<float> & values) {
        auto * t = ggml_new_tensor_1d(c(), GGML_TYPE_F32, int64_t(values.size()));
        if (allocated_inputs()) ggml_set_input(t);
        uploads.emplace_back([this, t, values] { put(t, values.data(), values.size() * sizeof(float)); });
        return t;
    }
    void put(ggml_tensor * t, const void * data, size_t size) { put_at(t, data, 0, size); }
    void put_at(ggml_tensor * t, const void * data, size_t offset, size_t size) {
        // Graph allocators skip inputs whose consumers were never expanded.
        if (!t->buffer && !t->data) return;
        ProfileScope transfer(&profiler, "transfer", device ? "H2D" : "host_write", phase, position, layer, backend_label);
        transfer.event.bytes = size;
        auto start = Clock::now();
        ggml_backend_tensor_set(t, data, offset, size);
        stats.transfer_ms += elapsed(start);
        if (device) stats.host_to_device_bytes += size;
    }
    template<class T> std::vector<T> get(ggml_tensor * t) {
        std::vector<T> values(size_t(ggml_nelements(t)));
        if (values.size() * sizeof(T) != ggml_nbytes(t) || !ggml_is_contiguous(t))
            throw std::logic_error("Readback must be contiguous with matching type");
        ProfileScope transfer(&profiler, "transfer", device ? "D2H" : "host_read", phase, position, layer, backend_label);
        transfer.event.bytes = ggml_nbytes(t);
        auto start = Clock::now();
        ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
        stats.transfer_ms += elapsed(start);
        if (device) stats.device_to_host_bytes += ggml_nbytes(t);
        return values;
    }
    void reserve() {
        if (reserved) return;
        build_scope.finish();
        ProfileScope validation(&profiler, "host", "supports_op", phase, position, layer, "CPU");
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(backend, node))
                throw std::runtime_error(std::string(ggml_backend_name(backend)) + " does not support " +
                                         ggml_op_name(node->op) + "; no CPU fallback");
        }
        validation.finish();
        ProfileScope allocation(&profiler, "host", "graph_allocate", phase, position, layer, "CPU");
        if (memory) {
            if (memory->alloc_graph(backend, graph)) {
                memory_graph = true;
            } else {
                allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
                if (!allocator) throw std::runtime_error("Cannot create prefill graph allocator");
                size_t bytes = 0;
                ggml_gallocr_reserve_n_size(allocator.get(), graph, nullptr, nullptr, &bytes);
                memory->acquire(bytes); allocated_bytes = bytes;
                if (!ggml_gallocr_reserve(allocator.get(), graph)) throw PrefillAllocationError("Insufficient VRAM for prefill graph reservation");
                if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) throw PrefillAllocationError("Insufficient VRAM for prefill graph allocation");
            }
        } else if (shared) {
            // The previous decode graph has completed (run() synchronizes), so a
            // buffer growth inside the allocator cannot free memory in use.
            if (!ggml_gallocr_alloc_graph(shared, graph)) throw std::runtime_error("Decode graph allocation failed");
        } else {
            storage.reset(ggml_backend_alloc_ctx_tensors(c(), backend));
            if (!storage) throw std::runtime_error("Graph allocation failed");
        }
        allocation.finish();
        reserved = true;
    }
    // Asynchronous execution: launch() enqueues the graph and returns; wait()
    // synchronizes. Node profiling keeps its synchronous per-op replay.
    bool launched = false;
    ggml_status launch_status = GGML_STATUS_SUCCESS;
    Clock::time_point launch_start;
    std::unique_ptr<ProfileScope> launch_scope;
    void launch() {
        if (profiler.mode == ProfileMode::Nodes) { run(); return; }
        reserve();
        for (auto & upload : uploads) upload();
        if (before_compute) before_compute();
        launch_scope = std::make_unique<ProfileScope>(&profiler, "graph", "compute", phase, position, layer, backend_label);
        launch_start = Clock::now();
        launch_status = ggml_backend_graph_compute_async(backend, graph);
        launched = true;
    }
    void wait() {
        if (!launched) return;
        launched = false;
        ggml_backend_synchronize(backend);
        stats.graph_ms += elapsed(launch_start);
        launch_scope.reset();
        if (launch_status != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml graph execution failed");
        stats.device_graph_nodes += ggml_graph_n_nodes(graph);
    }
    void run() {
        reserve();
        for (auto & upload : uploads) upload();
        if (before_compute) before_compute();
        ProfileScope compute(&profiler, "graph", "compute", phase, position, layer, backend_label);
        auto start = Clock::now();
        ggml_status status = GGML_STATUS_SUCCESS;
        if (profiler.mode == ProfileMode::Nodes) {
            // Reuse allocated tensors; execute each node exactly once in graph
            // order. This intentionally disables fusion and synchronizes per op.
            auto * single = ggml_new_graph_custom(c(), 1, false);
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                auto * node = ggml_graph_node(graph, i);
                ggml_graph_clear(single);
                ggml_graph_add_node(single, node);
                auto section = std::find_if(sections.begin(), sections.end(), [i](const Section & x) { return i < x.end; });
                ProfileScope op(&profiler, "node", node->name[0] ? node->name : ggml_op_name(node->op),
                                section == sections.end() ? phase : section->phase, position,
                                section == sections.end() ? layer : section->layer, backend_label);
                op.event.node = i;
                op.event.op = ggml_op_desc(node);
                op.event.dtype = ggml_type_name(node->type);
                op.event.shape.assign(node->ne, node->ne + GGML_MAX_DIMS);
                op.event.bytes = ggml_nbytes(node); // Logical output size, not measured DRAM traffic.
                for (auto * input : node->src) if (input) {
                    op.event.input_types.emplace_back(ggml_type_name(input->type));
                    op.event.input_shapes.emplace_back(input->ne, input->ne + GGML_MAX_DIMS);
                }
                op.restart();
                status = ggml_backend_graph_compute(backend, single);
                if (status != GGML_STATUS_SUCCESS) break;
            }
        } else {
            status = ggml_backend_graph_compute(backend, graph);
        }
        ggml_backend_synchronize(backend);
        stats.graph_ms += elapsed(start);
        if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml graph execution failed");
        stats.device_graph_nodes += ggml_graph_n_nodes(graph);
    }
};

struct LayerState {
    const PLELayer * ple = nullptr;
    ggml_tensor * ple_conv = nullptr;
    ggml_tensor * conv = nullptr;
    ggml_tensor * recurrent = nullptr;
    ggml_tensor * raw_index = nullptr;
    ggml_tensor * index_cache = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * inject = nullptr;
    std::unique_ptr<SparseAttention> attention;
    ggml_tensor * device_keys = nullptr, * device_values = nullptr;
    int device_kv_size = 0;
};
struct Mixed { ggml_tensor * value; ggml_tensor * inject; };
struct Prepared { ggml_tensor * q, * k, * v, * scores, * top; };
}

struct Engine::Impl {
    Options options;
    // The model runs on a GPU backend (CUDA or Vulkan); false for the CPU reference.
    bool gpu;
    Backend backend;
    Model model;
    Config c;
    Statistics stats;
    Profiler profiler;
    Context state_context;
    Buffer state_buffer{nullptr, ggml_backend_buffer_free};
    ggml_tensor * hidden;
    ggml_tensor * last_logits;
    ggml_tensor * kv_token_ids = nullptr;
    uint64_t gpu_kv_bytes = 0;
    std::vector<float> captured_logits;
    std::unique_ptr<Sampler> sampler;
    // Shared by every CPU attention layer; declared before states so it outlives them.
    std::shared_ptr<WorkerPool> attention_pool;
    // Decode-only copies of hyper-connection norm gammas scaled by 1/branches
    // (see mix()); they live in the state buffer, independent of weight eviction.
    std::map<std::string, ggml_tensor *> hc_norm_scaled;
    // Decode-only -exp(A_log) per qwen4exp GDN layer, a constant otherwise
    // recomputed (EXP + NEG) for every token.
    std::map<int, ggml_tensor *> gdn_neg_exp_a;
    // Constant 1/sqrt(index_dim) weights and zero FP16 mask for ggml_lightning_indexer.
    ggml_tensor * index_weights = nullptr, * index_zero_mask = nullptr;
    std::vector<LayerState> states;
    // Hybrid batches: residual input, attention gates and HC injections of the
    // attention layer in flight, for up to options.hybrid_batch_tokens tokens.
    ggml_tensor * batch_hidden = nullptr, * batch_gate = nullptr, * batch_inject = nullptr;
    // Speculative verification (spec_tokens = max_draft_tokens + 1 positions):
    // per-position logits and final hidden rows, GDN state snapshots (slot s at
    // column s - 1), GDN convolution histories and QSA raw-index rows of the
    // batch, from which a partial acceptance restores the state.
    int spec_tokens = 0;
    std::vector<ggml_tensor *> spec_logits;
    ggml_tensor * spec_hidden = nullptr;
    std::map<int, ggml_tensor *> spec_states, spec_conv, spec_raw;
    // MTP: one full-attention block with persistent device KV. Positions below
    // mtp_next have MTP KV rows; mtp_backlog holds the final hidden row of
    // position mtp_next while its next token is pending (mtp_next == position - 1).
    LayerState mtp_state;
    ggml_tensor * mtp_backlog = nullptr;
    int mtp_next = 0;
    int32_t mtp_drafted_for = -1; // token the current MTP row of position - 1 was drafted with
    // Block-diffusion drafter (DSpark, DSpine, DFlash2) and per-batch target feature staging
    // [hidden, target_layers.size(), max_capture] inside state_buffer.
    std::unique_ptr<BlockDrafter> drafter;
    ggml_tensor * draft_capture = nullptr;
    std::vector<int32_t> previous_tokens;
    // Vision tower (Options::vision_model) and recently encoded images by hash.
    std::unique_ptr<VisionEncoder> vision;
    std::deque<std::shared_ptr<const ImageEmbedding>> recent_images;
    // MRoPE position {t, h, w, next} of every consumed (or in-flight) sequence
    // index; `next` is where the following text token's t continues. Text has
    // t == h == w, so text-only RoPE is plain NeoX RoPE at position t.
    std::vector<std::array<int32_t, 4>> rope_table;
    // Image rows of the batch in flight (batch-relative; empty without images)
    // and the single-token override of the sequential reference path.
    std::vector<const float *> injected;
    const float * injected_row = nullptr;
    // Per consumed position: 0 for text, the image hash for image positions.
    std::vector<uint64_t> sequence_hash, pending_hash;
    // Consumed tokens (prompt-cache prefix matching) and host snapshots of the
    // state KV truncation cannot rewind, ordered by ascending position.
    std::vector<int32_t> sequence;
    struct Checkpoint {
        int position;
        Blob state;          // The rollback tensors in order, then `captured` logits.
        size_t captured = 0;
        int mtp_next = 0; int32_t mtp_drafted_for = -1;
        bool pinned = false; // Exempt from options.prompt_cache_checkpoints.
        // Cache store bookkeeping: what the snapshot marks, and the end of the
        // prompt it belongs to (its own position unless it follows a reply).
        SnapshotRole role = SnapshotRole::End;
        int anchor = 0;
    };
    std::deque<Checkpoint> checkpoints;
    // Cache store: state of sequences this engine no longer holds.
    std::unique_ptr<CacheStore> store;
    int store_chunk = 0;     // KV rows per stored chunk.
    int last_prompt_end = 0; // Length of the latest prefill_cached prompt.
    int position = 0;
    bool failed = false;
    PrefillMemory * prefill_memory = nullptr;
    Backend prefill_backend{nullptr, ggml_backend_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> decode_allocator{nullptr, ggml_gallocr_free};
    // CPU KV decode alternates allocators so the next segment can be allocated
    // while the current one still executes.
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> decode_allocator_alt{nullptr, ggml_gallocr_free};
    // Reused while weights stay resident and the KV bucket is unchanged; prefill
    // may evict/reload weights, and reset rewinds the position.
    std::unique_ptr<Graph> decode_graph;

    Impl(const std::string & path, Options opts)
        : options(std::move(opts)), gpu(gpu_backend(options.backend)), backend(make_backend(options)), model(path, backend.get(), options.mtp, options.mtp_model), c(model.config),
          profiler(options.profile, options.nvtx, options.profile_event_limit), state_context(context(1024 * 1024)), states(c.layers) {
        if (options.prefill_chunk_tokens < 0 || options.prefill_attention_tile < 0 || options.prefill_attention_tile > 4096 ||
            (options.prefill_precision != PrefillPrecision::FP16 && options.prefill_precision != PrefillPrecision::BF16) ||
            (options.cpu_kv_precision != CpuKVPrecision::BF16 && options.cpu_kv_precision != CpuKVPrecision::FP16))
            throw std::invalid_argument("Invalid prefill/CPU KV precision or attention tile");
        if (options.context < 0 || options.context > c.context) throw std::invalid_argument("Invalid runtime context capacity");
        if (options.prompt_cache_checkpoints < 0) throw std::invalid_argument("Negative prompt-cache checkpoint count");
        if (options.hybrid_batch_tokens < 0 || options.hybrid_batch_tokens > 4096)
            throw std::invalid_argument("Hybrid batch size must be within 0-4096 tokens");
        if (options.context) c.context = options.context;
        auto * ctx = state_context.get();
        hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.hidden, c.branches);
        if (options.kv_placement == KVPlacement::CPU && gpu && options.hybrid_batch_tokens) {
            const int n = options.hybrid_batch_tokens;
            batch_hidden = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.hidden, c.branches, n);
            batch_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, int64_t(c.q_heads) * c.head_dim, n);
            if (c.architecture == Architecture::Qwen4Exp) batch_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.branches, n);
        }
        if (options.max_draft_tokens < 0 || options.max_draft_tokens > 15)
            throw std::invalid_argument("Draft token count must be within 0-15");
        if (options.max_draft_tokens) {
            spec_tokens = options.max_draft_tokens + 1;
            if (!batch_hidden || spec_tokens > options.hybrid_batch_tokens)
                throw std::invalid_argument("Speculative decoding requires a GPU backend, CPU KV and hybrid batches of at least max_draft_tokens + 1");
            if (!c.ple.layers.empty()) throw std::invalid_argument("Speculative decoding does not support PLE models");
            for (int i = 0; i < spec_tokens; ++i) spec_logits.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.vocab));
            spec_hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, int64_t(c.hidden) * c.branches, spec_tokens);
            const int channels = (2 * c.gdn_key_heads + c.gdn_value_heads) * c.gdn_dim;
            for (int l = 0; l < c.layers; ++l) {
                if (c.is_recurrent(l)) {
                    spec_states[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, int64_t(c.gdn_dim) * c.gdn_dim * c.gdn_value_heads,
                                                        std::max(1, spec_tokens - 1));
                    spec_conv[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.conv_kernel - 1 + spec_tokens, channels);
                } else if (c.architecture == Architecture::Qwen4Exp)
                    spec_raw[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.index_dim, c.block_size - 1 + spec_tokens);
            }
        }
        if (options.mtp) {
            if (!spec_tokens) throw std::invalid_argument("MTP drafting requires max_draft_tokens > 0");
            if (!options.draft_model.empty())
                throw std::invalid_argument("Options::mtp and Options::draft_model are mutually exclusive");
            const auto type = options.prefill_precision == PrefillPrecision::FP16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
            const int dim = attention_dim(), padded = (c.context + 255) / 256 * 256;
            mtp_state.device_keys = ggml_new_tensor_3d(ctx, type, dim, padded, c.kv_heads);
            mtp_state.device_values = ggml_new_tensor_3d(ctx, type, dim, padded, c.kv_heads);
            mtp_backlog = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.hidden);
        } else if (!options.draft_model.empty()) {
            if (!spec_tokens) throw std::invalid_argument("Block drafter requires max_draft_tokens > 0");
            if (options.cache_store.enabled())
                throw std::invalid_argument("Cache store does not yet persist block-drafter KV caches");
            drafter = std::make_unique<BlockDrafter>(options.draft_model, options, c, backend.get(),
                model.at("token_embd.weight"), model.at("output.weight"));
            const int cap = std::max({1, options.hybrid_batch_tokens, spec_tokens});
            draft_capture = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.hidden,
                int64_t(drafter->target_layers().size()), cap);
        } else if (options.draft_type != DrafterType::Auto || options.draft_confidence_threshold != 0.0f) {
            throw std::invalid_argument("draft_type / draft_confidence_threshold requires Options::draft_model");
        }
        last_logits = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.vocab);
        for (int i = 0; i < c.layers; ++i) {
            auto & s = states[i];
            if (c.is_recurrent(i)) {
                const int channels = (2 * c.gdn_key_heads + c.gdn_value_heads) * c.gdn_dim;
                s.conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.conv_kernel - 1, channels);
                s.recurrent = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
                    c.gdn_dim, c.gdn_dim, c.gdn_value_heads, 1);
            } else {
                if (c.architecture == Architecture::Qwen4Exp) {
                    s.raw_index = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.index_dim, c.block_size);
                    s.index_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.index_dim,
                                                  (c.context + c.block_size - 1) / c.block_size);
                    s.inject = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.branches);
                }
                s.gate = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.q_heads * c.head_dim);
                if (options.kv_placement == KVPlacement::GPU) {
                    const auto type = options.prefill_precision == PrefillPrecision::FP16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
                    const int dim = attention_dim(), padded = (c.context+255)/256*256;
                    s.device_keys = ggml_new_tensor_3d(ctx, type, dim, padded, c.kv_heads);
                    s.device_values = ggml_new_tensor_3d(ctx, type, dim, padded, c.kv_heads);
                    gpu_kv_bytes += ggml_nbytes(s.device_keys)+ggml_nbytes(s.device_values);
                } else {
                    if (!attention_pool) attention_pool = std::make_shared<WorkerPool>(options.threads);
                    s.attention = std::make_unique<SparseAttention>(c.q_heads, c.kv_heads, c.head_dim,
                                                                   c.context, options.threads, attention_pool, cpu_kv_type());
                }
            }
        }
        for (const auto & l : c.ple.layers) {
            auto & s = states[l.layer];
            s.ple = &l;
            if (c.ple.conv_kernel > 1)
                s.ple_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.hidden * c.branches,
                                               (c.ple.conv_kernel - 1) * c.ple.ngram_size);
        }
        if (options.kv_placement == KVPlacement::GPU) {
            if (c.architecture == Architecture::Qwen4Exp)
                kv_token_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.context);
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(backend.get()), &free, &total);
            const auto bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, ggml_backend_get_default_buffer_type(backend.get()));
            if (bytes > free)
                throw std::runtime_error("Insufficient VRAM for persistent GPU KV/state: required " +
                    std::to_string(bytes) + ", available " + std::to_string(free) +
                    "; reduce --context or choose --kv-placement cpu; no automatic CPU fallback");
        }
        if (c.architecture == Architecture::Qwen4Exp && c.branches > 1 && (c.branches & (c.branches - 1)) == 0) {
            std::vector<std::string> names{"head.norm"};
            for (int l = 0; l < c.layers; ++l)
                for (const char * part : {"hc_attn", "hc_ffn"}) names.push_back("blk." + std::to_string(l) + "." + part + ".norm");
            for (const auto & n : names) {
                auto * w = model.at(n);
                if (w->type != GGML_TYPE_F32) continue;
                hc_norm_scaled[n] = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, w->ne);
            }
        }
        if (c.architecture == Architecture::Qwen4Exp) {
            for (int l = 0; l < c.layers; ++l) {
                if (!c.is_recurrent(l)) continue;
                auto * w = model.at("blk." + std::to_string(l) + ".gdn.a_log");
                if (w->type == GGML_TYPE_F32) gdn_neg_exp_a[l] = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, w->ne);
            }
            if (native_lightning_indexer()) {
                index_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.index_heads, 1);
                index_zero_mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, (c.context + c.block_size - 1) / c.block_size);
            }
        }
        state_buffer.reset(ggml_backend_alloc_ctx_tensors(ctx, backend.get()));
        if (!state_buffer) throw std::runtime_error("State allocation failed");

        sampler = std::make_unique<Sampler>(c.vocab, options.sampling, backend.get(), options.device, stats, profiler);
        if (!options.vision_model.empty()) {
            if (!c.rope_sections[0] && !c.rope_sections[1] && !c.rope_sections[2])
                throw std::runtime_error("The text model declares no MRoPE sections for image positions");
            vision = std::make_unique<VisionEncoder>(options.vision_model, options, c.hidden);
        } else if (options.vision_placement != VisionPlacement::Auto || options.image_min_tokens || options.image_max_tokens)
            throw std::invalid_argument("Vision options require a vision model");
        if (options.cache_store.enabled()) open_store(path);
        else if (!options.cache_store.directory.empty()) throw std::invalid_argument("A cache store directory requires a disk budget");
        reset();
    }
    void open_store(const std::string & path) {
        const auto & o = options.cache_store;
        if (o.chunk_tokens < 0 || o.branch_tokens < 0) throw std::invalid_argument("Negative cache store chunk or branch size");
        if (o.disk_bytes && o.directory.empty()) throw std::invalid_argument("The cache store's disk budget requires a directory");
        const int block = c.architecture == Architecture::Qwen4Exp ? c.block_size : 1;
        store_chunk = o.chunk_tokens ? o.chunk_tokens : (256 + block - 1) / block * block;
        if (store_chunk % block) throw std::invalid_argument("Cache store chunks must be a multiple of the QSA block size");
        // Stored state is only valid for the files and the layout it came from.
        std::string identity = "tidal cache store 1";
        const auto file = [&](const std::string & name) {
            std::error_code error;
            const auto canonical = std::filesystem::weakly_canonical(name, error);
            identity += "|" + (error ? name : canonical.string());
            identity += ":" + std::to_string(std::filesystem::file_size(name, error));
            identity += ":" + std::to_string(std::filesystem::last_write_time(name, error).time_since_epoch().count());
        };
        file(path);
        if (options.mtp) { identity += "|mtp"; if (!options.mtp_model.empty()) file(options.mtp_model); }
        if (!options.vision_model.empty()) file(options.vision_model);
        identity += "|" + options.backend + (options.kv_placement == KVPlacement::GPU ? "|gpu-kv" : "|cpu-kv") + "|chunk " +
                    std::to_string(store_chunk) + "|context " + std::to_string(c.context) + "|block " + std::to_string(block);
        for (auto * t : rollback_tensors()) identity += ":" + std::to_string(ggml_nbytes(t));
        identity += "|rows " + std::to_string(rows_bytes(rows_of(0, store_chunk, store_chunk - 1)));
        for (const auto & s : states)
            identity += std::string(":") + (s.attention ? ggml_type_name(s.attention->type()) : s.device_keys ? ggml_type_name(s.device_keys->type) : "-");
        if (mtp_state.device_keys) identity += std::string("|mtp rows ") + ggml_type_name(mtp_state.device_keys->type);
        store = std::make_unique<CacheStore>(CacheStore::Config{o.ram_bytes, o.disk_bytes, o.directory, hash_bytes(identity.data(), identity.size())});
    }
    ggml_type cpu_kv_type() const { return options.cpu_kv_precision == CpuKVPrecision::FP16 ? GGML_TYPE_F16 : GGML_TYPE_BF16; }
    Graph graph(const std::string & phase, int layer = -1, int token_offset = 0) {
        return Graph(prefill_backend ? prefill_backend.get() : backend.get(), stats, gpu, profiler, phase, position + token_offset, layer, prefill_memory);
    }
    // Persistent GPU KV keeps every decode operation on the device, so a token
    // runs as one graph with one synchronization on a reused compute buffer.
    bool single_graph_decode(bool capture) const { return options.kv_placement == KVPlacement::GPU && !capture; }
    ggml_gallocr * decode_allocator_get(int which = 0) {
        auto & allocator = which ? decode_allocator_alt : decode_allocator;
        if (!allocator) {
            allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
            if (!allocator) throw std::runtime_error("Cannot create decode graph allocator");
        }
        return allocator.get();
    }
    int attention_dim() const { return c.head_dim <= 64 ? 64 : c.head_dim <= 128 ? 128 : 256; }
    // Store directly in the persistent working format: GPU FP16 KV must not
    // incur the hybrid path's intermediate BF16 rounding or host export.
    void append_device_kv(Graph & g, LayerState & s, ggml_tensor * k, ggml_tensor * v, int first, int count) {
        if (s.device_kv_size != first) throw std::logic_error("GPU KV prefix is inconsistent");
        if (g.kv_row_input && count == 1) {
            // The destination row is data, so a reused graph appends at any position.
            auto row = [&](ggml_tensor * source, ggml_tensor * target) {
                source = ggml_reshape_3d(g.c(), source, c.head_dim, 1, c.kv_heads);
                if (attention_dim() != c.head_dim) source = ggml_pad(g.c(), source, attention_dim()-c.head_dim, 0, 0, 0);
                g.add(ggml_set_rows(g.c(), target, source, g.kv_row_input));
            };
            row(k, s.device_keys); row(v, s.device_values);
            return;
        }
        auto copy = [&](ggml_tensor * source, ggml_tensor * target) {
            source = ggml_reshape_3d(g.c(), source, c.head_dim, c.kv_heads, count);
            source = ggml_cont(g.c(), ggml_permute(g.c(), source, 0, 2, 1, 3));
            source = ggml_pad(g.c(), source, attention_dim()-c.head_dim, 0, 0, 0);
            auto * destination = ggml_view_3d(g.c(), target, attention_dim(), count, c.kv_heads,
                target->nb[1], target->nb[2], size_t(first)*target->nb[1]);
            g.add(ggml_cpy(g.c(), source, destination));
        };
        copy(k, s.device_keys); copy(v, s.device_values);
    }
    // Whether the backend has the fused TOP_K_MASK operator (probed once).
    int top_k_mask_probe = -1;
    bool native_top_k_mask() {
        if (top_k_mask_probe < 0) {
            auto probe = context(64 * 1024);
            auto * ctx = probe.get();
            auto * op = ggml_top_k_mask(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * c.block_size, 1),
                ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1),
                ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.block_size, 1), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.block_size, 1));
            top_k_mask_probe = ggml_backend_supports_op(backend.get(), op) ? 1 : 0;
        }
        return top_k_mask_probe == 1;
    }
    // Whether the GPU backend supports fused BF16 LIGHTNING_INDEXER for this QSA shape.
    int lightning_indexer_probe = -1;
    bool native_lightning_indexer() {
        if (lightning_indexer_probe < 0) {
            if (!gpu || c.architecture != Architecture::Qwen4Exp || c.index_dim <= 0 || c.index_heads <= 0) {
                lightning_indexer_probe = 0;
            } else {
                auto probe = context(64 * 1024);
                auto * ctx = probe.get();
                auto * op = ggml_lightning_indexer(ctx,
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.index_dim, c.index_heads, 1, 1),
                    ggml_new_tensor_4d(ctx, GGML_TYPE_BF16, c.index_dim, 1, 1, 1),
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.index_heads, 1, 1, 1),
                    ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, 1, 1));
                lightning_indexer_probe = ggml_backend_supports_op(backend.get(), op) ? 1 : 0;
            }
        }
        return lightning_indexer_probe == 1;
    }
    // The sparse QSA mask for backends without TOP_K_MASK (Vulkan), composed on
    // the device. `mask` is the causal mask [n_kv, rows] and `top` [k, rows] the
    // picked blocks of each row. `open` [blocks, rows] is 0 for the blocks a row
    // cannot pick (they hold its incomplete tail or lie beyond it) and -inf for
    // its complete blocks; null when every block is complete for every row.
    // Cells of unpicked complete blocks become -inf, all others keep `mask`.
    ggml_tensor * composed_top_k_mask(Graph & g, ggml_tensor * mask, ggml_tensor * top, ggml_tensor * open, int blocks) {
        const int64_t rows = mask->ne[1], k = top->ne[0], cells = int64_t(blocks) * c.block_size;
        auto * kept = open ? ggml_reshape_3d(g.c(), open, 1, blocks, rows)
            : ggml_fill(g.c(), ggml_new_tensor_3d(g.c(), GGML_TYPE_F32, 1, blocks, rows), -INFINITY);
        // In-place row writes: picks of a row are distinct blocks.
        kept = ggml_set_rows(g.c(), kept, ggml_fill(g.c(), ggml_new_tensor_3d(g.c(), GGML_TYPE_F32, 1, k, rows), 0),
                             ggml_reshape_2d(g.c(), top, k, rows));
        auto * sparse = ggml_reshape_2d(g.c(), ggml_repeat_4d(g.c(), kept, c.block_size, blocks, rows, 1), cells, rows);
        if (mask->ne[0] > cells)
            sparse = ggml_concat(g.c(), sparse, ggml_fill(g.c(), ggml_new_tensor_2d(g.c(), GGML_TYPE_F32, mask->ne[0] - cells, rows), 0), 0);
        return ggml_add(g.c(), mask, sparse);
    }
    // The causal mask [n_kv, rows] for rows at positions first.., built on the
    // device: row i sees cells [0, first+i] and the rest are -inf. ggml 1.0
    // removed diag_mask_inf and tri takes only square inputs, so the rows x rows
    // triangle is joined with an open prefix and a closed tail.
    ggml_tensor * causal_mask(Graph & g, int64_t n_kv, int64_t rows, int64_t first) {
        GGML_ASSERT(first >= 0 && first + rows <= n_kv);
        auto * mask = ggml_tri(g.c(), ggml_fill(g.c(), ggml_new_tensor_2d(g.c(), GGML_TYPE_F32, rows, rows), -INFINITY),
                               GGML_TRI_TYPE_UPPER);
        if (first > 0)
            mask = ggml_concat(g.c(), ggml_fill(g.c(), ggml_new_tensor_2d(g.c(), GGML_TYPE_F32, first, rows), 0), mask, 0);
        if (n_kv > first + rows)
            mask = ggml_concat(g.c(), mask,
                ggml_fill(g.c(), ggml_new_tensor_2d(g.c(), GGML_TYPE_F32, n_kv - first - rows, rows), -INFINITY), 0);
        return mask;
    }
    ggml_tensor * flash_attention(Graph & g, ggml_tensor * q, ggml_tensor * keys, ggml_tensor * values,
                                  ggml_tensor * mask, int count, int visible) {
        // FlashAttention reads a permuted Q directly; padding is needed only
        // when the head size is below the kernel's head dimension.
        q = ggml_permute(g.c(), q, 0, 2, 1, 3);
        if (attention_dim() != c.head_dim) q = ggml_pad(g.c(), ggml_cont(g.c(), q), attention_dim()-c.head_dim, 0, 0, 0);
        // A decode graph passes one ready F16 mask shared by every layer.
        if (mask->type != GGML_TYPE_F16)
            mask = ggml_cast(g.c(), ggml_pad(g.c(), mask, 0, (64-count%64)%64, 0, 0), GGML_TYPE_F16);
        auto prefix = [&](ggml_tensor * t) {
            return ggml_view_3d(g.c(), t, attention_dim(), (visible+255)/256*256, c.kv_heads, t->nb[1], t->nb[2], 0);
        };
        auto * result = ggml_flash_attn_ext(g.c(), q, prefix(keys), prefix(values), mask,
            1.0f/std::sqrt(float(c.head_dim)), 0, 0);
        if (c.architecture == Architecture::Qwen4Exp) {
            // Every causal row has at most top_blocks complete blocks plus its
            // incomplete tail. This lets capable backends gather sparse KV.
            const int64_t bound = int64_t(c.top_blocks)*c.block_size+c.block_size-1;
            const int64_t limit = g.kv_padded ? g.kv_padded : visible;
            ggml_flash_attn_ext_set_n_kv_max(result, int32_t(std::min<int64_t>(limit, bound)));
        }
        ggml_prec_set_acc(result, GGML_PREC_F32);
        ggml_set_name(result, ("blk."+std::to_string(g.layer)+".attention.flash").c_str());
        if (attention_dim() == c.head_dim) return result;
        return ggml_cont(g.c(), ggml_view_3d(g.c(), result, c.head_dim, c.q_heads, count,
            result->nb[1], result->nb[2], 0));
    }
    // Appends this token's KV, attends on the device and returns the layer output.
    ggml_tensor * device_attention(Graph & g, int layer, ggml_tensor * h, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                   ggml_tensor * scores, ggml_tensor * top) {
        auto & s = states[layer];
        const int visible = position+1, padded = (visible+255)/256*256;
        const auto p = "blk."+std::to_string(layer)+".";
        append_device_kv(g, s, k, v, position, 1);
        auto * mask = g.mask_input && g.kv_padded == padded ? ggml_reshape_2d(g.c(), g.mask_input, padded, 1)
            : causal_mask(g, padded, 1, position);
        if (top && !native_top_k_mask()) {
            const int blocks = g.scalars ? g.qsa_padded : visible / c.block_size;
            mask = composed_top_k_mask(g, mask, top, g.open_input, blocks);
        } else if (top) {
            const int blocks = g.scalars ? g.qsa_padded : visible / c.block_size;
            ggml_tensor * extra = g.extra_input;
            if (!extra) {
                std::vector<int32_t> tail(c.block_size, -1);
                for (int i = blocks * c.block_size; i < visible; ++i) tail[i - blocks * c.block_size] = i;
                extra = g.integers(tail);
            }
            auto * mapping = ggml_view_2d(g.c(), kv_token_ids, c.block_size, blocks, c.block_size*sizeof(int32_t), 0);
            mask = ggml_top_k_mask(g.c(), mask, ggml_reshape_2d(g.c(), top, top->ne[0], 1),
                ggml_reshape_2d(g.c(), scores, blocks, 1), mapping,
                ggml_reshape_2d(g.c(), extra, c.block_size, 1));
        }
        auto * attended = flash_attention(g, q, s.device_keys, s.device_values, mask, 1, visible);
        attended = ggml_mul(g.c(), ggml_reshape_1d(g.c(), attended, c.q_heads*c.head_dim), ggml_sigmoid(g.c(), s.gate));
        auto * projected = mm(g, p+"attn.out", attended);
        auto * residual = c.architecture == Architecture::Qwen35 ? ggml_add(g.c(), h, projected)
            : combine(g, h, projected, s.inject);
        ++stats.gpu_attention_calls;
        return ffn(g, residual, p);
    }
    Selection finish_device_attention(Graph & g, int layer, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                      ggml_tensor * scores, ggml_tensor * top, bool capture) {
        auto & s = states[layer];
        const int visible = position+1;
        if (top && capture) g.output(top);
        g.add(ggml_cpy(g.c(), device_attention(g, layer, hidden, q, k, v, scores, top), hidden));
        g.run(); s.device_kv_size = visible;
        std::vector<int32_t> selected;
        if (capture) {
            if (c.architecture == Architecture::Qwen4Exp)
                selected = expand_blocks(top ? g.get<int32_t>(top) : std::vector<int32_t>{}, visible, c.block_size);
            else { selected.resize(visible); std::iota(selected.begin(), selected.end(), 0); }
        }
        return {layer, std::move(selected)};
    }
    ggml_tensor * weight(const std::string & n) {
        auto * tensor = model.at(n);
        if (!tensor->data) throw std::logic_error("Weight group is not resident: " + n);
        return tensor;
    }
    ggml_tensor * mm(Graph & g, const std::string & n, ggml_tensor * x) {
        auto * out = ggml_mul_mat(g.c(), weight(n), x);
        // Request F32 accumulation. This does not prescribe operand conversion:
        // CPU dot types and CUDA Q8_1 activation quantization still differ.
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, n.c_str());
        return out;
    }
    ggml_tensor * norm(Graph & g, ggml_tensor * x, const std::string & n) {
        auto * rms = ggml_rms_norm(g.c(), x, c.eps);
        ggml_set_name(rms, (n + ".rms").c_str());
        auto * result = ggml_mul(g.c(), rms, weight(n));
        ggml_set_name(result, n.c_str());
        return result;
    }
    // MRoPE position of a sequence index: consumed or in-flight entries from
    // the table, later indices continue as text.
    std::array<int32_t, 4> rope_entry(int index) const {
        if (index < int(rope_table.size())) return rope_table[size_t(index)];
        const int base = rope_table.empty() ? 0 : rope_table.back()[3];
        const int t = base + index - int(rope_table.size());
        return {t, t, t, t + 1};
    }
    void push_text_positions(int count) {
        for (int i = 0; i < count; ++i) rope_table.push_back(rope_entry(int(rope_table.size())));
    }
    ggml_tensor * rope_multi(Graph & g, ggml_tensor * x, ggml_tensor * positions) {
        int sections[GGML_MROPE_SECTIONS] = {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], 0};
        return ggml_rope_multi(g.c(), x, positions, nullptr, c.rope_dim, sections, GGML_ROPE_TYPE_IMROPE,
                               c.context, c.rope_base, 1, 0, 1, 0, 0);
    }
    // x is [dim, heads, n]: row i rotates at the position of sequence index
    // indices[i]. Interleaved MRoPE with equal axes computes exactly NeoX
    // RoPE (CPU and CUDA kernels share the angle expression), so text-only
    // batches keep the NeoX op.
    ggml_tensor * rope_indices(Graph & g, ggml_tensor * x, const std::vector<int> & indices) {
        const size_t n = indices.size();
        std::vector<int32_t> t(n), all(4 * n);
        bool uniform = true;
        for (size_t i = 0; i < n; ++i) {
            const auto e = rope_entry(indices[i]);
            t[i] = e[0]; all[i] = e[0]; all[n + i] = e[1]; all[2 * n + i] = e[2]; all[3 * n + i] = e[0];
            uniform = uniform && e[1] == e[0] && e[2] == e[0];
        }
        if (uniform) return ggml_rope_ext(g.c(), x, g.integers(t), nullptr, c.rope_dim,
                                          GGML_ROPE_TYPE_NEOX, c.context, c.rope_base, 1, 0, 1, 0, 0);
        return rope_multi(g, x, g.integers(all));
    }
    // One row at sequence index `index`; reusable decode graphs take the text
    // position of the current token from their position input.
    ggml_tensor * rope(Graph & g, ggml_tensor * x, int dim, int heads, int index) {
        x = ggml_reshape_3d(g.c(), ggml_is_contiguous(x) ? x : ggml_cont(g.c(), x), dim, heads, 1);
        if (g.position_input && index == position)
            return ggml_rope_ext(g.c(), x, g.position_input, nullptr, c.rope_dim,
                                 GGML_ROPE_TYPE_NEOX, c.context, c.rope_base, 1, 0, 1, 0, 0);
        return rope_indices(g, x, {index});
    }
    // The state buffer is cleared by reset(), so derived constants are rebuilt there.
    void refresh_derived_weights() {
        if (index_weights) {
            const std::vector<float> weights(size_t(c.index_heads), 1.0f / std::sqrt(float(c.index_dim)));
            ggml_backend_tensor_set(index_weights, weights.data(), 0, weights.size() * sizeof(float));
        }
        if (hc_norm_scaled.empty() && gdn_neg_exp_a.empty()) return;
        Graph g(backend.get(), stats, gpu, profiler, "init.derived", 0, -1, nullptr, nullptr, 4096);
        for (const auto & [n, t] : hc_norm_scaled) g.add(ggml_cpy(g.c(), ggml_scale(g.c(), weight(n), 1.0f / c.branches), t));
        for (const auto & [l, t] : gdn_neg_exp_a)
            g.add(ggml_cpy(g.c(), ggml_neg(g.c(), ggml_exp(g.c(), weight("blk." + std::to_string(l) + ".gdn.a_log"))), t));
        g.run();
    }
    Mixed mix(Graph & g, ggml_tensor * h, const std::string & p, bool inject = true) {
        // Every consumer of the normalized branches (down/inject projections and
        // the branch mean) scales them by 1/branches, so a gamma pre-scaled by
        // 1/branches replaces three SCALE nodes. For a power-of-two branch count
        // the scaling is exact, including the backend's activation quantization.
        const auto scaled = hc_norm_scaled.find(p + ".norm");
        const bool folded = scaled != hc_norm_scaled.end();
        ggml_tensor * x;
        if (folded) {
            auto * rms = ggml_rms_norm(g.c(), h, c.eps);
            ggml_set_name(rms, (p + ".norm.rms").c_str());
            x = ggml_mul(g.c(), rms, scaled->second);
            ggml_set_name(x, (p + ".norm").c_str());
        } else {
            x = norm(g, h, p + ".norm");
        }
        auto * flat = ggml_reshape_1d(g.c(), x, c.hidden * c.branches);
        auto * down = mm(g, p + ".down", flat);
        auto * low = ggml_silu(g.c(), folded ? down : ggml_scale(g.c(), down, 1.0f / c.branches));
        auto * gate = ggml_sigmoid(g.c(), mm(g, p + ".up", low));
        auto * gated = ggml_mul(g.c(), flat, gate);
        auto * mixed = ggml_view_1d(g.c(), gated, c.hidden, 0);
        for (int branch = 1; branch < c.branches; ++branch)
            mixed = ggml_add(g.c(), mixed, ggml_view_1d(g.c(), gated, c.hidden, size_t(branch) * c.hidden * sizeof(float)));
        if (!folded) mixed = ggml_scale(g.c(), mixed, 1.0f / c.branches);
        ggml_tensor * injection = nullptr;
        if (inject) {
            auto * logits = mm(g, p + ".inject", flat);
            injection = ggml_scale(g.c(), ggml_sigmoid(g.c(), folded ? logits : ggml_scale(g.c(), logits, 1.0f / c.branches)), 2.0f);
        }
        return {mixed, injection};
    }
    ggml_tensor * combine(Graph & g, ggml_tensor * h, ggml_tensor * output, ggml_tensor * injection) {
        auto * out = ggml_reshape_2d(g.c(), output, c.hidden, 1);
        auto * repeated = ggml_repeat(g.c(), out, h);
        auto * gates = ggml_reshape_2d(g.c(), injection, 1, c.branches);
        return ggml_add(g.c(), h, ggml_mul(g.c(), repeated, gates));
    }
    ggml_tensor * ffn(Graph & g, ggml_tensor * h, const std::string & p) {
        if (c.architecture == Architecture::Qwen35) {
            auto * x = norm(g, h, p + "ffn_norm");
            // GLU form lets the CUDA backend fuse gate/up matvecs with the activation.
            auto * active = ggml_swiglu_split(g.c(), mm(g, p + "ffn.gate", x), mm(g, p + "ffn.up", x));
            return ggml_add(g.c(), h, mm(g, p + "ffn.down", active));
        }
        auto mixed = mix(g, h, p + "hc_ffn");
        if (c.experts) return combine(g, h, moe(g, mixed.value, p + "ffn."), mixed.inject);
        auto * v = ggml_swiglu_split(g.c(), mm(g, p + "ffn.gate", mixed.value), mm(g, p + "ffn.up", mixed.value));
        return combine(g, h, mm(g, p + "ffn.down", v), mixed.inject);
    }
    ggml_tensor * moe(Graph & g, ggml_tensor * x, const std::string & p) {
        // Match ggml's fused topk-moe, gate/up/SwiGLU (+ shared expert), and weighted reduction patterns.
        auto * probabilities = ggml_soft_max(g.c(), mm(g, p + "router", x));
        auto * probs_reshaped = ggml_reshape_3d(g.c(), probabilities, 1, c.experts, 1);
        auto * ids = ggml_argsort_top_k(g.c(), probabilities, c.experts_used);
        ggml_set_name(ids, (p + "expert_ids").c_str());
        auto * selected = ggml_get_rows(g.c(), probs_reshaped, ids);
        if (c.norm_topk) {
            selected = ggml_reshape_2d(g.c(), selected, c.experts_used, 1);
            auto * sum = ggml_clamp(g.c(), ggml_sum_rows(g.c(), selected), 1e-20f, INFINITY);
            selected = ggml_div(g.c(), selected, sum);
            selected = ggml_reshape_3d(g.c(), selected, 1, c.experts_used, 1);
        }
        ggml_set_name(selected, (p + "routing_weights").c_str());
        ggml_build_forward_expand(g.graph, selected);
        auto expert_mm = [&](const char * name, ggml_tensor * input) {
            auto * out = ggml_mul_mat_id(g.c(), weight(p + name), input, ids);
            // The pinned CUDA MUL_MAT_ID rejects GGML_PREC_F32 overrides;
            // leave the backend's native expert accumulation policy intact.
            ggml_set_name(out, (p + name).c_str());
            return out;
        };
        auto * input = ggml_reshape_3d(g.c(), x, c.hidden, 1, 1);
        auto * active = ggml_swiglu_split(g.c(), expert_mm("gate_exps", input), expert_mm("up_exps", input));
        ggml_build_forward_expand(g.graph, active);
        ggml_tensor * shared_active = nullptr;
        if (c.shared_ffn) {
            shared_active = ggml_swiglu_split(g.c(), mm(g, p + "shared.gate", x), mm(g, p + "shared.up", x));
            ggml_build_forward_expand(g.graph, shared_active);
        }
        auto * outputs = expert_mm("down_exps", active);
        auto * weighted = ggml_mul(g.c(), outputs, selected);
        auto * result = ggml_view_2d(g.c(), weighted, c.hidden, 1, weighted->nb[2], 0);
        for (int i = 1; i < c.experts_used; ++i)
            result = ggml_add(g.c(), result, ggml_view_2d(g.c(), weighted, c.hidden, 1,
                                                          weighted->nb[2], size_t(i) * weighted->nb[1]));
        if (shared_active) {
            auto * shared = mm(g, p + "shared.down", shared_active);
            auto * gate = ggml_sigmoid(g.c(), mm(g, p + "shared_gate", x));
            result = ggml_add(g.c(), result, ggml_mul(g.c(), shared, gate));
        }
        return result;
    }
    ggml_tensor * repeat_gdn_heads(Graph & g, ggml_tensor * x) {
        // Native qwen35 GGUFs reorder V heads to ggml's tiled broadcast order.
        if (c.architecture == Architecture::Qwen35)
            return ggml_repeat_4d(g.c(), x, c.gdn_dim, c.gdn_value_heads, 1, 1);
        // ggml's fused GDN broadcasts by tiling; Qwen requires repeat_interleave.
        // Repeating a unit axis between dim and key heads gives value head
        // h = key_head * repeat + j in one REPEAT instead of a per-head CONCAT chain.
        const int repeat = c.gdn_value_heads / c.gdn_key_heads;
        auto * unit = ggml_reshape_4d(g.c(), ggml_is_contiguous(x) ? x : ggml_cont(g.c(), x), c.gdn_dim, 1, c.gdn_key_heads, 1);
        return ggml_reshape_4d(g.c(), ggml_repeat_4d(g.c(), unit, c.gdn_dim, repeat, c.gdn_key_heads, 1),
                               c.gdn_dim, c.gdn_value_heads, 1, 1);
    }
    void ple_layer(int layer, int32_t token) {
        ProfileScope scope(&profiler, "layer", "ple", "ple", position, layer, ggml_backend_name(backend.get()));
        auto g = graph("ple", layer);
        g.add(ggml_cpy(g.c(), build_ple(g, layer, token, hidden), hidden));
        g.run();
    }
    ggml_tensor * build_ple(Graph & g, int layer, int32_t token, ggml_tensor * hidden) {
        auto & s = states[layer];
        ProfileScope hash(&profiler, "host", "ngram_hash", "ple", position, layer, "CPU");
        auto rows = ple_rows(c.ple, *s.ple, token, previous_tokens);
        hash.finish();
        const auto p = "blk." + std::to_string(layer) + ".ple.";
        auto * emb = ggml_get_rows(g.c(), weight(p + "embedding"), g.integers(rows));
        ggml_set_name(emb, (p + "lookup").c_str());
        emb = ggml_reshape_1d(g.c(), emb, c.ple.embedding_dim);
        auto * key = norm(g, ggml_reshape_2d(g.c(), mm(g, p + "key", emb), c.hidden, c.branches), p + "norm_key");
        auto * query = norm(g, hidden, p + "norm_query");
        auto * score = ggml_scale(g.c(), ggml_sum_rows(g.c(), ggml_mul(g.c(), key, query)),
                                  1.0f / std::sqrt(float(c.hidden)));
        auto * magnitude = ggml_sqrt(g.c(), ggml_clamp(g.c(), ggml_abs(g.c(), score), 1e-6f, INFINITY));
        auto * gate = ggml_sigmoid(g.c(), ggml_mul(g.c(), ggml_sgn(g.c(), score), magnitude));
        ggml_set_name(gate, (p + "gate").c_str());
        auto * value = ggml_repeat(g.c(), mm(g, p + "value", emb), hidden);
        auto * gated = ggml_mul(g.c(), value, gate);
        ggml_set_name(gated, (p + "gated_value").c_str());
        const int channels = c.hidden * c.branches;
        auto * normalized = ggml_reshape_2d(g.c(), norm(g, gated, p + "norm_conv"), channels, 1);
        auto * history = s.ple_conv ? ggml_concat(g.c(), s.ple_conv, normalized, 1) : normalized;
        auto * kernel = weight(p + "conv");
        ggml_tensor * convolved = nullptr;
        for (int k = 0; k < c.ple.conv_kernel; ++k) {
            auto * input = ggml_view_1d(g.c(), history, channels, size_t(k * c.ple.ngram_size) * history->nb[1]);
            auto * tap = ggml_cont(g.c(), ggml_view_2d(g.c(), kernel, 1, channels, kernel->nb[1], k * kernel->nb[0]));
            auto * term = ggml_mul(g.c(), input, ggml_reshape_1d(g.c(), tap, channels));
            ggml_set_name(term, (p + "conv.tap." + std::to_string(k)).c_str());
            convolved = convolved ? ggml_add(g.c(), convolved, term) : term;
        }
        convolved = ggml_reshape_2d(g.c(), ggml_silu(g.c(), convolved), c.hidden, c.branches);
        ggml_set_name(convolved, (p + "conv_silu").c_str());
        auto * result = ggml_add(g.c(), hidden, ggml_add(g.c(), gated, convolved));
        if (s.ple_conv) {
            // Expand the result first: the history tail overwrites the state it reads.
            ggml_build_forward_expand(g.graph, result);
            auto * tail = ggml_view_2d(g.c(), history, channels, s.ple_conv->ne[1], history->nb[1], history->nb[1]);
            g.add(ggml_cpy(g.c(), tail, s.ple_conv));
        }
        return result;
    }
    void linear_layer(int layer) {
        ProfileScope scope(&profiler, "layer", "gdn", "gdn", position, layer, ggml_backend_name(backend.get()));
        auto g = graph("gdn", layer);
        g.add(ggml_cpy(g.c(), build_linear(g, layer, hidden), hidden));
        g.run();
    }
    ggml_tensor * build_linear(Graph & g, int layer, ggml_tensor * hidden) {
        auto & s = states[layer];
        const std::string p = "blk." + std::to_string(layer) + ".";
        auto mixed = c.architecture == Architecture::Qwen35
            ? Mixed{norm(g, hidden, p + "attn_norm"), nullptr} : mix(g, hidden, p + "hc_attn");
        auto * qkv = mm(g, p + "gdn.qkv", mixed.value);
        const int kd = c.gdn_key_heads * c.gdn_dim, vd = c.gdn_value_heads * c.gdn_dim;
        const int channels = 2 * kd + vd;
        auto * row = ggml_reshape_2d(g.c(), qkv, 1, channels);
        auto * history = ggml_concat(g.c(), s.conv, row, 0);
        auto * convolved = ggml_silu(g.c(), ggml_ssm_conv(g.c(), history, weight(p + "gdn.conv")));
        ggml_set_name(convolved->src[0], (p + "gdn.convolution").c_str());
        ggml_set_name(convolved, (p + "gdn.conv_silu").c_str());
        auto * q = ggml_reshape_2d(g.c(), ggml_view_1d(g.c(), convolved, kd, 0), c.gdn_dim, c.gdn_key_heads);
        auto * k = ggml_reshape_2d(g.c(), ggml_view_1d(g.c(), convolved, kd, size_t(kd) * sizeof(float)),
                                  c.gdn_dim, c.gdn_key_heads);
        auto * v = ggml_reshape_4d(g.c(), ggml_view_1d(g.c(), convolved, vd, size_t(2 * kd) * sizeof(float)),
                                  c.gdn_dim, c.gdn_value_heads, 1, 1);
        // Qwen uses x / sqrt(sum(x*x) + eps), whereas ggml_l2_norm clamps
        // sqrt(sum) to eps. RMSNorm with eps/d followed by 1/sqrt(d) is exact.
        const float scale = 1.0f / std::sqrt(float(c.gdn_dim));
        const float l2_eps = c.architecture == Architecture::Qwen35 ? 1e-6f : c.eps;
        q = ggml_scale(g.c(), ggml_rms_norm(g.c(), q, l2_eps / c.gdn_dim), scale);
        k = ggml_scale(g.c(), ggml_rms_norm(g.c(), k, l2_eps / c.gdn_dim), scale);
        // GATED_DELTA_NET tiles key heads over value heads (head % key_heads) on
        // CPU and CUDA, which is exactly the native qwen35 layout.
        if (c.architecture == Architecture::Qwen35) {
            q = ggml_reshape_4d(g.c(), q, c.gdn_dim, c.gdn_key_heads, 1, 1);
            k = ggml_reshape_4d(g.c(), k, c.gdn_dim, c.gdn_key_heads, 1, 1);
        } else {
            q = repeat_gdn_heads(g, q); k = repeat_gdn_heads(g, k);
        }
        auto * a = ggml_softplus(g.c(), ggml_add(g.c(), mm(g, p + "gdn.a", mixed.value), weight(p + "gdn.dt_bias")));
        // qwen35 GGUF stores -exp(A_log), while the tidal schema stores A_log.
        const auto neg_exp = gdn_neg_exp_a.find(layer);
        auto * decay = c.architecture == Architecture::Qwen35 ? ggml_mul(g.c(), weight(p + "gdn.a_log"), a)
            : neg_exp != gdn_neg_exp_a.end() ? ggml_mul(g.c(), neg_exp->second, a)   // -(e*a) == (-e)*a exactly
            : ggml_neg(g.c(), ggml_mul(g.c(), ggml_exp(g.c(), weight(p + "gdn.a_log")), a));
        auto * beta = ggml_sigmoid(g.c(), mm(g, p + "gdn.b", mixed.value));
        decay = ggml_reshape_4d(g.c(), decay, 1, c.gdn_value_heads, 1, 1);
        beta = ggml_reshape_4d(g.c(), beta, 1, c.gdn_value_heads, 1, 1);
        auto * packed = ggml_gated_delta_net(g.c(), q, k, v, decay, beta, s.recurrent, 1);
        ggml_set_name(packed, (p + "gdn.recurrence").c_str());
        auto * output = ggml_reshape_2d(g.c(), ggml_view_1d(g.c(), packed, vd, 0), c.gdn_dim, c.gdn_value_heads);
        auto * z = ggml_reshape_2d(g.c(), mm(g, p + "gdn.z", mixed.value), c.gdn_dim, c.gdn_value_heads);
        output = ggml_mul(g.c(), norm(g, output, p + "gdn.norm"), ggml_silu(g.c(), z));
        output = mm(g, p + "gdn.out", ggml_reshape_1d(g.c(), output, vd));
        auto * h = c.architecture == Architecture::Qwen35 ? ggml_add(g.c(), hidden, output)
                                                        : combine(g, hidden, output, mixed.inject);
        auto * result = ffn(g, h, p);
        ggml_build_forward_expand(g.graph, result);
        auto * tail = ggml_view_2d(g.c(), history, c.conv_kernel - 1, channels, history->nb[1], sizeof(float));
        g.add(ggml_cpy(g.c(), tail, s.conv));
        auto * next_state = ggml_view_1d(g.c(), packed, int64_t(c.gdn_dim) * vd, size_t(vd) * sizeof(float));
        g.add(ggml_cpy(g.c(), next_state, s.recurrent));
        return result;
    }
    Prepared sparse_prepare(Graph & g, int layer, ggml_tensor * hidden) {
        auto & s = states[layer];
        const std::string p = "blk." + std::to_string(layer) + ".";
        auto mixed = mix(g, hidden, p + "hc_attn");
        auto * qg = mm(g, p + "attn.qg", mixed.value);
        auto * q = ggml_cont(g.c(), ggml_view_2d(g.c(), qg, c.head_dim, c.q_heads,
                                               size_t(2 * c.head_dim) * sizeof(float), 0));
        auto * gate = ggml_cont(g.c(), ggml_view_2d(g.c(), qg, c.head_dim, c.q_heads,
            size_t(2 * c.head_dim) * sizeof(float), size_t(c.head_dim) * sizeof(float)));
        q = rope(g, norm(g, q, p + "attn.q_norm"), c.head_dim, c.q_heads, position);
        auto * k = ggml_reshape_2d(g.c(), mm(g, p + "attn.k", mixed.value), c.head_dim, c.kv_heads);
        k = rope(g, norm(g, k, p + "attn.k_norm"), c.head_dim, c.kv_heads, position);
        auto * v = mm(g, p + "attn.v", mixed.value);
        g.add(q); g.add(k); g.add(v);
        g.add(ggml_cpy(g.c(), gate, s.gate));
        g.add(ggml_cpy(g.c(), mixed.inject, s.inject));

        auto * iq = ggml_reshape_2d(g.c(), mm(g, p + "index.q", mixed.value), c.index_dim, c.index_heads);
        iq = rope(g, norm(g, iq, p + "index.q_norm"), c.index_dim, c.index_heads, position);
        auto * raw = mm(g, p + "index.k", mixed.value);
        const int visible = position + 1, complete = visible / c.block_size;
        if (g.scalars) {
            // Position-independent form: every token pools its current block into
            // index-cache row position / block_size. Rows of incomplete blocks are
            // masked out of scoring and overwritten once the block completes, so
            // the completing token writes exactly what the conditional form wrote.
            auto scalar = [&](int i) { return ggml_view_1d(g.c(), g.scalars, 1, size_t(i) * sizeof(int32_t)); };
            auto * pooled = raw;
            for (int i = 0; i < c.block_size - 1; ++i)
                pooled = ggml_add(g.c(), pooled, ggml_view_1d(g.c(), s.raw_index, c.index_dim,
                                                           size_t(i) * c.index_dim * sizeof(float)));
            pooled = ggml_scale(g.c(), pooled, 1.0f / c.block_size);
            // Block keys rotate at the MRoPE position of the block's first token,
            // which may be an image position.
            if (!g.block_positions) g.block_positions = g.input(GGML_TYPE_I32, 4);
            pooled = rope_multi(g, ggml_reshape_3d(g.c(), norm(g, pooled, p + "index.k_norm"), c.index_dim, 1, 1),
                                g.block_positions);
            g.add(ggml_set_rows(g.c(), s.index_cache, ggml_reshape_2d(g.c(), pooled, c.index_dim, 1), scalar(1)));
            g.add(ggml_set_rows(g.c(), s.raw_index, ggml_reshape_2d(g.c(), raw, c.index_dim, 1), scalar(2)));
            ggml_tensor * top = nullptr, * scores = nullptr;
            if (g.qsa_padded > 0) {
                auto * cache = ggml_view_2d(g.c(), s.index_cache, c.index_dim, g.qsa_padded, s.index_cache->nb[1], 0);
                if (native_lightning_indexer()) {
                    scores = ggml_reshape_1d(g.c(), ggml_lightning_indexer(g.c(), iq,
                        ggml_reshape_3d(g.c(), cache, c.index_dim, 1, g.qsa_padded), index_weights, g.block_mask), g.qsa_padded);
                    ggml_set_name(scores, (p + "index.scores").c_str());
                } else {
                    scores = ggml_mul_mat(g.c(), ggml_cast(g.c(), cache, GGML_TYPE_F32),
                                          ggml_reshape_2d(g.c(), iq, c.index_dim, c.index_heads));
                    ggml_prec_set_acc(scores, GGML_PREC_F32);
                    ggml_set_name(scores, (p + "index.scores").c_str());
                    scores = ggml_relu(g.c(), scores);
                    scores = ggml_sum_rows(g.c(), ggml_cont(g.c(), ggml_transpose(g.c(), scores)));
                    scores = ggml_scale(g.c(), ggml_reshape_1d(g.c(), scores, g.qsa_padded), 1.0f / std::sqrt(float(c.index_dim)));
                    scores = ggml_add(g.c(), scores, g.block_mask);   // x + 0 == x for complete blocks
                }
                top = ggml_cont(g.c(), ggml_top_k(g.c(), scores, std::min(c.top_blocks, g.qsa_padded)));
                ggml_set_name(top, (p + "index.top_k").c_str());
                g.add(top);
            }
            return {q, k, v, scores, top};
        }
        if (visible % c.block_size == 0) {
            auto * pooled = raw;
            for (int i = 0; i < c.block_size - 1; ++i)
                pooled = ggml_add(g.c(), pooled, ggml_view_1d(g.c(), s.raw_index, c.index_dim,
                                                           size_t(i) * c.index_dim * sizeof(float)));
            pooled = ggml_scale(g.c(), pooled, 1.0f / c.block_size);
            pooled = rope(g, norm(g, pooled, p + "index.k_norm"), c.index_dim, 1, visible - c.block_size);
            auto * dst = ggml_view_1d(g.c(), s.index_cache, c.index_dim,
                                     size_t(complete - 1) * c.index_dim * sizeof(ggml_bf16_t));
            // This write is explicitly ordered before the scoring graph reads the cache.
            g.add(ggml_cpy(g.c(), pooled, dst));
        }
        auto * raw_slot = ggml_view_1d(g.c(), s.raw_index, c.index_dim,
                                       size_t(position % c.block_size) * c.index_dim * sizeof(float));
        g.add(ggml_cpy(g.c(), raw, raw_slot));
        ggml_tensor * top = nullptr, * scores = nullptr;
        if (complete > 0) {
            auto * cache = ggml_view_2d(g.c(), s.index_cache, c.index_dim, complete, s.index_cache->nb[1], 0);
            if (native_lightning_indexer()) {
                auto * zero_mask = ggml_view_1d(g.c(), index_zero_mask, complete, 0);
                scores = ggml_reshape_1d(g.c(), ggml_lightning_indexer(g.c(), iq,
                    ggml_reshape_3d(g.c(), cache, c.index_dim, 1, complete), index_weights, zero_mask), complete);
                ggml_set_name(scores, (p + "index.scores").c_str());
            } else {
                // Widen only the compressed index cache, on-device. F32 scoring avoids
                // CPU/CUDA BF16 matvec input-rounding differences at the top-k boundary.
                scores = ggml_mul_mat(g.c(), ggml_cast(g.c(), cache, GGML_TYPE_F32),
                                            ggml_reshape_2d(g.c(), iq, c.index_dim, c.index_heads));
                ggml_prec_set_acc(scores, GGML_PREC_F32);
                ggml_set_name(scores, (p + "index.scores").c_str());
                scores = ggml_relu(g.c(), scores);
                scores = ggml_sum_rows(g.c(), ggml_cont(g.c(), ggml_transpose(g.c(), scores)));
                scores = ggml_scale(g.c(), ggml_reshape_1d(g.c(), scores, complete), 1.0f / std::sqrt(float(c.index_dim)));
            }
            top = ggml_cont(g.c(), ggml_top_k(g.c(), scores, std::min(c.top_blocks, complete)));
            ggml_set_name(top, (p + "index.top_k").c_str());
            g.add(top);
        }
        return {q, k, v, scores, top};
    }
    Selection sparse_layer(int layer, bool capture = true) {
        ProfileScope scope(&profiler, "layer", "qsa", "qsa", position, layer, ggml_backend_name(backend.get()));
        auto & s = states[layer];
        const std::string p = "blk." + std::to_string(layer) + ".";
        auto g = graph("qsa.prepare", layer);
        auto [q, k, v, scores, top] = sparse_prepare(g, layer, hidden);
        const int visible = position + 1;
        if (s.device_keys) return finish_device_attention(g, layer, q, k, v, scores, top, capture);
        g.run();
        auto blocks = top ? g.get<int32_t>(top) : std::vector<int32_t>{};
        ProfileScope expand(&profiler, "cpu", "expand_blocks", "qsa.attention", position, layer, "CPU");
        auto selected = expand_blocks(blocks, visible, c.block_size);
        expand.finish();
        auto queries = g.get<float>(q), keys = g.get<float>(k), values = g.get<float>(v);
        auto start = Clock::now();
        ProfileScope append(&profiler, "cpu", "kv_append_bf16", "qsa.attention", position, layer, "CPU");
        append.event.bytes = (keys.size() + values.size()) * sizeof(ggml_bf16_t);
        s.attention->append(keys, values);
        append.finish();
        ProfileScope attention_scope(&profiler, "cpu", "sparse_attention", "qsa.attention", position, layer, "CPU");
        auto output = s.attention->attend(queries, selected, &profiler, position, layer);
        attention_scope.finish();
        stats.attention_ms += elapsed(start);
        ++stats.sparse_attention_calls;

        auto post = graph("qsa.finish", layer);
        auto * attention = ggml_mul(post.c(), post.floats(output), ggml_sigmoid(post.c(), s.gate));
        auto * h = combine(post, hidden, mm(post, p + "attn.out", attention), s.inject);
        post.add(ggml_cpy(post.c(), ffn(post, h, p), hidden));
        post.run();
        return {layer, std::move(selected)};
    }
    Prepared full_prepare(Graph & g, int layer, ggml_tensor * hidden) {
        auto & s = states[layer];
        const std::string p = "blk." + std::to_string(layer) + ".";
        auto * x = norm(g, hidden, p + "attn_norm");
        auto * qg = mm(g, p + "attn.qg", x);
        auto * q = ggml_cont(g.c(), ggml_view_2d(g.c(), qg, c.head_dim, c.q_heads,
                                               size_t(2*c.head_dim)*sizeof(float), 0));
        auto * gate = ggml_cont(g.c(), ggml_view_2d(g.c(), qg, c.head_dim, c.q_heads,
            size_t(2*c.head_dim)*sizeof(float), size_t(c.head_dim)*sizeof(float)));
        q = rope(g, norm(g, q, p + "attn.q_norm"), c.head_dim, c.q_heads, position);
        auto * k = ggml_reshape_2d(g.c(), mm(g, p + "attn.k", x), c.head_dim, c.kv_heads);
        k = rope(g, norm(g, k, p + "attn.k_norm"), c.head_dim, c.kv_heads, position);
        auto * v = mm(g, p + "attn.v", x);
        g.add(q); g.add(k); g.add(v); g.add(ggml_cpy(g.c(), gate, s.gate));
        return {q, k, v, nullptr, nullptr};
    }
    Selection full_layer(int layer, bool capture = true) {
        ProfileScope scope(&profiler, "layer", "full_attention", "full", position, layer, ggml_backend_name(backend.get()));
        auto & s = states[layer];
        const auto p = "blk." + std::to_string(layer) + ".";
        auto g = graph("full.prepare", layer);
        auto [q, k, v, scores, top] = full_prepare(g, layer, hidden);
        if (s.device_keys) return finish_device_attention(g, layer, q, k, v, nullptr, nullptr, capture);
        g.run();
        auto queries = g.get<float>(q), keys = g.get<float>(k), values = g.get<float>(v);
        std::vector<int32_t> visible(position + 1);
        std::iota(visible.begin(), visible.end(), 0);
        auto start = Clock::now();
        ProfileScope append(&profiler, "cpu", "kv_append_bf16", "full.attention", position, layer, "CPU");
        append.event.bytes = (keys.size() + values.size()) * sizeof(ggml_bf16_t);
        s.attention->append(keys, values);
        append.finish();
        ProfileScope attention_scope(&profiler, "cpu", "full_attention", "full.attention", position, layer, "CPU");
        auto output = s.attention->attend(queries, visible, &profiler, position, layer, "full.attention");
        attention_scope.finish();
        stats.attention_ms += elapsed(start);
        ++stats.full_attention_calls;
        auto post = graph("full.finish", layer);
        auto * attended = ggml_mul(post.c(), post.floats(output), ggml_sigmoid(post.c(), s.gate));
        auto * h = ggml_add(post.c(), hidden, mm(post, p + "attn.out", attended));
        post.add(ggml_cpy(post.c(), ffn(post, h, p), hidden));
        post.run();
        return {layer, std::move(visible)};
    }
    Mixed batch_mix(Graph & g, ggml_tensor * h, const std::string & p, bool inject = true) {
        const int64_t count = h->ne[2];
        const auto scaled = hc_norm_scaled.find(p + ".norm");
        const bool folded = scaled != hc_norm_scaled.end();
        ggml_tensor * x;
        if (folded) {
            auto * rms = ggml_rms_norm(g.c(), h, c.eps);
            ggml_set_name(rms, (p + ".norm.rms").c_str());
            x = ggml_mul(g.c(), rms, scaled->second);
            ggml_set_name(x, (p + ".norm").c_str());
        } else {
            x = norm(g, h, p + ".norm");
        }
        auto * flat = ggml_reshape_2d(g.c(), x, c.hidden * c.branches, count);
        auto * down = mm(g, p + ".down", flat);
        auto * low = ggml_silu(g.c(), folded ? down : ggml_scale(g.c(), down, 1.0f / c.branches));
        auto * gates = ggml_sigmoid(g.c(), mm(g, p + ".up", low));
        auto * gated = ggml_mul(g.c(), flat, gates);
        auto * result = ggml_view_2d(g.c(), gated, c.hidden, count, gated->nb[1], 0);
        for (int branch = 1; branch < c.branches; ++branch)
            result = ggml_add(g.c(), result, ggml_view_2d(g.c(), gated, c.hidden, count,
                                                       gated->nb[1], size_t(branch) * c.hidden * sizeof(float)));
        if (!folded) result = ggml_scale(g.c(), result, 1.0f / c.branches);
        ggml_tensor * injection = nullptr;
        if (inject) {
            auto * logits = mm(g, p + ".inject", flat);
            injection = ggml_scale(g.c(), ggml_sigmoid(g.c(), folded ? logits : ggml_scale(g.c(), logits, 1.0f / c.branches)), 2.0f);
        }
        return {result, injection};
    }
    ggml_tensor * batch_combine(Graph & g, ggml_tensor * h, ggml_tensor * out, ggml_tensor * injection) {
        const int64_t count = h->ne[2];
        auto * value = ggml_repeat(g.c(), ggml_reshape_3d(g.c(), out, c.hidden, 1, count), h);
        return ggml_add(g.c(), h, ggml_mul(g.c(), value, ggml_reshape_3d(g.c(), injection, 1, c.branches, count)));
    }
    ggml_tensor * token_range(ggml_context * ctx, ggml_tensor * h, int first, int count) {
        return ggml_view_3d(ctx, h, h->ne[0], h->ne[1], count, h->nb[1], h->nb[2], size_t(first)*h->nb[2]);
    }
    template<class F>
    void chunks(const std::string & phase, int layer, int count, uint64_t bytes_per_token,
                int requested, F execute, std::function<void(int, int)> after = {}, bool attention = false, int token_offset = 0) {
        int width = prefill_memory->initial_chunk(count, bytes_per_token, requested);
        if (attention && !requested) width = std::min(width, 4096);
        visit_prefill_chunks(count, width, requested == 0, [&](int first, int n) {
            ProfileScope range(&profiler, "prefill", "chunk", phase, position+token_offset+first, layer, ggml_backend_name(prefill_backend.get()));
            range.event.shape = {n};
            try {
                // execute may only throw PrefillAllocationError before changing
                // model state. Later phases run outside this retry boundary.
                execute(first, n);
            } catch (const PrefillAllocationError & error) {
                range.event.name = "chunk_failed";
                throw PrefillAllocationError(phase + " at token " + std::to_string(position+token_offset+first) +
                    " cannot allocate " + std::to_string(n) + " token(s)" +
                    (requested ? " (explicit size; use auto to reduce it): " : n == 1 ? " (minimum size): " : ": ") + error.what());
            }
        }, [&](int first, int n) {
            ++stats.prefill_chunks;
            auto & minimum = attention ? stats.prefill_attention_min_tile : stats.prefill_chunk_min_tokens;
            auto & maximum = attention ? stats.prefill_attention_max_tile : stats.prefill_chunk_max_tokens;
            minimum = minimum ? std::min<uint64_t>(minimum, n) : n;
            maximum = std::max<uint64_t>(maximum, n);
            if (after) after(first, n);
        }, [&](int first, int n, int smaller) {
            ++stats.prefill_chunk_retries;
            ProfileScope retry(&profiler, "memory", "chunk_reduce", phase, position+token_offset+first, layer, "CPU");
            retry.event.shape = {n, smaller};
        });
    }
    ggml_tensor * batch_moe(Graph & g, ggml_tensor * x, const std::string & p) {
        const int64_t count = x->ne[1];
        auto * probabilities = ggml_soft_max(g.c(), mm(g, p + "router", x));
        auto * probs_reshaped = ggml_reshape_3d(g.c(), probabilities, 1, c.experts, count);
        auto * ids = ggml_argsort_top_k(g.c(), probabilities, c.experts_used);
        ggml_set_name(ids, (p + "expert_ids").c_str());
        auto * selected = ggml_get_rows(g.c(), probs_reshaped, ids);
        if (c.norm_topk) {
            selected = ggml_reshape_2d(g.c(), selected, c.experts_used, count);
            auto * sum = ggml_clamp(g.c(), ggml_sum_rows(g.c(), selected), 1e-20f, INFINITY);
            selected = ggml_div(g.c(), selected, sum);
            selected = ggml_reshape_3d(g.c(), selected, 1, c.experts_used, count);
        }
        ggml_build_forward_expand(g.graph, selected);
        auto expert_mm = [&](const char * name, ggml_tensor * input) {
            auto * out = ggml_mul_mat_id(g.c(), weight(p + name), input, ids);
            ggml_set_name(out, (p + name).c_str()); return out;
        };
        auto * input = ggml_reshape_3d(g.c(), x, c.hidden, 1, count);
        auto * active = ggml_swiglu_split(g.c(), expert_mm("gate_exps", input), expert_mm("up_exps", input));
        ggml_build_forward_expand(g.graph, active);
        ggml_tensor * shared_active = nullptr;
        if (c.shared_ffn) {
            shared_active = ggml_swiglu_split(g.c(), mm(g, p + "shared.gate", x), mm(g, p + "shared.up", x));
            ggml_build_forward_expand(g.graph, shared_active);
        }
        auto * outputs = expert_mm("down_exps", active);
        auto * weighted = ggml_mul(g.c(), outputs, selected);
        auto * result = ggml_view_2d(g.c(), weighted, c.hidden, count, weighted->nb[2], 0);
        for (int i = 1; i < c.experts_used; ++i)
            result = ggml_add(g.c(), result, ggml_view_2d(g.c(), weighted, c.hidden, count,
                                                       weighted->nb[2], size_t(i) * weighted->nb[1]));
        if (shared_active) {
            auto * shared = mm(g, p + "shared.down", shared_active);
            auto * gate = ggml_sigmoid(g.c(), mm(g, p + "shared_gate", x));
            result = ggml_add(g.c(), result, ggml_mul(g.c(), shared, gate));
        }
        return result;
    }
    // Batched sublayer builders: h is [hidden, branches, count]; the result has
    // the same element count. Shared by layer-major prefill and hybrid batches.
    ggml_tensor * build_batch_ffn(Graph & g, int layer, ggml_tensor * h) {
        const int count = int(h->ne[2]);
        const auto p = "blk." + std::to_string(layer) + ".";
        if (c.architecture == Architecture::Qwen35) {
            auto * flat = ggml_reshape_2d(g.c(), h, c.hidden, count);
            auto * x = norm(g, flat, p + "ffn_norm");
            auto * active = ggml_swiglu_split(g.c(), mm(g, p + "ffn.gate", x), mm(g, p + "ffn.up", x));
            return ggml_add(g.c(), flat, mm(g, p + "ffn.down", active));
        }
        auto mixed = batch_mix(g, h, p + "hc_ffn");
        auto * output = c.experts ? batch_moe(g, mixed.value, p + "ffn.") :
            mm(g, p + "ffn.down", ggml_swiglu_split(g.c(), mm(g, p + "ffn.gate", mixed.value),
                                                    mm(g, p + "ffn.up", mixed.value)));
        return batch_combine(g, h, output, mixed.inject);
    }
    // Collapses residual branches [hidden, branches, count] to [hidden, count]
    // (identity for Qwen35; uniform branch mean for Qwen4Exp hyper-connections).
    ggml_tensor * collapse_branches(Graph & g, ggml_tensor * h, int count) {
        if (c.branches == 1) return ggml_reshape_2d(g.c(), h, c.hidden, count);
        auto * shaped = ggml_reshape_3d(g.c(), h, c.hidden, c.branches, count);
        auto * acc = ggml_view_2d(g.c(), shaped, c.hidden, count, shaped->nb[2], 0);
        for (int b = 1; b < c.branches; ++b)
            acc = ggml_add(g.c(), acc, ggml_view_2d(g.c(), shaped, c.hidden, count,
                                                    shaped->nb[2], size_t(b) * shaped->nb[1]));
        return ggml_scale(g.c(), acc, 1.0f / float(c.branches));
    }
    void capture_draft_layer(Graph & g, int layer, ggml_tensor * h, int count, ggml_tensor * dst_buf, int first = 0) {
        if (!drafter || !dst_buf) return;
        const int slot = drafter->target_slot(layer);
        if (slot < 0) return;
        auto * feat = collapse_branches(g, h, count);
        auto * dst = ggml_view_2d(g.c(), dst_buf, c.hidden, count, dst_buf->nb[2],
            size_t(first) * dst_buf->nb[2] + size_t(slot) * dst_buf->nb[1]);
        g.add(ggml_cpy(g.c(), feat, dst));
    }
    void batch_ffn(ggml_tensor * batch, int layer, ggml_tensor * draft_feats = nullptr) {
        prefill_memory->protect(layer, {model.group(layer, WeightPart::FeedForward)});
        const uint64_t expanded = c.experts ? uint64_t(c.expert_ffn)*c.experts_used+c.shared_ffn : c.ffn;
        chunks("prefill.ffn", layer, int(batch->ne[2]), sizeof(float)*(6*uint64_t(c.hidden)*c.branches+6*expanded),
               options.prefill_chunk_tokens, [&](int first, int count) {
            auto g = graph("prefill.ffn", layer, first);
            auto * h = token_range(g.c(), batch, first, count);
            auto * out = build_batch_ffn(g, layer, h);
            g.add(ggml_cpy(g.c(), out, h));
            if (draft_feats) capture_draft_layer(g, layer, out, count, draft_feats, first);
            if (layer + 1 < c.layers && first+count == batch->ne[2]) g.before_compute = [this, layer] {
                prefill_memory->prefetch({model.group(layer + 1, WeightPart::PLE), model.group(layer + 1, WeightPart::Attention)});
            };
            g.run();
        });
    }
    // Token embeddings [hidden, n] of batch tokens [first, first + n), with the
    // vision tower's rows at image positions.
    ggml_tensor * embed(Graph & g, const std::vector<int32_t> & tokens, int first, int n) {
        auto * rows = ggml_get_rows(g.c(), weight("token_embd.weight"),
                                    g.integers({tokens.begin() + first, tokens.begin() + first + n}));
        if (injected.empty()) return rows;
        std::vector<int32_t> ids;
        std::vector<float> values;
        for (int i = 0; i < n; ++i) {
            const float * row = injected[size_t(first + i)];
            if (!row) continue;
            ids.push_back(i);
            values.insert(values.end(), row, row + c.hidden);
        }
        if (ids.empty()) return rows;
        auto * images = ggml_reshape_2d(g.c(), g.floats(values), c.hidden, int64_t(ids.size()));
        return ggml_set_rows(g.c(), ggml_reshape_2d(g.c(), rows, c.hidden, n), images, g.integers(ids));
    }
    ggml_tensor * batch_rope(Graph & g, ggml_tensor * x, int dim, int heads, int count, int first) {
        std::vector<int> indices(count); std::iota(indices.begin(), indices.end(), first);
        x = ggml_reshape_3d(g.c(), ggml_cont(g.c(), x), dim, heads, count);
        return rope_indices(g, x, indices);
    }
    ggml_tensor * batch_gdn_heads(Graph & g, ggml_tensor * x, int count) {
        if (c.architecture == Architecture::Qwen35)
            return ggml_repeat_4d(g.c(), x, c.gdn_dim, c.gdn_value_heads, count, 1);
        const int repeat = c.gdn_value_heads / c.gdn_key_heads;
        auto * unit = ggml_reshape_4d(g.c(), ggml_is_contiguous(x) ? x : ggml_cont(g.c(), x), c.gdn_dim, 1, c.gdn_key_heads, count);
        return ggml_reshape_3d(g.c(), ggml_repeat_4d(g.c(), unit, c.gdn_dim, repeat, c.gdn_key_heads, count),
                               c.gdn_dim, c.gdn_value_heads, count);
    }
    // Updates the convolution and recurrent state after the result is expanded.
    // Speculative batches also keep the state after every position and the
    // convolution history, for rollback to any accepted length.
    ggml_tensor * build_batch_gdn(Graph & g, int layer, ggml_tensor * h, bool speculative = false) {
        const int count = int(h->ne[2]);
        auto & state = states[layer];
        const auto p = "blk." + std::to_string(layer) + ".";
        auto mixed = c.architecture == Architecture::Qwen35
            ? Mixed{norm(g, ggml_reshape_2d(g.c(), h, c.hidden, count), p + "attn_norm"), nullptr}
            : batch_mix(g, h, p + "hc_attn");
        auto * qkv = mm(g, p + "gdn.qkv", mixed.value);
        const int kd = c.gdn_key_heads * c.gdn_dim, vd = c.gdn_value_heads * c.gdn_dim;
        const int channels = 2 * kd + vd;
        auto * history = ggml_concat(g.c(), state.conv, ggml_cont(g.c(), ggml_transpose(g.c(), qkv)), 0);
        auto * convolved = ggml_silu(g.c(), ggml_ssm_conv(g.c(), history, weight(p + "gdn.conv")));
        auto slice = [&](int heads, int offset) {
            return ggml_cont(g.c(), ggml_view_3d(g.c(), convolved, c.gdn_dim, heads, count,
                size_t(c.gdn_dim) * sizeof(float), size_t(channels) * sizeof(float), size_t(offset) * sizeof(float)));
        };
        auto * q = slice(c.gdn_key_heads, 0), * k = slice(c.gdn_key_heads, kd);
        auto * v = slice(c.gdn_value_heads, 2 * kd);
        const float scale = 1.0f / std::sqrt(float(c.gdn_dim));
        const float eps = c.architecture == Architecture::Qwen35 ? 1e-6f : c.eps;
        q = batch_gdn_heads(g, ggml_scale(g.c(), ggml_rms_norm(g.c(), q, eps / c.gdn_dim), scale), count);
        k = batch_gdn_heads(g, ggml_scale(g.c(), ggml_rms_norm(g.c(), k, eps / c.gdn_dim), scale), count);
        auto * a = ggml_softplus(g.c(), ggml_add(g.c(), mm(g, p + "gdn.a", mixed.value), weight(p + "gdn.dt_bias")));
        auto * decay = c.architecture == Architecture::Qwen35 ? ggml_mul(g.c(), a, weight(p + "gdn.a_log"))
            : ggml_neg(g.c(), ggml_mul(g.c(), a, ggml_exp(g.c(), weight(p + "gdn.a_log"))));
        auto * beta = ggml_sigmoid(g.c(), mm(g, p + "gdn.b", mixed.value));
        decay = ggml_reshape_4d(g.c(), decay, 1, c.gdn_value_heads, count, 1);
        beta = ggml_reshape_4d(g.c(), beta, 1, c.gdn_value_heads, count, 1);
        // K = count snapshots (slot s: the state s tokens before the last).
        auto * packed = ggml_gated_delta_net(g.c(), q, k, v, decay, beta, state.recurrent, speculative ? count : 1);
        ggml_set_name(packed, (p + "gdn.batch_recurrence").c_str());
        auto * output = ggml_reshape_3d(g.c(), ggml_view_2d(g.c(), packed, vd, count, size_t(vd) * sizeof(float), 0),
                                       c.gdn_dim, c.gdn_value_heads, count);
        auto * z = ggml_reshape_3d(g.c(), mm(g, p + "gdn.z", mixed.value), c.gdn_dim, c.gdn_value_heads, count);
        output = ggml_mul(g.c(), norm(g, output, p + "gdn.norm"), ggml_silu(g.c(), z));
        output = mm(g, p + "gdn.out", ggml_reshape_2d(g.c(), output, vd, count));
        auto * result = c.architecture == Architecture::Qwen35
            ? ggml_add(g.c(), ggml_reshape_2d(g.c(), h, c.hidden, count), output)
            : batch_combine(g, h, output, mixed.inject);
        ggml_build_forward_expand(g.graph, result);
        auto * tail = ggml_view_2d(g.c(), history, c.conv_kernel - 1, channels, history->nb[1], size_t(count) * sizeof(float));
        g.add(ggml_cpy(g.c(), tail, state.conv));
        auto * final_state = ggml_view_1d(g.c(), packed, int64_t(c.gdn_dim) * vd, size_t(vd) * count * sizeof(float));
        g.add(ggml_cpy(g.c(), final_state, state.recurrent));
        if (speculative) {
            const int64_t slot = int64_t(c.gdn_dim) * vd;
            if (count > 1) {
                auto * older = ggml_view_2d(g.c(), packed, slot, count - 1, size_t(slot) * sizeof(float),
                                            (size_t(vd) * count + size_t(slot)) * sizeof(float));
                g.add(ggml_cpy(g.c(), older, ggml_view_2d(g.c(), spec_states.at(layer), slot, count - 1, spec_states.at(layer)->nb[1], 0)));
            }
            auto * conv = spec_conv.at(layer);
            g.add(ggml_cpy(g.c(), history, ggml_view_2d(g.c(), conv, history->ne[0], channels, conv->nb[1], 0)));
        }
        return result;
    }
    void batch_gdn(ggml_tensor * batch, int layer) {
        prefill_memory->protect(layer, {model.group(layer, WeightPart::Attention)});
        const uint64_t channels = uint64_t(2*c.gdn_key_heads+c.gdn_value_heads)*c.gdn_dim;
        chunks("prefill.gdn", layer, int(batch->ne[2]), sizeof(float)*(6*uint64_t(c.hidden)*c.branches+8*channels),
               options.prefill_chunk_tokens, [&](int first, int count) {
            auto g = graph("prefill.gdn", layer, first);
            auto * h = token_range(g.c(), batch, first, count);
            g.add(ggml_cpy(g.c(), build_batch_gdn(g, layer, h), h));
            g.run();
        });
    }
    // Tokens [first, first + count) of `tokens`, which follow previous_tokens.
    ggml_tensor * build_batch_ple(Graph & g, int layer, ggml_tensor * h, const std::vector<int32_t> & tokens, int first) {
        const int count = int(h->ne[2]);
        auto & state = states[layer];
        const auto p = "blk." + std::to_string(layer) + ".ple.";
        ProfileScope hash(&profiler, "host", "ngram_hash", "prefill.ple", position+first, layer, "CPU");
        std::vector<int32_t> history_tokens = previous_tokens, rows;
        for (int i = std::max(0, first-c.ple.ngram_size+1); i < first; ++i) {
            history_tokens.push_back(tokens[i]);
            if (history_tokens.size() >= size_t(c.ple.ngram_size)) history_tokens.erase(history_tokens.begin());
        }
        for (int i = first; i < first+count; ++i) {
            const int32_t token = tokens[i];
            auto current = ple_rows(c.ple, *state.ple, token, history_tokens);
            rows.insert(rows.end(), current.begin(), current.end());
            history_tokens.push_back(token);
            if (history_tokens.size() >= size_t(c.ple.ngram_size)) history_tokens.erase(history_tokens.begin());
        }
        hash.finish();
        auto * emb = ggml_reshape_2d(g.c(), ggml_get_rows(g.c(), weight(p + "embedding"), g.integers(rows)), c.ple.embedding_dim, count);
        auto * key = norm(g, ggml_reshape_3d(g.c(), mm(g, p + "key", emb), c.hidden, c.branches, count), p + "norm_key");
        auto * query = norm(g, h, p + "norm_query");
        auto * score = ggml_scale(g.c(), ggml_sum_rows(g.c(), ggml_mul(g.c(), key, query)), 1.0f / std::sqrt(float(c.hidden)));
        auto * magnitude = ggml_sqrt(g.c(), ggml_clamp(g.c(), ggml_abs(g.c(), score), 1e-6f, INFINITY));
        auto * gate = ggml_sigmoid(g.c(), ggml_mul(g.c(), ggml_sgn(g.c(), score), magnitude));
        auto * value = ggml_repeat(g.c(), ggml_reshape_3d(g.c(), mm(g, p + "value", emb), c.hidden, 1, count), h);
        auto * gated = ggml_mul(g.c(), value, gate);
        const int channels = c.hidden * c.branches;
        auto * normalized = ggml_reshape_2d(g.c(), norm(g, gated, p + "norm_conv"), channels, count);
        auto * history = state.ple_conv ? ggml_concat(g.c(), state.ple_conv, normalized, 1) : normalized;
        auto * kernel = weight(p + "conv");
        ggml_tensor * convolved = nullptr;
        for (int k = 0; k < c.ple.conv_kernel; ++k) {
            auto * input = ggml_view_2d(g.c(), history, channels, count, history->nb[1], size_t(k * c.ple.ngram_size) * history->nb[1]);
            auto * tap = ggml_cont(g.c(), ggml_view_2d(g.c(), kernel, 1, channels, kernel->nb[1], k * kernel->nb[0]));
            auto * term = ggml_mul(g.c(), input, ggml_reshape_1d(g.c(), tap, channels));
            convolved = convolved ? ggml_add(g.c(), convolved, term) : term;
        }
        convolved = ggml_reshape_3d(g.c(), ggml_silu(g.c(), convolved), c.hidden, c.branches, count);
        auto * result = ggml_add(g.c(), h, ggml_add(g.c(), gated, convolved));
        if (state.ple_conv) {
            // Expand the result first: the history tail overwrites the state it reads.
            ggml_build_forward_expand(g.graph, result);
            auto * tail = ggml_view_2d(g.c(), history, channels, state.ple_conv->ne[1], history->nb[1], size_t(count) * history->nb[1]);
            g.add(ggml_cpy(g.c(), tail, state.ple_conv));
        }
        return result;
    }
    void batch_ple(ggml_tensor * batch, int layer, const std::vector<int32_t> & tokens) {
        prefill_memory->protect(layer, {model.group(layer, WeightPart::PLE)});
        chunks("prefill.ple", layer, int(tokens.size()), sizeof(float)*(16*uint64_t(c.hidden)*c.branches+4*uint64_t(c.ple.embedding_dim)),
               options.prefill_chunk_tokens, [&](int first, int count) {
            auto g = graph("prefill.ple", layer, first);
            auto * h = token_range(g.c(), batch, first, count);
            g.add(ggml_cpy(g.c(), build_batch_ple(g, layer, h, tokens, first), h));
            g.run();
        });
    }
    void batch_attention(ggml_tensor * batch, int layer, KVExporter * exporter,
                         std::vector<Step> & steps, bool capture) {
        prefill_memory->protect(layer, {model.group(layer, WeightPart::Attention)});
        auto & state = states[layer];
        const int count = int(batch->ne[2]), total = position + count;
        const int dim = attention_dim();
        const int padded = (total + 255) / 256 * 256;
        const int qwidth = c.head_dim * c.q_heads, kvwidth = c.head_dim * c.kv_heads;
        const bool sparse = c.architecture == Architecture::Qwen4Exp;
        const std::string p = "blk." + std::to_string(layer) + ".";
        const bool device_kv = state.device_keys != nullptr;
        std::shared_ptr<PrefillTensorStorage> cache;
        ggml_tensor * keys = nullptr, * values = nullptr;
        PrefillTensorStorage layout(*prefill_memory, prefill_backend.get());
        const auto compute_type = options.prefill_precision == PrefillPrecision::FP16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
        auto * compute_keys = state.device_keys, * compute_values = state.device_values;
        if (device_kv) {
            if (state.device_kv_size != position) throw std::logic_error("GPU KV prefix is inconsistent");
        } else {
            cache = std::make_shared<PrefillTensorStorage>(*prefill_memory, prefill_backend.get());
            keys = cache->tensor(cpu_kv_type(), kvwidth, total);
            values = cache->tensor(cpu_kv_type(), kvwidth, total);
            cache->allocate();
            compute_keys = layout.tensor(compute_type, dim, padded, c.kv_heads);
            compute_values = layout.tensor(compute_type, dim, padded, c.kv_heads);
            layout.allocate();
        }
        // Only the active layer's KV spans the full context. Projection,
        // permutation and output intermediates are bounded token ranges.
        auto convert = [&](int start, int length) {
            chunks("prefill.attention.layout", layer, length, sizeof(float)*uint64_t(kvwidth)*8,
                   options.prefill_chunk_tokens, [&](int offset, int n) {
                auto g = graph("prefill.attention.layout", layer, start-position+offset);
                auto copy = [&](ggml_tensor * source, ggml_tensor * destination) {
                    auto * range = ggml_view_2d(g.c(), source, kvwidth, n, source->nb[1], size_t(start+offset)*source->nb[1]);
                    auto * shaped = ggml_reshape_3d(g.c(), range, c.head_dim, c.kv_heads, n);
                    auto * wide = ggml_cast(g.c(), shaped, GGML_TYPE_F32);
                    auto * permuted = ggml_cont(g.c(), ggml_permute(g.c(), wide, 0, 2, 1, 3));
                    auto * padded_kv = ggml_pad(g.c(), permuted, dim-c.head_dim, 0, 0, 0);
                    auto * target = ggml_view_3d(g.c(), destination, dim, n, c.kv_heads,
                        destination->nb[1], destination->nb[2], size_t(start+offset)*destination->nb[1]);
                    g.add(ggml_cpy(g.c(), padded_kv, target));
                };
                copy(keys, compute_keys); copy(values, compute_values);
                g.run();
            }, {}, false, start-position);
        };
        if (position && !device_kv) {
            if (state.attention->size() != position) throw std::logic_error("Prefill KV prefix is inconsistent");
            auto g = graph("prefill.attention.prefix", layer);
            const size_t bytes = size_t(position)*kvwidth*sizeof(uint16_t);
            std::vector<uint16_t> prefix_keys(size_t(position)*kvwidth), prefix_values(prefix_keys.size());
            state.attention->copy_rows(0, position, prefix_keys.data(), prefix_values.data());
            g.put(keys, prefix_keys.data(), bytes);
            g.put(values, prefix_values.data(), bytes);
            convert(0, position);
        }
        std::unique_ptr<PrefillTensorStorage> part;
        ggml_tensor * queries = nullptr, * gates = nullptr, * injection = nullptr;
        ggml_tensor * index_queries = nullptr, * output = nullptr;
        chunks("prefill.attention.prepare", layer, count,
               sizeof(float)*(8*uint64_t(c.hidden)*c.branches+12*uint64_t(qwidth)+8*uint64_t(kvwidth)),
               options.prefill_chunk_tokens, [&](int first, int n) {
            // Allocation and this producer graph are one retry boundary. No
            // later attention/layout failure can replay its QSA state updates.
            part.reset();
            part = std::make_unique<PrefillTensorStorage>(*prefill_memory, prefill_backend.get());
            queries = part->tensor(GGML_TYPE_F32, c.head_dim, c.q_heads, n);
            gates = part->tensor(GGML_TYPE_F32, qwidth, n);
            injection = sparse ? part->tensor(GGML_TYPE_F32, c.branches, n) : nullptr;
            index_queries = sparse ? part->tensor(GGML_TYPE_F32, c.index_dim, c.index_heads, n) : nullptr;
            output = part->tensor(GGML_TYPE_F32, qwidth, n);
            part->allocate();
            auto g = graph("prefill.attention.prepare", layer, first);
            auto * h = token_range(g.c(), batch, first, n);
            const int start = position+first;
            auto mixed = sparse ? batch_mix(g, h, p+"hc_attn")
                : Mixed{norm(g, ggml_reshape_2d(g.c(), h, c.hidden, n), p+"attn_norm"), nullptr};
            auto * qg = mm(g, p+"attn.qg", mixed.value);
            auto * q = ggml_cont(g.c(), ggml_view_3d(g.c(), qg, c.head_dim, c.q_heads, n,
                size_t(2*c.head_dim)*sizeof(float), qg->nb[1], 0));
            auto * gate = ggml_cont(g.c(), ggml_view_3d(g.c(), qg, c.head_dim, c.q_heads, n,
                size_t(2*c.head_dim)*sizeof(float), qg->nb[1], size_t(c.head_dim)*sizeof(float)));
            q = batch_rope(g, norm(g, q, p+"attn.q_norm"), c.head_dim, c.q_heads, n, start);
            auto * k = ggml_reshape_3d(g.c(), mm(g, p+"attn.k", mixed.value), c.head_dim, c.kv_heads, n);
            k = batch_rope(g, norm(g, k, p+"attn.k_norm"), c.head_dim, c.kv_heads, n, start);
            auto * v = mm(g, p+"attn.v", mixed.value);
            g.add(ggml_cpy(g.c(), q, queries));
            g.add(ggml_cpy(g.c(), gate, gates));
            auto suffix = [&](ggml_tensor * t) {
                return ggml_view_2d(g.c(), t, kvwidth, n, t->nb[1], size_t(start)*t->nb[1]);
            };
            if (device_kv) append_device_kv(g, state, k, v, start, n);
            else {
                g.add(ggml_cpy(g.c(), k, suffix(keys)));
                g.add(ggml_cpy(g.c(), v, suffix(values)));
            }
            if (sparse) {
                g.add(ggml_cpy(g.c(), mixed.inject, injection));
                auto * iq = ggml_reshape_3d(g.c(), mm(g, p+"index.q", mixed.value), c.index_dim, c.index_heads, n);
                iq = batch_rope(g, norm(g, iq, p+"index.q_norm"), c.index_dim, c.index_heads, n, start);
                g.add(ggml_cpy(g.c(), iq, index_queries));
                auto * raw = mm(g, p+"index.k", mixed.value);
                const int old_tail = start%c.block_size;
                if (old_tail) raw = ggml_concat(g.c(), ggml_view_2d(g.c(), state.raw_index,
                    c.index_dim, old_tail, state.raw_index->nb[1], 0), raw, 1);
                const int new_blocks = (old_tail+n)/c.block_size;
                if (new_blocks) {
                    auto * complete = ggml_cont(g.c(), ggml_view_2d(g.c(), raw, c.index_dim,
                        new_blocks*c.block_size, raw->nb[1], 0));
                    complete = ggml_reshape_3d(g.c(), complete, c.index_dim, c.block_size, new_blocks);
                    auto * pooled = ggml_reshape_3d(g.c(), ggml_mean(g.c(), ggml_cont(g.c(),
                        ggml_permute(g.c(), complete, 1, 0, 2, 3))), c.index_dim, 1, new_blocks);
                    pooled = norm(g, pooled, p+"index.k_norm");
                    std::vector<int> starts(new_blocks);
                    for (int j=0; j<new_blocks; ++j) starts[j] = (start/c.block_size+j)*c.block_size;
                    pooled = rope_indices(g, pooled, starts);
                    auto * destination = ggml_view_2d(g.c(), state.index_cache, c.index_dim, new_blocks,
                        state.index_cache->nb[1], size_t(start/c.block_size)*state.index_cache->nb[1]);
                    g.add(ggml_cpy(g.c(), pooled, destination));
                }
                const int tail = (start+n)%c.block_size;
                if (tail) {
                    auto * source = ggml_view_2d(g.c(), raw, c.index_dim, tail, raw->nb[1], size_t(new_blocks*c.block_size)*raw->nb[1]);
                    auto * destination = ggml_view_2d(g.c(), state.raw_index, c.index_dim, tail, state.raw_index->nb[1], 0);
                    g.add(ggml_cpy(g.c(), source, destination));
                }
            }
            g.run();
            if (device_kv) state.device_kv_size = start+n;
        }, [&](int first, int n) {
            if (!device_kv) convert(position+first, n);
            const int visible_end = position+first+n;
            const int visible_padded = (visible_end+255)/256*256;
            const int blocks = visible_end/c.block_size;
            const uint64_t attention_bytes = sizeof(float)*(4*uint64_t(visible_padded)+
                (sparse ? 4*uint64_t(blocks)*c.index_heads : 0)+8*uint64_t(qwidth));
            chunks("prefill.attention", layer, n, attention_bytes, options.prefill_attention_tile,
                   [&](int offset, int queries_count) {
                auto g = graph("prefill.attention", layer, first+offset);
                auto * q = ggml_view_3d(g.c(), queries, c.head_dim, c.q_heads, queries_count,
                    queries->nb[1], queries->nb[2], size_t(offset)*queries->nb[2]);
                auto * mask = causal_mask(g, visible_padded, queries_count, position+first+offset);
                ggml_tensor * top = nullptr;
                if (sparse && blocks) {
                    auto * iq = ggml_cont(g.c(), ggml_view_3d(g.c(), index_queries, c.index_dim, c.index_heads, queries_count,
                        index_queries->nb[1], index_queries->nb[2], size_t(offset)*index_queries->nb[2]));
                    auto * compressed = ggml_view_2d(g.c(), state.index_cache, c.index_dim, blocks, state.index_cache->nb[1], 0);
                    std::vector<float> completed(queries_count);
                    for (int i=0; i<queries_count; ++i) completed[i] = float((position+first+offset+i+1)/c.block_size);
                    auto * eligible = ggml_sub(g.c(),
                        ggml_repeat_4d(g.c(), ggml_reshape_2d(g.c(), g.floats(completed), 1, queries_count), blocks, queries_count, 1, 1),
                        ggml_arange(g.c(), 0, float(blocks), 1));
                    auto * causal_blocks = ggml_log(g.c(), ggml_step(g.c(), eligible));
                    ggml_tensor * scores = nullptr;
                    if (native_lightning_indexer()) {
                        auto * w = queries_count == 1 ? index_weights : ggml_repeat_4d(g.c(), index_weights, c.index_heads, queries_count, 1, 1);
                        scores = ggml_reshape_2d(g.c(), ggml_lightning_indexer(g.c(), iq,
                            ggml_reshape_3d(g.c(), compressed, c.index_dim, 1, blocks), w,
                            ggml_cast(g.c(), causal_blocks, GGML_TYPE_F16)), blocks, queries_count);
                    } else {
                        scores = ggml_mul_mat(g.c(), ggml_cast(g.c(), compressed, GGML_TYPE_F32),
                            ggml_reshape_2d(g.c(), iq, c.index_dim, c.index_heads*queries_count));
                        ggml_prec_set_acc(scores, GGML_PREC_F32);
                        scores = ggml_reshape_3d(g.c(), ggml_relu(g.c(), scores), blocks, c.index_heads, queries_count);
                        scores = ggml_reshape_2d(g.c(), ggml_sum_rows(g.c(), ggml_cont(g.c(), ggml_permute(g.c(), scores, 1, 0, 2, 3))), blocks, queries_count);
                        scores = ggml_scale(g.c(), scores, 1.0f/std::sqrt(float(c.index_dim)));
                        scores = ggml_add(g.c(), scores, causal_blocks);
                    }
                    top = ggml_cont(g.c(), ggml_top_k(g.c(), scores, std::min(c.top_blocks, blocks)));
                    ggml_set_name(top, (p+"index.batch_top_k").c_str());
                    if (native_top_k_mask()) {
                        std::vector<int32_t> extra(size_t(queries_count)*c.block_size, -1), mapping(size_t(blocks)*c.block_size);
                        std::iota(mapping.begin(), mapping.end(), 0);
                        for (int i=0; i<queries_count; ++i) {
                            const int visible = position+first+offset+i+1, full = visible/c.block_size;
                            for (int j=full*c.block_size; j<visible; ++j) extra[size_t(i)*c.block_size+j-full*c.block_size] = j;
                        }
                        mask = ggml_top_k_mask(g.c(), mask, top, scores,
                            ggml_reshape_2d(g.c(), g.integers(mapping), c.block_size, blocks),
                            ggml_reshape_2d(g.c(), g.integers(extra), c.block_size, queries_count));
                    } else {
                        // eligible is completed - block: 0.5 - eligible is positive
                        // exactly for the blocks a row cannot pick.
                        auto * open = ggml_log(g.c(), ggml_step(g.c(), ggml_scale_bias(g.c(), eligible, -1.0f, 0.5f)));
                        mask = composed_top_k_mask(g, mask, top, open, blocks);
                    }
                    if (capture) g.add(top);
                }
                auto * cropped = flash_attention(g, q, compute_keys, compute_values, mask, queries_count, visible_end);
                auto * target = ggml_view_2d(g.c(), output, qwidth, queries_count, output->nb[1], size_t(offset)*output->nb[1]);
                g.add(ggml_cpy(g.c(), cropped, target));
                g.run(); ++stats.prefill_gpu_attention_calls;
                if (capture) {
                    const auto ids = top ? g.get<int32_t>(top) : std::vector<int32_t>{};
                    for (int i=0; i<queries_count; ++i) {
                        const int visible = position+first+offset+i+1;
                        std::vector<int32_t> selected;
                        if (sparse) {
                            std::vector<int32_t> chosen;
                            if (top) for (int j=0; j<top->ne[0]; ++j) {
                                const int id = ids[size_t(i)*top->ne[0]+j];
                                if (id < visible/c.block_size) chosen.push_back(id);
                            }
                            selected = expand_blocks(chosen, visible, c.block_size);
                        } else { selected.resize(visible); std::iota(selected.begin(), selected.end(), 0); }
                        steps[first+offset+i].selections.push_back({layer, std::move(selected)});
                    }
                }
            }, {}, true, first);
            chunks("prefill.attention.finish", layer, n, sizeof(float)*(6*uint64_t(c.hidden)*c.branches+4*uint64_t(qwidth)),
                   options.prefill_chunk_tokens, [&](int offset, int size) {
                auto g = graph("prefill.attention.finish", layer, first+offset);
                auto * h = token_range(g.c(), batch, first+offset, size);
                auto range = [&](ggml_tensor * t) {
                    return ggml_view_2d(g.c(), t, t->ne[0], size, t->nb[1], size_t(offset)*t->nb[1]);
                };
                auto * attended = ggml_mul(g.c(), range(output), ggml_sigmoid(g.c(), range(gates)));
                auto * projected = mm(g, p+"attn.out", attended);
                auto * result = sparse ? batch_combine(g, h, projected, range(injection))
                    : ggml_add(g.c(), ggml_reshape_2d(g.c(), h, c.hidden, size), projected);
                g.add(ggml_cpy(g.c(), result, h));
                if (first+offset+size == count)
                    g.before_compute = [this, layer] { prefill_memory->prefetch({model.group(layer, WeightPart::FeedForward)}); };
                g.run();
            }, {}, false, first);
            part.reset();
        });
        // The complete layer is now immutable. Export once, retaining the source
        // until the separate stream finishes; the next layer still starts later.
        if (exporter) exporter->enqueue(cache, keys, values, *state.attention, position, count, layer);
    }

    // MTP block over m rows at positions first.. (Qwen3-Next/Qwen3.5 MTP): the
    // final-normed hidden state of position i and the embedding of token i+1
    // predict token i+2. Appends MTP KV rows [first, first + m) and returns the
    // block's normed output [hidden, m]; `rows` are main-model final hidden
    // states (normalized here) unless `normalized` (a previous MTP output).
    ggml_tensor * build_mtp(Graph & g, ggml_tensor * rows, ggml_tensor * next_emb, int first, bool normalized) {
        const int m = int(rows->ne[1]);
        const auto p = "blk." + std::to_string(c.layers) + ".";
        const int qwidth = c.q_heads * c.head_dim;
        auto * h = normalized ? rows : norm(g, rows, "output_norm.weight");
        auto * e = norm(g, ggml_reshape_2d(g.c(), next_emb, c.hidden, m), "mtp.enorm");
        auto * x = mm(g, "mtp.eh_proj", ggml_concat(g.c(), e, norm(g, h, "mtp.hnorm"), 0));
        auto * a = norm(g, x, p + "attn_norm");
        auto * qg = mm(g, p + "attn.qg", a);
        auto * q = ggml_cont(g.c(), ggml_view_3d(g.c(), qg, c.head_dim, c.q_heads, m, size_t(2*c.head_dim)*sizeof(float), qg->nb[1], 0));
        auto * gate = ggml_cont(g.c(), ggml_view_3d(g.c(), qg, c.head_dim, c.q_heads, m,
            size_t(2*c.head_dim)*sizeof(float), qg->nb[1], size_t(c.head_dim)*sizeof(float)));
        q = batch_rope(g, norm(g, q, p + "attn.q_norm"), c.head_dim, c.q_heads, m, first);
        auto * k = ggml_reshape_3d(g.c(), mm(g, p + "attn.k", a), c.head_dim, c.kv_heads, m);
        k = batch_rope(g, norm(g, k, p + "attn.k_norm"), c.head_dim, c.kv_heads, m, first);
        auto * v = mm(g, p + "attn.v", a);
        // Rows land at [first, first + m); callers commit mtp_state.device_kv_size
        // after the graph runs, so a rebuilt graph may append at first again.
        mtp_state.device_kv_size = first;
        append_device_kv(g, mtp_state, k, v, first, m);
        const int visible = first + m, padded = (visible + 255) / 256 * 256;
        auto * mask = causal_mask(g, padded, m, first);
        auto * attended = flash_attention(g, q, mtp_state.device_keys, mtp_state.device_values, mask, m, visible);
        attended = ggml_mul(g.c(), ggml_reshape_2d(g.c(), attended, qwidth, m), ggml_sigmoid(g.c(), ggml_reshape_2d(g.c(), gate, qwidth, m)));
        x = ggml_add(g.c(), x, mm(g, p + "attn.out", attended));
        x = build_batch_ffn(g, c.layers, ggml_reshape_3d(g.c(), x, c.hidden, 1, m));
        return norm(g, ggml_reshape_2d(g.c(), x, c.hidden, m), "mtp.head_norm");
    }
    // MTP rows for the positions of a batch [start, start + n) of `tokens` whose
    // next token is known inside it, preceded by the pending backlog position
    // (start - 1) when there is one. Rows are written from mtp_next; returns
    // the row count. `h` holds the batch's final hidden rows [hidden, n].
    int build_mtp_catch_up(Graph & g, ggml_tensor * h, const std::vector<int32_t> & tokens) {
        const int n = int(tokens.size()), start = position;
        const bool backlog = mtp_next == start - 1;
        if (!backlog && mtp_next != start) throw std::logic_error("MTP rows are inconsistent with the sequence");
        const int rows = int(backlog) + n - 1;
        if (rows <= 0) return 0;
        ggml_tensor * input = n > 1 ? ggml_view_2d(g.c(), h, c.hidden, n - 1, h->nb[1], 0) : nullptr;
        if (backlog) input = input ? ggml_concat(g.c(), ggml_reshape_2d(g.c(), mtp_backlog, c.hidden, 1), input, 1)
                                   : ggml_reshape_2d(g.c(), mtp_backlog, c.hidden, 1);
        g.add(build_mtp(g, input, embed(g, tokens, backlog ? 0 : 1, rows), mtp_next, false));
        return rows;
    }
    // An MTP row of position - 1 drafted with a different next token is redone.
    void mtp_sync(int32_t token) {
        if (!mtp_backlog || !position || mtp_next != position || token == mtp_drafted_for) return;
        mtp_next = position - 1;
        mtp_state.device_kv_size = mtp_next;
    }
    // After one decoded token (now position - 1): the previous position's MTP
    // row if still pending, then the new backlog row.
    void mtp_after_decode(int32_t token) {
        const int p = position - 1;
        Graph g(backend.get(), stats, true, profiler, "mtp.catch_up", p, c.layers, nullptr, decode_allocator_get(0), 4096);
        const bool row = mtp_next == p - 1;
        if (row) {
            auto * next_emb = injected_row ? g.floats({injected_row, injected_row + c.hidden})
                                           : ggml_get_rows(g.c(), weight("token_embd.weight"), g.integers({token}));
            g.add(build_mtp(g, ggml_reshape_2d(g.c(), mtp_backlog, c.hidden, 1), next_emb, p - 1, false));
        }
        g.add(ggml_cpy(g.c(), ggml_reshape_1d(g.c(), hidden, c.hidden), mtp_backlog));
        g.run();
        mtp_state.device_kv_size = p; mtp_next = p; mtp_drafted_for = -1;
    }
    std::vector<int32_t> draft(int32_t token, int count) {
        if (failed) throw std::runtime_error("Previous execution failed; call reset() before drafting");
        if (!mtp_backlog && !drafter) throw std::logic_error("Drafting requires Options::mtp or Options::draft_model");
        if (token < 0 || token >= c.vocab) throw std::out_of_range("Token ID outside vocabulary");
        if (count < 1 || count > options.max_draft_tokens) throw std::invalid_argument("Draft count must be within 1-max_draft_tokens");
        if (!position) throw std::logic_error("Consume at least one token before drafting");
        count = std::min(count, c.context - position - 1);
        if (count < 1) return {};
        if (drafter) {
            try {
                weight("token_embd.weight");
                weight("output.weight");
                auto drafts = drafter->draft(token, count, stats, profiler);
                ++stats.block_drafts;
                return drafts;
            } catch (...) { failed = true; throw; }
        }
        try {
            mtp_next = position - 1; mtp_state.device_kv_size = mtp_next; // Redraft from the backlog row.
            ProfileScope scope(&profiler, "token", "mtp_draft", "mtp", position, -1, "CPU");
            Graph g(backend.get(), stats, true, profiler, "mtp.draft", position, c.layers, nullptr, decode_allocator_get(0), 8192);
            ggml_tensor * rows = ggml_reshape_2d(g.c(), mtp_backlog, c.hidden, 1), * next = g.integers({token});
            ggml_tensor * ids = nullptr;
            for (int i = 0; i < count; ++i) {
                // Steps after the first feed the block its own output and greedy draft;
                // their KV rows (positions >= position) are speculative and dropped.
                auto * next_emb = ggml_get_rows(g.c(), weight("token_embd.weight"), next);
                rows = build_mtp(g, rows, next_emb, position - 1 + i, i > 0);
                next = ggml_argmax(g.c(), mm(g, "output.weight", rows));
                ids = ids ? ggml_concat(g.c(), ids, next, 0) : next;
            }
            g.output(ids);
            g.run();
            const auto drafts = g.get<int32_t>(ids);
            mtp_state.device_kv_size = position; mtp_next = position; mtp_drafted_for = token;
            ++stats.mtp_drafts;
            return drafts;
        } catch (...) { failed = true; throw; }
    }
    std::vector<int32_t> verify(int32_t token, const std::vector<int32_t> & drafts) {
        if (failed) throw std::runtime_error("Previous execution failed; call reset() before verifying");
        if (!spec_tokens) throw std::logic_error("Speculative decoding requires Options::max_draft_tokens > 0");
        if (int(drafts.size()) > options.max_draft_tokens) throw std::invalid_argument("Too many drafted tokens");
        std::vector<int32_t> tokens{token};
        tokens.insert(tokens.end(), drafts.begin(), drafts.end());
        for (auto t : tokens) if (t < 0 || t >= c.vocab) throw std::out_of_range("Token ID outside vocabulary");
        if (position + int(tokens.size()) > c.context) throw std::out_of_range("Context capacity exceeded; reset before decoding a new sequence");
        try {
            ProfileScope scope(&profiler, "token", "verify", "decode", position, -1, "CPU");
            mtp_sync(token);
            const int n = int(tokens.size()), start = position;
            if (int(rope_table.size()) == position) push_text_positions(n);
            std::vector<Step> steps(n);
            int which = 0;
            auto seg = build_batch_segment(-1, decode_allocator_get(which), tokens, false, true);
            seg.g->launch();
            for (;;) {
                BatchSegment next;
                if (seg.attention >= 0) {
                    next = build_batch_segment(seg.attention, decode_allocator_get(which ^ 1), tokens, false, true);
                    next.g->reserve();
                }
                seg.g->wait();
                if (seg.attention < 0) break;
                const auto output = batch_segment_attention(seg, n, steps, false);
                next.g->put(next.input, output.data(), output.size() * sizeof(float));
                next.g->launch();
                seg = std::move(next);
                which ^= 1;
            }
            if (!std::isfinite(seg.g->get<float>(seg.finite)[0])) throw std::runtime_error("Non-finite logits");
            const int mtp_rows = seg.mtp_rows;
            seg.g.reset();
            // Sample position by position as decode + sample would.
            std::vector<int32_t> emitted;
            sampler->accept(token);
            int consumed = 1;
            for (int i = 0; i < n; ++i) {
                const int32_t sample = sampler->sample(spec_logits[i], nullptr, start + i);
                emitted.push_back(sample);
                if (i + 1 < n && sample == tokens[i + 1]) { sampler->accept(sample); ++consumed; continue; }
                break;
            }
            // Install the state after `consumed` positions.
            for (auto & s : states) if (s.attention) s.attention->truncate(start + consumed);
            {
                Graph g(backend.get(), stats, true, profiler, "verify.rollback", start, -1, nullptr, decode_allocator_get(0), 4096);
                const int j = consumed;
                g.add(ggml_cpy(g.c(), spec_logits[j - 1], last_logits));
                g.add(ggml_cpy(g.c(), ggml_view_1d(g.c(), spec_hidden, spec_hidden->ne[0], size_t(j - 1) * spec_hidden->nb[1]),
                               ggml_reshape_1d(g.c(), hidden, ggml_nelements(hidden))));
                if (mtp_backlog) g.add(ggml_cpy(g.c(), ggml_view_1d(g.c(), spec_hidden, c.hidden, size_t(j - 1) * spec_hidden->nb[1]), mtp_backlog));
                if (j < n)
                    for (int l = 0; l < c.layers; ++l) {
                        auto & state = states[l];
                        if (c.is_recurrent(l)) {
                            auto * snapshots = spec_states.at(l), * history = spec_conv.at(l);
                            g.add(ggml_cpy(g.c(), ggml_view_1d(g.c(), snapshots, snapshots->ne[0], size_t(n - j - 1) * snapshots->nb[1]),
                                           ggml_reshape_1d(g.c(), state.recurrent, ggml_nelements(state.recurrent))));
                            g.add(ggml_cpy(g.c(), ggml_view_2d(g.c(), history, c.conv_kernel - 1, history->ne[1], history->nb[1], size_t(j) * sizeof(float)),
                                           state.conv));
                        } else if (spec_raw.contains(l)) {
                            const int end = start + j, tail = end % c.block_size;
                            if (tail) {
                                auto * raw = spec_raw.at(l);
                                const int offset = end - tail - (start - start % c.block_size);
                                g.add(ggml_cpy(g.c(), ggml_view_2d(g.c(), raw, c.index_dim, tail, raw->nb[1], size_t(offset) * raw->nb[1]),
                                               ggml_view_2d(g.c(), state.raw_index, c.index_dim, tail, state.raw_index->nb[1], 0)));
                            }
                        }
                    }
                g.run();
            }
            if (mtp_backlog) {
                // Rows through position start + consumed - 2 had accepted next tokens.
                mtp_next = std::min(mtp_next + mtp_rows, start + consumed - 1);
                mtp_state.device_kv_size = mtp_next;
                mtp_drafted_for = -1;
            }
            if (drafter) drafter->append_context(draft_capture, start, consumed, stats, profiler);
            captured_logits.clear();
            sequence.insert(sequence.end(), tokens.begin(), tokens.begin() + consumed);
            sequence_hash.resize(sequence.size());
            rope_table.resize(sequence.size());
            position += consumed;
            ++stats.speculative_verifications;
            stats.speculative_drafted += drafts.size();
            stats.speculative_accepted += uint64_t(consumed - 1);
            return emitted;
        } catch (...) { failed = true; throw; }
    }
    // Hybrid batch: like CPU-KV decode, GPU sublayers between two attention
    // layers form one segment graph, but over every token at once; the CPU
    // appends the batch's K/V and attends each query to its causal selection.
    // Weights stay resident and no KV prefix moves to the GPU.
    struct BatchSegment {
        std::unique_ptr<Graph> g;
        ggml_tensor * input = nullptr;   // [q_heads * head_dim, n] CPU attention outputs consumed here
        int attention = -1;              // attention layer whose projections end it; -1: head
        ggml_tensor * qkv = nullptr, * top = nullptr, * finite = nullptr, * logits = nullptr, * last = nullptr;
        int mtp_rows = 0;                // MTP KV rows appended from mtp_next
    };
    // First n tokens of a batch scratch tensor (token is the last dimension).
    ggml_tensor * batch_view(Graph & g, ggml_tensor * t, int n) {
        return t == batch_hidden ? ggml_view_3d(g.c(), t, t->ne[0], t->ne[1], n, t->nb[1], t->nb[2], 0)
                                 : ggml_view_2d(g.c(), t, t->ne[0], n, t->nb[1], 0);
    }
    BatchSegment build_batch_segment(int finished, ggml_gallocr * allocator, const std::vector<int32_t> & tokens, bool capture,
                                     bool speculative = false) {
        const int n = int(tokens.size()), start = position;
        const bool sparse = c.architecture == Architecture::Qwen4Exp;
        BatchSegment seg;
        seg.g = std::make_unique<Graph>(backend.get(), stats, true, profiler, "hybrid.batch", position, -1, nullptr, allocator, 16384);
        auto & g = *seg.g;
        auto shaped = [&](ggml_tensor * t) { return ggml_reshape_3d(g.c(), t, c.hidden, c.branches, n); };
        ggml_tensor * h;
        if (finished < 0) {
            auto * embedded = ggml_reshape_3d(g.c(), embed(g, tokens, 0, n), c.hidden, 1, n);
            h = ggml_repeat_4d(g.c(), embedded, c.hidden, c.branches, n, 1);
            g.mark(h, "embedding", -1);
        } else {
            const auto p = "blk." + std::to_string(finished) + ".";
            const int qwidth = c.q_heads * c.head_dim;
            seg.input = g.input(GGML_TYPE_F32, int64_t(qwidth) * n);
            auto * attended = ggml_mul(g.c(), ggml_reshape_2d(g.c(), seg.input, qwidth, n), ggml_sigmoid(g.c(), batch_view(g, batch_gate, n)));
            auto * projected = mm(g, p + "attn.out", attended);
            auto * residual = batch_view(g, batch_hidden, n);
            h = shaped(sparse ? batch_combine(g, residual, projected, batch_view(g, batch_inject, n))
                              : ggml_add(g.c(), ggml_reshape_2d(g.c(), residual, c.hidden, n), projected));
            h = shaped(build_batch_ffn(g, finished, h));
            capture_draft_layer(g, finished, h, n, draft_capture);
            g.mark(h, sparse ? "qsa.finish" : "full.finish", finished);
        }
        for (int layer = finished + 1; layer < c.layers; ++layer) {
            if (states[layer].ple) { h = shaped(build_batch_ple(g, layer, h, tokens, 0)); g.mark(h, "ple", layer); }
            if (c.is_recurrent(layer)) {
                h = shaped(build_batch_gdn(g, layer, h, speculative));
                h = shaped(build_batch_ffn(g, layer, h));
                capture_draft_layer(g, layer, h, n, draft_capture);
                g.mark(h, "gdn", layer);
                continue;
            }
            auto & state = states[layer];
            const auto p = "blk." + std::to_string(layer) + ".";
            // The attention residual input outlives this graph.
            g.add(ggml_cpy(g.c(), h, batch_view(g, batch_hidden, n)));
            auto mixed = sparse ? batch_mix(g, h, p + "hc_attn")
                : Mixed{norm(g, ggml_reshape_2d(g.c(), h, c.hidden, n), p + "attn_norm"), nullptr};
            auto * qg = mm(g, p + "attn.qg", mixed.value);
            auto * q = ggml_cont(g.c(), ggml_view_3d(g.c(), qg, c.head_dim, c.q_heads, n,
                size_t(2*c.head_dim)*sizeof(float), qg->nb[1], 0));
            auto * gate = ggml_cont(g.c(), ggml_view_3d(g.c(), qg, c.head_dim, c.q_heads, n,
                size_t(2*c.head_dim)*sizeof(float), qg->nb[1], size_t(c.head_dim)*sizeof(float)));
            q = batch_rope(g, norm(g, q, p + "attn.q_norm"), c.head_dim, c.q_heads, n, start);
            auto * k = ggml_reshape_3d(g.c(), mm(g, p + "attn.k", mixed.value), c.head_dim, c.kv_heads, n);
            k = batch_rope(g, norm(g, k, p + "attn.k_norm"), c.head_dim, c.kv_heads, n, start);
            auto * v = mm(g, p + "attn.v", mixed.value);
            g.add(ggml_cpy(g.c(), gate, batch_view(g, batch_gate, n)));
            if (sparse) {
                g.add(ggml_cpy(g.c(), mixed.inject, batch_view(g, batch_inject, n)));
                auto * iq = ggml_reshape_3d(g.c(), mm(g, p + "index.q", mixed.value), c.index_dim, c.index_heads, n);
                iq = batch_rope(g, norm(g, iq, p + "index.q_norm"), c.index_dim, c.index_heads, n, start);
                // Index-cache rows of the blocks this batch completes, as in prefill.
                auto * raw = mm(g, p + "index.k", mixed.value);
                const int old_tail = start % c.block_size;
                if (old_tail) raw = ggml_concat(g.c(), ggml_view_2d(g.c(), state.raw_index,
                    c.index_dim, old_tail, state.raw_index->nb[1], 0), raw, 1);
                // Raw rows from the start of the first block, for ring rollback.
                if (speculative) g.add(ggml_cpy(g.c(), raw, ggml_view_2d(g.c(), spec_raw.at(layer), c.index_dim, old_tail + n,
                                                                         spec_raw.at(layer)->nb[1], 0)));
                const int new_blocks = (old_tail + n) / c.block_size;
                if (new_blocks) {
                    auto * complete = ggml_cont(g.c(), ggml_view_2d(g.c(), raw, c.index_dim,
                        new_blocks * c.block_size, raw->nb[1], 0));
                    complete = ggml_reshape_3d(g.c(), complete, c.index_dim, c.block_size, new_blocks);
                    auto * pooled = ggml_reshape_3d(g.c(), ggml_mean(g.c(), ggml_cont(g.c(),
                        ggml_permute(g.c(), complete, 1, 0, 2, 3))), c.index_dim, 1, new_blocks);
                    pooled = norm(g, pooled, p + "index.k_norm");
                    std::vector<int> starts(new_blocks);
                    for (int j = 0; j < new_blocks; ++j) starts[j] = (start / c.block_size + j) * c.block_size;
                    pooled = rope_indices(g, pooled, starts);
                    auto * destination = ggml_view_2d(g.c(), state.index_cache, c.index_dim, new_blocks,
                        state.index_cache->nb[1], size_t(start / c.block_size) * state.index_cache->nb[1]);
                    // Ordered before the scoring below reads the cache (graph order).
                    g.add(ggml_cpy(g.c(), pooled, destination));
                }
                const int tail = (start + n) % c.block_size;
                if (tail) {
                    auto * source = ggml_view_2d(g.c(), raw, c.index_dim, tail, raw->nb[1], size_t(new_blocks * c.block_size) * raw->nb[1]);
                    g.add(ggml_cpy(g.c(), source, ggml_view_2d(g.c(), state.raw_index, c.index_dim, tail, state.raw_index->nb[1], 0)));
                }
                // Each query scores the blocks complete before it; later blocks get -inf.
                const int blocks = (start + n) / c.block_size;
                if (blocks) {
                    auto * compressed = ggml_view_2d(g.c(), state.index_cache, c.index_dim, blocks, state.index_cache->nb[1], 0);
                    std::vector<float> completed(n);
                    for (int i = 0; i < n; ++i) completed[i] = float((start + i + 1) / c.block_size);
                    auto * eligible = ggml_sub(g.c(),
                        ggml_repeat_4d(g.c(), ggml_reshape_2d(g.c(), g.floats(completed), 1, n), blocks, n, 1, 1),
                        ggml_arange(g.c(), 0, float(blocks), 1));
                    auto * causal_blocks = ggml_log(g.c(), ggml_step(g.c(), eligible));
                    ggml_tensor * scores = nullptr;
                    if (native_lightning_indexer()) {
                        auto * w = n == 1 ? index_weights : ggml_repeat_4d(g.c(), index_weights, c.index_heads, n, 1, 1);
                        scores = ggml_reshape_2d(g.c(), ggml_lightning_indexer(g.c(), iq,
                            ggml_reshape_3d(g.c(), compressed, c.index_dim, 1, blocks), w,
                            ggml_cast(g.c(), causal_blocks, GGML_TYPE_F16)), blocks, n);
                    } else {
                        scores = ggml_mul_mat(g.c(), ggml_cast(g.c(), compressed, GGML_TYPE_F32),
                            ggml_reshape_2d(g.c(), iq, c.index_dim, c.index_heads * n));
                        ggml_prec_set_acc(scores, GGML_PREC_F32);
                        scores = ggml_reshape_3d(g.c(), ggml_relu(g.c(), scores), blocks, c.index_heads, n);
                        scores = ggml_reshape_2d(g.c(), ggml_sum_rows(g.c(), ggml_cont(g.c(), ggml_permute(g.c(), scores, 1, 0, 2, 3))), blocks, n);
                        scores = ggml_scale(g.c(), scores, 1.0f / std::sqrt(float(c.index_dim)));
                        scores = ggml_add(g.c(), scores, causal_blocks);
                    }
                    seg.top = ggml_cont(g.c(), ggml_top_k(g.c(), scores, std::min(c.top_blocks, blocks)));
                    ggml_set_name(seg.top, (p + "index.batch_top_k").c_str());
                    g.output(seg.top);
                }
            }
            seg.qkv = ggml_concat(g.c(), ggml_concat(g.c(), ggml_reshape_1d(g.c(), q, ggml_nelements(q)),
                ggml_reshape_1d(g.c(), k, ggml_nelements(k)), 0), ggml_reshape_1d(g.c(), v, ggml_nelements(v)), 0);
            g.output(seg.qkv);
            g.mark(nullptr, sparse ? "qsa.prepare" : "full.prepare", layer);
            seg.attention = layer;
            return seg;
        }
        // Head: the last position always uses the single-column projection, as in
        // layer-major prefill, so its logits do not depend on capture.
        auto project = [&](ggml_tensor * source) {
            const int count = int(source->ne[2]);
            auto mixed = c.architecture == Architecture::Qwen35
                ? Mixed{norm(g, ggml_reshape_2d(g.c(), source, c.hidden, count), "output_norm.weight"), nullptr}
                : batch_mix(g, source, "head", false);
            return mm(g, "output.weight", mixed.value);
        };
        auto * finite = ggml_sum(g.c(), ggml_sub(g.c(), h, h));
        auto * flat = ggml_reshape_2d(g.c(), h, int64_t(c.hidden) * c.branches, n);
        if (mtp_backlog) {
            // MTP rows whose next token is known; in a speculative batch rows past
            // the accepted length are discarded by truncating MTP KV.
            seg.mtp_rows = build_mtp_catch_up(g, flat, tokens);
            if (!speculative) g.add(ggml_cpy(g.c(), ggml_view_1d(g.c(), flat, c.hidden, size_t(n - 1) * flat->nb[1]), mtp_backlog));
        }
        if (speculative) {
            // Every position's logits and final hidden row: sampling decides the
            // accepted length, after which the last consumed row is installed.
            auto * all = project(h);
            for (int i = 0; i < n; ++i)
                g.add(ggml_cpy(g.c(), ggml_view_1d(g.c(), all, c.vocab, size_t(i) * all->nb[1]), spec_logits[i]));
            g.add(ggml_cpy(g.c(), flat, ggml_view_2d(g.c(), spec_hidden, flat->ne[0], n, spec_hidden->nb[1], 0)));
            seg.finite = ggml_add(g.c(), finite, ggml_sum(g.c(), ggml_sub(g.c(), all, all)));
            g.output(seg.finite);
            g.mark(nullptr, "head", -1);
            return seg;
        }
        if (capture && n > 1) {
            seg.logits = project(h);
            g.output(seg.logits);
            finite = ggml_add(g.c(), finite, ggml_sum(g.c(), ggml_sub(g.c(), seg.logits, seg.logits)));
        }
        auto * tail = token_range(g.c(), h, n - 1, 1);
        seg.last = project(tail);
        g.add(ggml_cpy(g.c(), seg.last, last_logits));
        g.add(ggml_cpy(g.c(), tail, hidden));
        seg.finite = ggml_add(g.c(), finite, ggml_sum(g.c(), ggml_sub(g.c(), seg.last, seg.last)));
        g.output(seg.finite);
        g.mark(nullptr, "head", -1);
        return seg;
    }
    // CPU attention of every batch query for the layer whose projections end seg.
    std::vector<float> batch_segment_attention(BatchSegment & seg, int n, std::vector<Step> & steps, bool capture) {
        const int layer = seg.attention, start = position;
        auto & s = states[layer];
        const bool sparse = c.architecture == Architecture::Qwen4Exp;
        const size_t qn = size_t(c.q_heads) * c.head_dim, kn = size_t(c.kv_heads) * c.head_dim;
        const auto packed = seg.g->get<float>(seg.qkv);
        const auto top = seg.top ? seg.g->get<int32_t>(seg.top) : std::vector<int32_t>{};
        const char * phase = sparse ? "qsa.attention" : "full.attention";
        auto begin = Clock::now();
        {
            ProfileScope append(&profiler, "cpu", "kv_append_bf16", phase, start, layer, "CPU");
            append.event.bytes = 2 * kn * n * sizeof(uint16_t);
            const float * keys = packed.data() + qn * n, * values = keys + kn * n;
            for (int i = 0; i < n; ++i) {
                try {
                    s.attention->append({keys + kn * i, keys + kn * (i + 1)}, {values + kn * i, values + kn * (i + 1)});
                } catch (const std::overflow_error & error) {
                    throw std::overflow_error(std::string(error.what()) + " in layer " + std::to_string(layer) + " at position " +
                        std::to_string(start + i) + "; use --cpu-kv-precision bf16 for this model");
                }
            }
        }
        std::vector<std::vector<int32_t>> selections(n);
        for (int i = 0; i < n; ++i) {
            const int visible = start + i + 1;
            auto & selected = selections[i];
            if (sparse) {
                std::vector<int32_t> chosen;
                const int k = seg.top ? int(seg.top->ne[0]) : 0;
                for (int j = 0; j < k; ++j) {
                    const int id = top[size_t(i) * k + j];
                    if (id < visible / c.block_size) chosen.push_back(id);
                }
                selected = expand_blocks(chosen, visible, c.block_size);
            } else {
                selected.resize(visible);
                std::iota(selected.begin(), selected.end(), 0);
            }
        }
        ProfileScope attention_scope(&profiler, "cpu", sparse ? "sparse_attention" : "full_attention", phase, start, layer, "CPU");
        const std::vector<float> queries(packed.begin(), packed.begin() + qn * n);
        auto output = s.attention->attend_batch(queries, selections, &profiler, start, layer, phase);
        attention_scope.finish();
        (sparse ? stats.sparse_attention_calls : stats.full_attention_calls) += uint64_t(n);
        if (capture) for (int i = 0; i < n; ++i) steps[i].selections.push_back({layer, std::move(selections[i])});
        stats.attention_ms += elapsed(begin);
        return output;
    }
    std::vector<Step> prefill_hybrid(const std::vector<int32_t> & tokens, bool capture) {
        ProfileScope scope(&profiler, "prefill", "hybrid_batch", "prefill", position, -1, ggml_backend_name(backend.get()));
        const int n = int(tokens.size());
        std::vector<Step> result;
        for (int i = 0; i < n; ++i) result.push_back({position + i, {}, {}});
        int which = 0;
        auto seg = build_batch_segment(-1, decode_allocator_get(which), tokens, capture);
        seg.g->launch();
        for (;;) {
            BatchSegment next;
            if (seg.attention >= 0) {
                next = build_batch_segment(seg.attention, decode_allocator_get(which ^ 1), tokens, capture);
                next.g->reserve();
            }
            seg.g->wait();
            if (seg.attention < 0) break;
            const auto output = batch_segment_attention(seg, n, result, capture);
            next.g->put(next.input, output.data(), output.size() * sizeof(float));
            next.g->launch();
            seg = std::move(next);
            which ^= 1;
        }
        if (!std::isfinite(seg.g->get<float>(seg.finite)[0])) throw std::runtime_error("Non-finite logits or hidden values during prefill");
        if (capture) {
            if (seg.logits) {
                const auto all = seg.g->get<float>(seg.logits);
                for (int i = 0; i + 1 < n; ++i) result[i].logits.assign(all.begin() + size_t(i) * c.vocab, all.begin() + size_t(i + 1) * c.vocab);
            }
            result.back().logits = seg.g->get<float>(last_logits);
        }
        captured_logits = capture ? result.back().logits : std::vector<float>{};
        for (auto token : tokens) {
            if (!c.ple.layers.empty()) {
                previous_tokens.push_back(token);
                if (previous_tokens.size() >= size_t(c.ple.ngram_size)) previous_tokens.erase(previous_tokens.begin());
            }
            sampler->accept(token);
        }
        if (drafter) drafter->append_context(draft_capture, position, n, stats, profiler);
        sequence.insert(sequence.end(), tokens.begin(), tokens.end());
        commit_hashes(n);
        position += n; stats.prefill_tokens += uint64_t(n);
        if (mtp_backlog) { mtp_next = position - 1; mtp_state.device_kv_size = mtp_next; mtp_drafted_for = -1; }
        return result;
    }
    // Layer-major prefill: MTP KV rows for every prompt position whose next token
    // is known, from the batch's final hidden rows; the last becomes the backlog.
    void prefill_mtp(ggml_tensor * batch, const std::vector<int32_t> & tokens) {
        prefill_memory->protect(c.layers, {model.group(-1, WeightPart::Embedding), model.group(c.layers, WeightPart::Head),
                                           model.group(c.layers, WeightPart::Attention), model.group(c.layers, WeightPart::FeedForward)});
        const int count = int(tokens.size());
        const bool backlog = mtp_next == position - 1;
        if (!backlog && mtp_next != position) throw std::logic_error("MTP rows are inconsistent with the sequence");
        const int rows = int(backlog) + count - 1, padded = (c.context + 255) / 256 * 256;
        if (rows > 0)
            chunks("prefill.mtp", c.layers, rows, sizeof(float)*(16*uint64_t(c.hidden)+4*uint64_t(c.ffn)+2*uint64_t(padded)),
                   options.prefill_chunk_tokens, [&](int first, int n) {
                auto g = graph("prefill.mtp", c.layers, first);
                ggml_tensor * input = nullptr;
                int r = first;
                if (backlog && r == 0) { input = ggml_reshape_2d(g.c(), mtp_backlog, c.hidden, 1); ++r; }
                const int b0 = r - int(backlog), bn = first + n - r;
                if (bn > 0) {
                    auto * part = ggml_reshape_2d(g.c(), token_range(g.c(), batch, b0, bn), c.hidden, bn);
                    input = input ? ggml_concat(g.c(), input, part, 1) : part;
                }
                g.add(build_mtp(g, input, embed(g, tokens, first + (backlog ? 0 : 1), n), mtp_next, false));
                g.run();
            }, [&](int, int n) { mtp_next += n; mtp_state.device_kv_size = mtp_next; });
        auto g = graph("prefill.mtp", c.layers, count - 1);
        g.add(ggml_cpy(g.c(), ggml_reshape_1d(g.c(), token_range(g.c(), batch, count - 1, 1), c.hidden), mtp_backlog));
        g.run();
        mtp_state.device_kv_size = mtp_next; mtp_drafted_for = -1;
    }
    std::vector<Step> prefill(const std::vector<int32_t> & tokens, bool capture) {
        if (failed) throw std::runtime_error("Previous execution failed; call reset() before prefill");
        if (tokens.size() > size_t(c.context-position)) throw std::out_of_range("Prompt exceeds context capacity");
        for (auto token : tokens) if (token < 0 || token >= c.vocab) throw std::out_of_range("Prompt token outside vocabulary");
        if (tokens.empty()) return {};
        if (int(rope_table.size()) < position + int(tokens.size()))
            push_text_positions(position + int(tokens.size()) - int(rope_table.size()));
        mtp_sync(tokens[0]);
        if (batch_hidden && tokens.size() <= size_t(options.hybrid_batch_tokens)) {
            // Weights stay in the decode layout, so reusable decode segments survive.
            try { return prefill_hybrid(tokens, capture); } catch (...) { failed = true; throw; }
        }
        decode_graph.reset();
        hybrid.clear();
        std::vector<Step> result; result.reserve(tokens.size());
        if (!gpu) {
            const auto hashes = pending_hash;
            for (size_t i = 0; i < tokens.size(); ++i) {
                injected_row = injected.empty() ? nullptr : injected[i];
                try { result.push_back(decode(tokens[i], capture)); } catch (...) { injected_row = nullptr; throw; }
            }
            injected_row = nullptr;
            if (!hashes.empty()) std::copy(hashes.begin(), hashes.end(), sequence_hash.end() - long(hashes.size()));
            return result;
        }
        PrefillMemory memory(model, backend.get(), stats, profiler, options);
        prefill_memory = &memory;
        try {
            prefill_backend = make_backend(options);
            ProfileScope scope(&profiler, "prefill", "layer_major", "prefill", position, -1, ggml_backend_name(prefill_backend.get()));
            {
                std::unique_ptr<KVExporter> exporter;
                if (options.kv_placement == KVPlacement::CPU) {
                    exporter = std::make_unique<KVExporter>(backend.get(), stats, profiler);
                    memory.reclaim_completed = [&] { exporter->reap(); };
                    memory.wait_transfers = [&] { exporter->finish(); };
                }
                const int count = int(tokens.size());
                for (int i=0; i<count; ++i) result.push_back({position+i, {}, {}});
                const int embedding_group = c.tied_embeddings ? model.group(c.layers, WeightPart::Head) : model.group(-1, WeightPart::Embedding);
                memory.protect(-1, {embedding_group});
                PrefillTensorStorage activations(memory, prefill_backend.get());
                auto * batch = activations.tensor(GGML_TYPE_F32, c.hidden, c.branches, count);
                auto * finite_flag = activations.tensor(GGML_TYPE_F32, 1);
                ggml_tensor * draft_feats = drafter
                    ? activations.tensor(GGML_TYPE_F32, c.hidden, int64_t(drafter->target_layers().size()), count)
                    : nullptr;
                activations.allocate();
                chunks("prefill.embedding", -1, count, sizeof(float)*uint64_t(c.hidden)*(2*c.branches+1),
                       options.prefill_chunk_tokens, [&](int first, int n) {
                    auto g = graph("prefill.embedding", -1, first);
                    auto * target = token_range(g.c(), batch, first, n);
                    auto * embedded = ggml_reshape_3d(g.c(), embed(g, tokens, first, n), c.hidden, 1, n);
                    g.add(ggml_cpy(g.c(), ggml_repeat(g.c(), embedded, target), target)); g.run();
                });
                for (int layer=0; layer<c.layers; ++layer) {
                    ProfileScope layer_scope(&profiler, "layer", "batch", "prefill.layer", position, layer, ggml_backend_name(prefill_backend.get()));
                    if (states[layer].ple) batch_ple(batch, layer, tokens);
                    if (c.is_recurrent(layer)) batch_gdn(batch, layer);
                    else batch_attention(batch, layer, exporter.get(), result, capture);
                    batch_ffn(batch, layer, draft_feats);
                    ++stats.prefill_layers;
                }
                memory.protect(c.layers, {model.group(c.layers, WeightPart::Head)});
                auto project = [&](Graph & g, ggml_tensor * source) {
                        auto mixed = c.architecture == Architecture::Qwen35
                            ? Mixed{norm(g, ggml_reshape_2d(g.c(), source, c.hidden, source->ne[2]), "output_norm.weight"), nullptr}
                            : batch_mix(g, source, "head", false);
                        return mm(g, "output.weight", mixed.value);
                };
                chunks("prefill.head", c.layers, count,
                       sizeof(float)*(6*uint64_t(c.hidden)*c.branches+(capture ? 2*uint64_t(c.vocab) : 0)),
                       options.prefill_chunk_tokens, [&](int first, int n) {
                    auto g = graph("prefill.head", c.layers, first);
                    auto * source = token_range(g.c(), batch, first, n);
                    auto * logits = capture ? project(g, source) : nullptr;
                    if (logits) g.add(logits);
                    auto * finite = ggml_sum(g.c(), ggml_sub(g.c(), source, source));
                    if (logits) finite = ggml_add(g.c(), finite, ggml_sum(g.c(), ggml_sub(g.c(), logits, logits)));
                    g.add(ggml_cpy(g.c(), ggml_add(g.c(), finite_flag, finite), finite_flag));
                    g.run();
                    if (capture) {
                        auto all = g.get<float>(logits);
                        for (int i=0; i<n; ++i) result[first+i].logits.assign(all.begin()+size_t(i)*c.vocab, all.begin()+size_t(i+1)*c.vocab);
                    }
                });
                {
                    // Preserve the same final GEMV arithmetic with and without
                    // diagnostics, independent of the intermediate chunk sizes.
                    auto g = graph("prefill.head", c.layers, count-1);
                    auto * tail = token_range(g.c(), batch, count-1, 1);
                    auto * last = project(g, tail);
                    auto * finite = ggml_add(g.c(), finite_flag, ggml_sum(g.c(), ggml_sub(g.c(), last, last)));
                    g.add(finite); g.add(ggml_cpy(g.c(), last, last_logits));
                    g.add(ggml_cpy(g.c(), tail, hidden)); g.run();
                    if (!std::isfinite(g.get<float>(finite)[0])) throw std::runtime_error("Non-finite logits or hidden values during prefill");
                    if (capture) result.back().logits = g.get<float>(last_logits);
                }
                if (mtp_backlog) prefill_mtp(batch, tokens);
                if (drafter) {
                    ggml_backend_synchronize(prefill_backend.get());
                    drafter->append_context(draft_feats, position, count, stats, profiler);
                }
                if (exporter) exporter->finish();
            }
            memory.reclaim_completed = {}; memory.wait_transfers = {};
            memory.release_graph();
            // Release kernel-pool scratch before restoring the decode weight layout.
            prefill_backend.reset();
            memory.restore();
            prefill_memory = nullptr;
            captured_logits = capture ? result.back().logits : std::vector<float>{};
            for (auto token : tokens) {
                if (!c.ple.layers.empty()) {
                    previous_tokens.push_back(token);
                    if (previous_tokens.size() >= size_t(c.ple.ngram_size)) previous_tokens.erase(previous_tokens.begin());
                }
                sampler->accept(token);
            }
            sequence.insert(sequence.end(), tokens.begin(), tokens.end());
            commit_hashes(int(tokens.size()));
            position += int(tokens.size()); stats.prefill_tokens += tokens.size();
            return result;
        } catch (...) {
            memory.reclaim_completed = {}; memory.wait_transfers = {};
            prefill_backend.reset(); prefill_memory = nullptr; failed = true;
            throw;
        }
    }
    // One graph from embedding to logits. Builders chain activations instead of
    // round-tripping through the persistent hidden tensor between layers.
    void decode_single_graph(int32_t token) {
        const bool sparse = c.architecture == Architecture::Qwen4Exp;
        const int visible = position + 1, padded = (visible + 255) / 256 * 256;
        const int complete = sparse ? visible / c.block_size : 0;
        const int capacity_blocks = sparse ? std::max(1, c.context / c.block_size) : 0;
        const int qsa_padded = sparse && complete ? std::min(capacity_blocks, (complete + 255) / 256 * 256) : 0;
        // Both Qwen3.5 and QSA reuse the decode graph across 256-token KV and
        // 256-block QSA buckets; only PLE graphs carry position-dependent lookup structure.
        const bool reusable = c.ple.layers.empty();
        const bool rebuild = !decode_graph || !reusable || decode_graph->kv_padded != padded ||
                             decode_graph->qsa_padded != qsa_padded;
        if (rebuild) {
            decode_graph.reset();
            decode_graph = std::make_unique<Graph>(backend.get(), stats, gpu, profiler, "decode", position, -1,
                                                   nullptr, decode_allocator_get(), 16384);
            auto & g = *decode_graph;
            g.kv_padded = padded;
            g.token_input = g.input(GGML_TYPE_I32, 1);
            if (reusable && sparse) {
                g.scalars = g.input(GGML_TYPE_I32, 3);
                g.position_input = ggml_view_1d(g.c(), g.scalars, 1, 0);
                g.qsa_padded = qsa_padded;
                if (qsa_padded > 0) {
                    g.block_mask = g.input(native_lightning_indexer() ? GGML_TYPE_F16 : GGML_TYPE_F32, qsa_padded);
                    ggml_set_output(g.block_mask);
                    if (native_top_k_mask()) g.extra_input = g.input(GGML_TYPE_I32, c.block_size);
                    else { g.open_input = g.input(GGML_TYPE_F32, qsa_padded); ggml_set_output(g.open_input); }
                }
            } else {
                g.position_input = g.input(GGML_TYPE_I32, 1);
            }
            g.kv_row_input = g.input(GGML_TYPE_I64, 1);
            // Qwen3.5 and native top_k_mask consume the F16 mask directly;
            // composed_top_k_mask (Vulkan QSA) derives its mask in F32.
            const bool f16_mask = !sparse || native_top_k_mask();
            g.mask_input = g.input(f16_mask ? GGML_TYPE_F16 : GGML_TYPE_F32, padded);
            // Only one mask entry is updated per token, so the allocator must not
            // reuse this tensor's memory for intermediates after its last reader.
            ggml_set_output(g.mask_input);
            auto * embedded = ggml_get_rows(g.c(), weight("token_embd.weight"), g.token_input);
            auto * h = c.branches == 1 ? ggml_reshape_2d(g.c(), embedded, c.hidden, 1) : ggml_repeat(g.c(), embedded, hidden);
            for (int layer = 0; layer < c.layers; ++layer) {
                if (states[layer].ple) h = build_ple(g, layer, token, h);
                if (c.is_recurrent(layer)) { h = build_linear(g, layer, h); continue; }
                auto prepared = c.architecture == Architecture::Qwen35 ? full_prepare(g, layer, h) : sparse_prepare(g, layer, h);
                h = device_attention(g, layer, h, prepared.q, prepared.k, prepared.v, prepared.scores, prepared.top);
            }
            auto mixed = c.architecture == Architecture::Qwen35
                ? Mixed{norm(g, h, "output_norm.weight"), nullptr} : mix(g, h, "head", false);
            auto * logits = mm(g, "output.weight", mixed.value);
            g.add(ggml_cpy(g.c(), logits, last_logits));
            g.add(ggml_cpy(g.c(), h, hidden));
            g.finite = ggml_sum(g.c(), ggml_sub(g.c(), logits, logits));
            g.output(g.finite);
            if (reusable && !g.uploads.empty()) throw std::logic_error("Reusable decode graph has baked inputs");
            g.reserve();
            std::vector<float> mask(padded, -INFINITY);
            std::fill(mask.begin(), mask.begin() + visible, 0.0f);
            if (g.mask_input->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> half(mask.size());
                ggml_fp32_to_fp16_row(mask.data(), half.data(), int64_t(mask.size()));
                g.put(g.mask_input, half.data(), half.size() * sizeof(ggml_fp16_t));
            } else {
                g.put(g.mask_input, mask.data(), mask.size() * sizeof(float));
            }
        } else {
            if (decode_graph->mask_input->type == GGML_TYPE_F16) {
                const ggml_fp16_t unmasked = ggml_fp32_to_fp16(0.0f);
                decode_graph->put_at(decode_graph->mask_input, &unmasked, size_t(position) * sizeof(unmasked), sizeof(unmasked));
            } else {
                const float unmasked = 0.0f;
                decode_graph->put_at(decode_graph->mask_input, &unmasked, size_t(position) * sizeof(unmasked), sizeof(unmasked));
            }
        }
        auto & g = *decode_graph;
        const int64_t row = position;
        g.put(g.token_input, &token, sizeof(token));
        g.put(g.kv_row_input, &row, sizeof(row));
        if (g.scalars) {
            const int32_t scalars[3] = {rope_entry(position)[0], position / c.block_size, position % c.block_size};
            g.put(g.scalars, scalars, sizeof(scalars));
            if (g.block_positions) {
                const auto block = rope_entry(position / c.block_size * c.block_size);
                const int32_t block_positions[4] = {block[0], block[1], block[2], block[0]};
                g.put(g.block_positions, block_positions, sizeof(block_positions));
            }
            if (g.qsa_complete != complete) {
                if (g.block_mask) {
                    std::vector<float> bmask(size_t(qsa_padded), -INFINITY);
                    std::fill(bmask.begin(), bmask.begin() + std::min(complete, qsa_padded), 0.0f);
                    if (g.block_mask->type == GGML_TYPE_F16) {
                        std::vector<ggml_fp16_t> half(bmask.size());
                        ggml_fp32_to_fp16_row(bmask.data(), half.data(), int64_t(bmask.size()));
                        g.put(g.block_mask, half.data(), half.size() * sizeof(ggml_fp16_t));
                    } else {
                        g.put(g.block_mask, bmask.data(), bmask.size() * sizeof(float));
                    }
                }
                if (g.open_input) {
                    std::vector<float> open(size_t(qsa_padded), 0.0f);
                    std::fill(open.begin(), open.begin() + std::min(complete, qsa_padded), -INFINITY);
                    g.put(g.open_input, open.data(), open.size() * sizeof(float));
                }
                g.qsa_complete = complete;
            }
            if (g.extra_input) {
                std::vector<int32_t> extra(size_t(c.block_size), -1);
                for (int i = complete * c.block_size; i < visible; ++i) extra[size_t(i - complete * c.block_size)] = i;
                g.put(g.extra_input, extra.data(), extra.size() * sizeof(int32_t));
            }
        } else {
            const int32_t rope_position = rope_entry(position)[0];
            g.put(g.position_input, &rope_position, sizeof(rope_position));
        }
        g.run();
        if (!rebuild) ++stats.decode_graph_reuses;
        stats.gpu_attention_calls += rebuild ? 0 : uint64_t(std::count_if(states.begin(), states.end(),
            [](const LayerState & s) { return s.device_keys != nullptr; }));
        for (int layer = 0; layer < c.layers; ++layer)
            if (states[layer].device_keys) states[layer].device_kv_size = position + 1;
        if (!std::isfinite(g.get<float>(g.finite)[0])) throw std::runtime_error("Non-finite logits");
        if (!reusable) decode_graph.reset();
    }
    // CPU KV decode: every GPU sublayer between two CPU attention calls runs in one
    // graph on a reused decode allocator. Each graph ends with the next attention
    // layer's projections, downloaded as one Q|K|V vector (plus QSA top-k blocks).
    // While a segment executes, the host builds and allocates the next one.
    struct Segment {
        std::unique_ptr<Graph> g;
        ggml_tensor * input = nullptr;   // CPU attention output consumed by this segment
        int attention = -1;              // attention layer whose projections end it; -1: head
        bool sparse = false;
        ggml_tensor * qkv = nullptr, * top = nullptr, * finite = nullptr;
    };
    // padded >= 0 builds a reusable segment whose per-token values are inputs
    // (see Graph::scalars); padded is then the scored QSA block count.
    Segment build_segment(int finished, ggml_gallocr * allocator, int32_t token, bool capture, int padded = -1) {
        Segment seg;
        seg.g = std::make_unique<Graph>(backend.get(), stats, gpu, profiler, "hybrid.segment",
                                        position, -1, nullptr, allocator, 16384);
        auto & g = *seg.g;
        const bool reusable = padded >= 0;
        if (reusable) {
            // {rope position, index-cache row, raw-index ring row}
            g.scalars = g.input(GGML_TYPE_I32, 3);
            g.position_input = ggml_view_1d(g.c(), g.scalars, 1, 0);
            g.qsa_padded = padded;
            if (padded > 0) {
                g.block_mask = g.input(native_lightning_indexer() ? GGML_TYPE_F16 : GGML_TYPE_F32, padded);
                ggml_set_output(g.block_mask);
            }
            if (finished < 0) g.token_input = g.input(GGML_TYPE_I32, 1);
        }
        ggml_tensor * h;
        if (finished < 0) {
            h = injected_row ? g.floats({injected_row, injected_row + c.hidden})
                             : ggml_get_rows(g.c(), weight("token_embd.weight"), reusable ? g.token_input : g.integer(token));
            h = c.branches == 1 ? ggml_reshape_2d(g.c(), h, c.hidden, 1) : ggml_repeat(g.c(), h, hidden);
            g.mark(h, "embedding", -1);
        } else {
            auto & s = states[finished];
            const bool sparse = c.architecture == Architecture::Qwen4Exp;
            const auto p = "blk." + std::to_string(finished) + ".";
            seg.input = g.input(GGML_TYPE_F32, int64_t(c.q_heads) * c.head_dim);
            auto * attended = ggml_mul(g.c(), seg.input, ggml_sigmoid(g.c(), s.gate));
            auto * projected = mm(g, p + "attn.out", attended);
            auto * residual = sparse ? combine(g, hidden, projected, s.inject) : ggml_add(g.c(), hidden, projected);
            h = ffn(g, residual, p);
            capture_draft_layer(g, finished, h, 1, draft_capture);
            g.mark(h, sparse ? "qsa.finish" : "full.finish", finished);
        }
        for (int layer = finished + 1; layer < c.layers; ++layer) {
            auto & s = states[layer];
            if (s.ple) { h = build_ple(g, layer, token, h); g.mark(h, "ple", layer); }
            if (c.is_recurrent(layer)) {
                h = build_linear(g, layer, h);
                capture_draft_layer(g, layer, h, 1, draft_capture);
                g.mark(h, "gdn", layer);
                continue;
            }
            seg.sparse = c.architecture == Architecture::Qwen4Exp;
            auto prepared = seg.sparse ? sparse_prepare(g, layer, h) : full_prepare(g, layer, h);
            // The attention residual input outlives this graph.
            g.add(ggml_cpy(g.c(), h, hidden));
            seg.qkv = ggml_concat(g.c(), ggml_concat(g.c(), ggml_reshape_1d(g.c(), prepared.q, ggml_nelements(prepared.q)),
                ggml_reshape_1d(g.c(), prepared.k, ggml_nelements(prepared.k)), 0),
                ggml_reshape_1d(g.c(), prepared.v, ggml_nelements(prepared.v)), 0);
            g.output(seg.qkv);
            seg.top = prepared.top;
            if (seg.top) g.output(seg.top);
            g.mark(nullptr, seg.sparse ? "qsa.prepare" : "full.prepare", layer);
            seg.attention = layer;
            return seg;
        }
        auto mixed = c.architecture == Architecture::Qwen35
            ? Mixed{norm(g, h, "output_norm.weight"), nullptr} : mix(g, h, "head", false);
        auto * logits = mm(g, "output.weight", mixed.value);
        g.add(ggml_cpy(g.c(), logits, last_logits));
        g.add(ggml_cpy(g.c(), h, hidden));
        seg.finite = capture ? nullptr : ggml_sum(g.c(), ggml_sub(g.c(), logits, logits));
        if (seg.finite) g.output(seg.finite);
        g.mark(nullptr, "head", -1);
        return seg;
    }
    // Reused CPU-KV segments: built once per QSA block bucket, then replayed with
    // new scalar inputs, without per-token graph construction or allocation.
    struct HybridCache {
        std::vector<Segment> segments;
        std::vector<std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>> allocators;
        int padded = -1, complete = -1;
        void clear() { segments.clear(); allocators.clear(); padded = complete = -1; }
    } hybrid;
    void decode_hybrid_reused(int32_t token, bool capture, Step & step) {
        const bool sparse = c.architecture == Architecture::Qwen4Exp;
        const int visible = position + 1, complete = sparse ? visible / c.block_size : 0;
        const int capacity_blocks = std::max(1, c.context / c.block_size);
        // 256-block buckets: the graph is rebuilt only when the scored block count grows past one.
        const int padded = sparse && complete ? std::min(capacity_blocks, (complete + 255) / 256 * 256) : 0;
        if (hybrid.segments.empty() || hybrid.padded != padded) {
            hybrid.clear();
            for (int finished = -1;;) {
                hybrid.allocators.emplace_back(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())), ggml_gallocr_free);
                if (!hybrid.allocators.back()) throw std::runtime_error("Cannot create decode segment allocator");
                hybrid.segments.push_back(build_segment(finished, hybrid.allocators.back().get(), token, false, padded));
                auto & seg = hybrid.segments.back();
                if (!seg.g->uploads.empty()) throw std::logic_error("Reusable decode segment has baked inputs");
                seg.g->reserve();
                if (seg.attention < 0) break;
                finished = seg.attention;
            }
            hybrid.padded = padded;
        }
        if (hybrid.complete != complete) {
            // Only whole blocks change the mask; upload it to every QSA segment.
            std::vector<float> mask(size_t(padded), -INFINITY);
            std::fill(mask.begin(), mask.begin() + std::min(complete, padded), 0.0f);
            std::vector<ggml_fp16_t> half;
            for (auto & seg : hybrid.segments) if (seg.g->block_mask) {
                if (seg.g->block_mask->type == GGML_TYPE_F16) {
                    if (half.empty()) {
                        half.resize(mask.size());
                        ggml_fp32_to_fp16_row(mask.data(), half.data(), int64_t(mask.size()));
                    }
                    seg.g->put(seg.g->block_mask, half.data(), half.size() * sizeof(ggml_fp16_t));
                } else {
                    seg.g->put(seg.g->block_mask, mask.data(), mask.size() * sizeof(float));
                }
            }
            hybrid.complete = complete;
        }
        const auto block = rope_entry(sparse ? position / c.block_size * c.block_size : 0);
        const int32_t scalars[3] = {rope_entry(position)[0], sparse ? position / c.block_size : 0, sparse ? position % c.block_size : 0};
        const int32_t block_positions[4] = {block[0], block[1], block[2], block[0]};
        std::vector<float> output;
        for (size_t i = 0; i < hybrid.segments.size(); ++i) {
            auto & seg = hybrid.segments[i];
            seg.g->put(seg.g->scalars, scalars, sizeof(scalars));
            if (seg.g->block_positions) seg.g->put(seg.g->block_positions, block_positions, sizeof(block_positions));
            if (i == 0) seg.g->put(seg.g->token_input, &token, sizeof(token));
            else seg.g->put(seg.input, output.data(), output.size() * sizeof(float));
            seg.g->launch();
            seg.g->wait();
            if (seg.attention < 0) break;
            output = segment_attention(seg, visible, complete, step);
        }
        auto & head = hybrid.segments.back();
        captured_logits.clear();
        if (capture) step.logits = head.g->get<float>(last_logits);
        if (!std::isfinite(head.g->get<float>(head.finite)[0]) ||
            !std::all_of(step.logits.begin(), step.logits.end(), [](float f) { return std::isfinite(f); }))
            throw std::runtime_error("Non-finite logits");
        if (drafter) drafter->append_context(draft_capture, position, 1, stats, profiler);
        captured_logits = step.logits;
    }
    // CPU attention for the layer whose projections end seg.
    std::vector<float> segment_attention(Segment & seg, int visible, int complete, Step & step) {
        const int layer = seg.attention;
        auto & s = states[layer];
        std::vector<int32_t> selected;
        if (seg.sparse) {
            auto blocks = seg.top ? seg.g->get<int32_t>(seg.top) : std::vector<int32_t>{};
            // Padded scoring may rank masked (incomplete or future) blocks last.
            blocks.erase(std::remove_if(blocks.begin(), blocks.end(), [&](int32_t b) { return b >= complete; }), blocks.end());
            ProfileScope expand(&profiler, "cpu", "expand_blocks", "qsa.attention", position, layer, "CPU");
            selected = expand_blocks(blocks, visible, c.block_size);
        } else {
            selected.resize(visible);
            std::iota(selected.begin(), selected.end(), 0);
        }
        const auto packed = seg.g->get<float>(seg.qkv);
        const size_t qn = size_t(c.q_heads) * c.head_dim, kn = size_t(c.kv_heads) * c.head_dim;
        const char * phase = seg.sparse ? "qsa.attention" : "full.attention";
        auto start = Clock::now();
        ProfileScope append(&profiler, "cpu", "kv_append_bf16", phase, position, layer, "CPU");
        append.event.bytes = 2 * kn * sizeof(uint16_t);
        try { s.attention->append(packed.data() + qn, packed.data() + qn + kn); }
        catch (const std::overflow_error & error) {
            throw std::overflow_error(std::string(error.what()) + " in layer " + std::to_string(layer) + " at position " +
                std::to_string(position) + "; use --cpu-kv-precision bf16 for this model");
        }
        append.finish();
        ProfileScope attention_scope(&profiler, "cpu", seg.sparse ? "sparse_attention" : "full_attention", phase, position, layer, "CPU");
        auto output = s.attention->attend(packed.data(), selected, &profiler, position, layer, phase);
        attention_scope.finish();
        stats.attention_ms += elapsed(start);
        ++(seg.sparse ? stats.sparse_attention_calls : stats.full_attention_calls);
        step.selections.push_back({layer, std::move(selected)});
        return output;
    }
    void decode_hybrid(int32_t token, bool capture, Step & step) {
        const auto e = rope_entry(position);
        // Reusable segments carry a token id and a text position; an image row
        // of the sequential reference prefill builds its own graphs.
        if (c.ple.layers.empty() && !injected_row && e[1] == e[0] && e[2] == e[0]) { decode_hybrid_reused(token, capture, step); return; }
        const int visible = position + 1;
        int which = 0;
        auto seg = build_segment(-1, decode_allocator_get(which), token, capture);
        seg.g->launch();
        for (;;) {
            Segment next;
            if (seg.attention >= 0) {
                next = build_segment(seg.attention, decode_allocator_get(which ^ 1), token, capture);
                next.g->reserve();
            }
            seg.g->wait();
            if (seg.attention < 0) break;
            const int layer = seg.attention;
            auto & s = states[layer];
            std::vector<int32_t> selected;
            if (seg.sparse) {
                auto blocks = seg.top ? seg.g->get<int32_t>(seg.top) : std::vector<int32_t>{};
                ProfileScope expand(&profiler, "cpu", "expand_blocks", "qsa.attention", position, layer, "CPU");
                selected = expand_blocks(blocks, visible, c.block_size);
            } else {
                selected.resize(visible);
                std::iota(selected.begin(), selected.end(), 0);
            }
            const auto packed = seg.g->get<float>(seg.qkv);
            const size_t qn = size_t(c.q_heads) * c.head_dim, kn = size_t(c.kv_heads) * c.head_dim;
            const char * phase = seg.sparse ? "qsa.attention" : "full.attention";
            auto start = Clock::now();
            ProfileScope append(&profiler, "cpu", "kv_append_bf16", phase, position, layer, "CPU");
            append.event.bytes = 2 * kn * sizeof(ggml_bf16_t);
            try { s.attention->append(packed.data() + qn, packed.data() + qn + kn); }
            catch (const std::overflow_error & error) {
                throw std::overflow_error(std::string(error.what()) + " in layer " + std::to_string(layer) + " at position " +
                    std::to_string(position) + "; use --cpu-kv-precision bf16 for this model");
            }
            append.finish();
            ProfileScope attention_scope(&profiler, "cpu", seg.sparse ? "sparse_attention" : "full_attention", phase, position, layer, "CPU");
            auto output = s.attention->attend(packed.data(), selected, &profiler, position, layer, phase);
            attention_scope.finish();
            stats.attention_ms += elapsed(start);
            ++(seg.sparse ? stats.sparse_attention_calls : stats.full_attention_calls);
            step.selections.push_back({layer, std::move(selected)});
            next.g->put(next.input, output.data(), output.size() * sizeof(float));
            next.g->launch();
            seg = std::move(next);
            which ^= 1;
        }
        captured_logits.clear();
        if (capture) step.logits = seg.g->get<float>(last_logits);
        if ((seg.finite && !std::isfinite(seg.g->get<float>(seg.finite)[0])) ||
            !std::all_of(step.logits.begin(), step.logits.end(), [](float f) { return std::isfinite(f); }))
            throw std::runtime_error("Non-finite logits");
        if (drafter) drafter->append_context(draft_capture, position, 1, stats, profiler);
        captured_logits = step.logits;
    }
    Step decode(int32_t token, bool capture_logits) {
        if (!mtp_backlog) return decode_step(token, capture_logits);
        if (failed) throw std::runtime_error("Previous decode failed; call reset() before reusing the engine");
        mtp_sync(token);
        auto step = decode_step(token, capture_logits);
        try { mtp_after_decode(token); } catch (...) { failed = true; throw; }
        return step;
    }
    Step decode_step(int32_t token, bool capture_logits) {
        if (failed) throw std::runtime_error("Previous decode failed; call reset() before reusing the engine");
        if (token < 0 || token >= c.vocab) throw std::out_of_range("Token ID outside vocabulary");
        if (position >= c.context) throw std::out_of_range("Context capacity exceeded; reset before decoding a new sequence");
        try {
            ProfileScope token_scope(&profiler, "token", "decode", "decode", position, -1, "CPU");
            if (int(rope_table.size()) == position) push_text_positions(1);
            if (options.kv_placement == KVPlacement::CPU) {
                Step step{position, {}, {}};
                decode_hybrid(token, capture_logits, step);
                if (!c.ple.layers.empty()) {
                    previous_tokens.push_back(token);
                    if (previous_tokens.size() >= size_t(c.ple.ngram_size)) previous_tokens.erase(previous_tokens.begin());
                }
                sampler->accept(token);
                sequence.push_back(token); sequence_hash.push_back(0);
                ++position;
                return step;
            }
            if (single_graph_decode(capture_logits)) {
                Step step{position, {}, {}};
                decode_single_graph(token);
                captured_logits.clear();
                if (!c.ple.layers.empty()) {
                    previous_tokens.push_back(token);
                    if (previous_tokens.size() >= size_t(c.ple.ngram_size)) previous_tokens.erase(previous_tokens.begin());
                }
                sampler->accept(token);
                sequence.push_back(token); sequence_hash.push_back(0);
                ++position;
                return step;
            }
            auto emb = graph("embedding");
            auto * token_embedding = injected_row ? emb.floats({injected_row, injected_row + c.hidden})
                                                  : ggml_get_rows(emb.c(), weight("token_embd.weight"), emb.integer(token));
            emb.add(ggml_cpy(emb.c(), ggml_repeat(emb.c(), token_embedding, hidden), hidden));
            emb.run();
            Step step{position, {}, {}};
            for (int layer = 0; layer < c.layers; ++layer) {
                if (states[layer].ple) ple_layer(layer, token);
                if (c.is_recurrent(layer)) linear_layer(layer);
                else {
                    auto selection = c.architecture == Architecture::Qwen35 ? full_layer(layer, capture_logits) : sparse_layer(layer, capture_logits);
                    if (capture_logits || options.kv_placement == KVPlacement::CPU)
                        step.selections.push_back(std::move(selection));
                }
            }
            auto head = graph("head");
            auto mixed = c.architecture == Architecture::Qwen35
                ? Mixed{norm(head, hidden, "output_norm.weight"), nullptr} : mix(head, hidden, "head", false);
            auto * logits = mm(head, "output.weight", mixed.value);
            head.add(ggml_cpy(head.c(), logits, last_logits));
            // x-x is zero for finite x, NaN for NaN/Inf. Validate every prompt
            // position without downloading its full vocabulary vector.
            auto * finite = capture_logits ? nullptr : ggml_sum(head.c(), ggml_sub(head.c(), logits, logits));
            if (finite) head.add(finite);
            head.run();
            captured_logits.clear();
            if (capture_logits) step.logits = head.get<float>(last_logits);
            if ((finite && !std::isfinite(head.get<float>(finite)[0])) ||
                !std::all_of(step.logits.begin(), step.logits.end(), [](float f) { return std::isfinite(f); }))
                throw std::runtime_error("Non-finite logits");
            captured_logits = step.logits;
            if (!c.ple.layers.empty()) {
                previous_tokens.push_back(token);
                if (previous_tokens.size() >= size_t(c.ple.ngram_size)) previous_tokens.erase(previous_tokens.begin());
            }
            sampler->accept(token);
            sequence.push_back(token); sequence_hash.push_back(0);
            ++position;
            return step;
        } catch (...) { failed = true; throw; }
    }
    int32_t sample() {
        if (failed) throw std::runtime_error("Previous execution failed; call reset() before sampling");
        if (!position) throw std::logic_error("Decode at least one token before sampling");
        try { return sampler->sample(last_logits, captured_logits.empty() ? nullptr : &captured_logits, position - 1); }
        catch (...) { failed = true; throw; }
    }
    std::vector<float> logits() {
        if (failed) throw std::runtime_error("Previous execution failed; call reset() before reading logits");
        if (!position) throw std::logic_error("Decode at least one token before reading logits");
        if (!captured_logits.empty()) return captured_logits;
        std::vector<float> values(size_t(c.vocab));
        ggml_backend_synchronize(backend.get());
        ggml_backend_tensor_get(last_logits, values.data(), 0, values.size() * sizeof(float));
        if (!ggml_backend_is_cpu(backend.get())) stats.device_to_host_bytes += values.size() * sizeof(float);
        return values;
    }
    // Per-sequence device state that KV truncation cannot rewind. Index-cache
    // rows need no snapshot: rows of blocks complete before the restored
    // position belong to the shared prefix, later rows are rewritten when their
    // block completes and are masked out of scoring until then.
    std::vector<ggml_tensor *> rollback_tensors() const {
        std::vector<ggml_tensor *> result{hidden, last_logits};
        if (mtp_backlog) result.push_back(mtp_backlog);
        for (const auto & s : states)
            for (auto * t : {s.conv, s.recurrent, s.ple_conv, s.raw_index}) if (t) result.push_back(t);
        return result;
    }
    size_t checkpoint_bytes(size_t captured) const {
        size_t bytes = captured * sizeof(float);
        for (auto * t : rollback_tensors()) bytes += ggml_nbytes(t);
        return bytes;
    }
    // Copies the state of the current position to host memory.
    Checkpoint take_checkpoint(bool pin, SnapshotRole role) {
        ProfileScope scope(&profiler, "host", "prompt_checkpoint_save", "prompt_cache", position, -1, "CPU");
        ggml_backend_synchronize(backend.get());
        auto state = std::make_shared<Bytes>(checkpoint_bytes(captured_logits.size()));
        uint8_t * at = state->data.get();
        for (auto * t : rollback_tensors()) {
            const size_t bytes = ggml_nbytes(t);
            ggml_backend_tensor_get(t, at, 0, bytes);
            at += bytes;
            stats.device_to_host_bytes += bytes;
        }
        if (!captured_logits.empty()) std::memcpy(at, captured_logits.data(), captured_logits.size() * sizeof(float));
        const int anchor = role == SnapshotRole::Generated ? std::min(last_prompt_end, position) : position;
        return {position, std::move(state), captured_logits.size(), mtp_next, mtp_drafted_for, pin, role, anchor};
    }
    // Snapshots the current position; `pin` exempts it from the count limit.
    void save_checkpoint(bool pin = false, SnapshotRole role = SnapshotRole::End) {
        if ((!options.prompt_cache_checkpoints && !pin) || !position) return;
        if (!checkpoints.empty() && checkpoints.back().position == position) {
            pin = pin || checkpoints.back().pinned;
            if (checkpoints.back().role == SnapshotRole::Break) role = SnapshotRole::Break;
            checkpoints.pop_back();
        }
        checkpoints.push_back(take_checkpoint(pin, role));
        trim_checkpoints();
    }
    // Drops the oldest unpinned snapshots beyond the count limit.
    void trim_checkpoints() {
        size_t unpinned = 0;
        for (const auto & checkpoint : checkpoints) unpinned += !checkpoint.pinned;
        for (auto it = checkpoints.begin(); unpinned > size_t(options.prompt_cache_checkpoints) && it != checkpoints.end();) {
            if (it->pinned) { ++it; continue; }
            it = checkpoints.erase(it);
            --unpinned;
        }
        update_checkpoint_bytes();
    }
    void update_checkpoint_bytes() {
        stats.prompt_cache_checkpoint_bytes = 0;
        stats.prompt_cache_pinned = 0;
        for (const auto & checkpoint : checkpoints) {
            stats.prompt_cache_checkpoint_bytes += checkpoint.state->size;
            stats.prompt_cache_pinned += checkpoint.pinned;
        }
    }
    void keep_checkpoints(const std::vector<int> & positions) {
        for (auto & checkpoint : checkpoints)
            checkpoint.pinned = std::find(positions.begin(), positions.end(), checkpoint.position) != positions.end();
        trim_checkpoints();
    }
    // Rewinds to `checkpoint` (or to an empty sequence when null).
    void restore_checkpoint(const Checkpoint * checkpoint) {
        const int target = checkpoint ? checkpoint->position : 0;
        ProfileScope scope(&profiler, "host", "prompt_checkpoint_restore", "prompt_cache", target, -1, "CPU");
        decode_graph.reset();
        hybrid.clear();
        ggml_backend_synchronize(backend.get());
        const uint8_t * saved = checkpoint ? checkpoint->state->data.get() : nullptr;
        for (auto * t : rollback_tensors()) {
            const size_t bytes = ggml_nbytes(t);
            if (!checkpoint) { ggml_backend_tensor_memset(t, 0, 0, bytes); continue; }
            ggml_backend_tensor_set(t, saved, 0, bytes);
            saved += bytes;
            stats.host_to_device_bytes += bytes;
        }
        for (auto & s : states) {
            if (s.attention) s.attention->truncate(target);
            if (s.device_keys) s.device_kv_size = target;
        }
        sequence.resize(size_t(target));
        sequence_hash.resize(size_t(target));
        rope_table.resize(size_t(target));
        previous_tokens.clear();
        if (!c.ple.layers.empty())
            previous_tokens.assign(sequence.end() - std::min<size_t>(sequence.size(), c.ple.ngram_size - 1), sequence.end());
        sampler->rewind(sequence);
        captured_logits.assign(checkpoint ? checkpoint->captured : 0, 0.0f);
        if (!captured_logits.empty()) std::memcpy(captured_logits.data(), saved, captured_logits.size() * sizeof(float));
        // MTP KV rows below the snapshot's mtp_next belong to the shared prefix.
        mtp_next = checkpoint ? checkpoint->mtp_next : 0;
        mtp_drafted_for = checkpoint ? checkpoint->mtp_drafted_for : -1;
        mtp_state.device_kv_size = mtp_next;
        if (drafter) drafter->truncate(target);
        position = target;
        while (!checkpoints.empty() && checkpoints.back().position > target) checkpoints.pop_back();
        update_checkpoint_bytes();
        ++stats.prompt_cache_restores;
    }
    // Sequence rows a cache-store blob carries: the MRoPE positions and KV rows
    // of [first, first + count) in every attention layer, the index-cache rows
    // of the blocks complete within them, and MTP KV rows. MTP row i is
    // computed with token i + 1, so the MTP rows of a range trail it by one.
    struct Rows { int first = 0, count = 0, index_first = 0, index_count = 0, mtp_first = 0, mtp_count = 0; };
    Rows rows_of(int first, int end, int mtp_end) const {
        Rows rows{first, end - first};
        if (c.architecture == Architecture::Qwen4Exp) {
            rows.index_first = first / c.block_size;
            rows.index_count = end / c.block_size - rows.index_first;
        }
        if (mtp_backlog) {
            rows.mtp_first = std::max(first - 1, 0);
            rows.mtp_count = std::max(mtp_end - rows.mtp_first, 0);
        }
        return rows;
    }
    Rows chunk_rows(int index) const { return rows_of(index * store_chunk, (index + 1) * store_chunk, (index + 1) * store_chunk - 1); }
    static size_t kv_bytes(const LayerState & s, int count) {
        if (s.attention) return s.attention->rows_bytes(count);
        return s.device_keys ? 2 * size_t(s.device_keys->ne[2]) * size_t(count) * s.device_keys->nb[1] : 0;
    }
    size_t rows_bytes(const Rows & rows) const {
        size_t bytes = size_t(rows.count) * sizeof(rope_table[0]) + kv_bytes(mtp_state, rows.mtp_count);
        for (const auto & s : states) {
            bytes += kv_bytes(s, rows.count);
            if (s.index_cache) bytes += size_t(rows.index_count) * s.index_cache->nb[1];
        }
        return bytes;
    }
    // Rows of a device KV tensor ([dim, token, kv_head]) are contiguous per head.
    template<class Copy> static void device_rows(ggml_tensor * t, int first, int count, Copy && copy) {
        if (!count) return;
        for (int64_t head = 0; head < t->ne[2]; ++head)
            copy(t, size_t(head) * t->nb[2] + size_t(first) * t->nb[1], size_t(count) * t->nb[1]);
    }
    template<class Copy> void each_device_range(const Rows & rows, Copy && copy) {
        for (const auto & s : states)
            if (s.index_cache && rows.index_count)
                copy(s.index_cache, size_t(rows.index_first) * s.index_cache->nb[1], size_t(rows.index_count) * s.index_cache->nb[1]);
        if (rows.mtp_count) {
            device_rows(mtp_state.device_keys, rows.mtp_first, rows.mtp_count, copy);
            device_rows(mtp_state.device_values, rows.mtp_first, rows.mtp_count, copy);
        }
    }
    void read_rows(const Rows & rows, uint8_t * out) {
        ggml_backend_synchronize(backend.get());
        std::memcpy(out, rope_table.data() + rows.first, size_t(rows.count) * sizeof(rope_table[0]));
        out += size_t(rows.count) * sizeof(rope_table[0]);
        const auto get = [&](ggml_tensor * t, size_t offset, size_t bytes) {
            ggml_backend_tensor_get(t, out, offset, bytes);
            out += bytes;
            if (!ggml_backend_is_cpu(backend.get())) stats.device_to_host_bytes += bytes;
        };
        for (const auto & s : states) {
            if (s.attention) { s.attention->read_rows(rows.first, rows.count, out); out += s.attention->rows_bytes(rows.count); }
            else if (s.device_keys) { device_rows(s.device_keys, rows.first, rows.count, get); device_rows(s.device_values, rows.first, rows.count, get); }
        }
        each_device_range(rows, get);
    }
    // KV sizes and the sequence are left as they are; `rope` receives the positions.
    void write_rows(const Rows & rows, const uint8_t * in, std::vector<std::array<int32_t, 4>> & rope) {
        if (rope.size() < size_t(rows.first + rows.count)) rope.resize(size_t(rows.first + rows.count));
        std::memcpy(rope.data() + rows.first, in, size_t(rows.count) * sizeof(rope[0]));
        in += size_t(rows.count) * sizeof(rope[0]);
        const auto set = [&](ggml_tensor * t, size_t offset, size_t bytes) {
            ggml_backend_tensor_set(t, in, offset, bytes);
            in += bytes;
            if (!ggml_backend_is_cpu(backend.get())) stats.host_to_device_bytes += bytes;
        };
        for (auto & s : states) {
            if (s.attention) { s.attention->write_rows(rows.first, rows.count, in); in += s.attention->rows_bytes(rows.count); }
            else if (s.device_keys) { device_rows(s.device_keys, rows.first, rows.count, set); device_rows(s.device_values, rows.first, rows.count, set); }
        }
        each_device_range(rows, set);
    }
    // Copies to the cache store the snapshots of the current sequence beyond
    // `beyond` that it lacks, each with the KV rows below it: the snapshots
    // inside prompts, the latest prompt end (earlier ends are superseded by
    // it) and `extra`. False when `interrupt` stopped the copy.
    bool sync_store(const std::function<bool()> & interrupt, int beyond = 0, const Checkpoint * extra = nullptr) {
        if (!store || failed || !position) return true;
        std::vector<const Checkpoint *> targets;
        const Checkpoint * end = nullptr;
        for (const auto & checkpoint : checkpoints) {
            if (checkpoint.role == SnapshotRole::End) end = &checkpoint;
            else targets.push_back(&checkpoint);
        }
        if (end) targets.push_back(end);
        if (extra) targets.push_back(extra);
        std::sort(targets.begin(), targets.end(), [](const Checkpoint * a, const Checkpoint * b) { return a->position < b->position; });
        std::vector<uint64_t> chain;
        uint64_t stamp = 0;
        const auto start = Clock::now();
        const auto finish = [&](bool complete) {
            if (stamp) stats.cache_store_save_ms += elapsed(start);
            return complete;
        };
        const auto describe_rows = [&](StoreKind kind, int first, int last) {
            StoreMeta meta;
            meta.key = {kind, last, chain[size_t(last)]};
            meta.first = first;
            meta.parent = chain[size_t(first)];
            meta.tokens.assign(sequence.begin() + first, sequence.begin() + last);
            if (std::any_of(sequence_hash.begin() + first, sequence_hash.begin() + last, [](uint64_t hash) { return hash != 0; }))
                meta.images.assign(sequence_hash.begin() + first, sequence_hash.begin() + last);
            return meta;
        };
        for (const auto * checkpoint : targets) {
            const int p = checkpoint->position;
            if (p <= beyond || p > position) continue;
            if (chain.empty()) chain = prefix_chain(sequence, sequence_hash, sequence.size());
            if (store->contains({StoreKind::Snapshot, p, chain[size_t(p)]})) continue;
            if (!stamp) stamp = store->tick();
            ProfileScope scope(&profiler, "host", "cache_store_save", "prompt_cache", p, -1, "CPU");
            const int tail = p / store_chunk * store_chunk;
            for (int index = 0; index < tail / store_chunk; ++index) {
                const int last = (index + 1) * store_chunk;
                if (store->contains({StoreKind::Chunk, last, chain[size_t(last)]})) continue;
                if (interrupt && interrupt()) return finish(false);
                const auto rows = chunk_rows(index);
                auto payload = std::make_shared<Bytes>(rows_bytes(rows));
                read_rows(rows, payload->data.get());
                stats.cache_store_saved_bytes += payload->size;
                // Refused: the store has no room beside what is more recent.
                if (!store->put(describe_rows(StoreKind::Chunk, index * store_chunk, last), {std::move(payload)}, stamp)) return finish(true);
            }
            if (interrupt && interrupt()) return finish(false);
            auto meta = describe_rows(StoreKind::Snapshot, tail, p);
            meta.role = checkpoint->role;
            meta.anchor_position = std::min(checkpoint->anchor, p);
            meta.anchor_hash = chain[size_t(meta.anchor_position)];
            // An MTP row drafted for a token that was not consumed yet is redone after a restore.
            meta.mtp_next = std::min(checkpoint->mtp_next, p - 1);
            meta.captured = checkpoint->captured;
            const auto rows = rows_of(tail, p, meta.mtp_next);
            auto payload = std::make_shared<Bytes>(rows_bytes(rows));
            read_rows(rows, payload->data.get());
            stats.cache_store_saved_bytes += payload->size + checkpoint->state->size;
            if (!store->put(std::move(meta), {checkpoint->state, std::move(payload)}, stamp, &chain)) return finish(true);
        }
        return finish(true);
    }
    // Saves the sequence up to its last position, as when another replaces it.
    void save_sequence(int beyond, bool with_reply) {
        const int saved = checkpoints.empty() ? 0 : checkpoints.back().position;
        if (with_reply && position > saved) {
            const auto reply = take_checkpoint(false, SnapshotRole::Generated);
            sync_store({}, beyond, &reply);
        } else sync_store({}, beyond);
    }
    void flush_store() {
        if (!store) return;
        if (!failed && position) save_sequence(0, true);
        store->flush();
    }
    // Makes the stored snapshot `match` the sequence: KV rows beyond the first
    // `live` positions, which the engine holds, come from the store. False
    // when a blob could not be read; the sequence is then unchanged, though
    // rows above the live prefix may hold stored copies of the same prefix.
    bool restore_stored(const StoreMatch & match, const std::vector<int32_t> & tokens, const std::vector<uint64_t> & hashes,
                        int live, int floor) {
        const auto start = Clock::now();
        const int p = match.snapshot.key.position;
        ProfileScope scope(&profiler, "host", "cache_store_restore", "prompt_cache", p, -1, "CPU");
        decode_graph.reset();
        hybrid.clear();
        ggml_backend_synchronize(backend.get());
        std::vector<std::array<int32_t, 4>> rope(rope_table.begin(), rope_table.begin() + std::min<long>(long(rope_table.size()), std::min(live, p)));
        std::vector<Blob> snapshot;
        try {
            for (size_t i = 0; i < match.chunks.size(); ++i) {
                for (size_t ahead = i + 1; ahead < std::min(match.chunks.size(), i + 4); ++ahead) store->prefetch(match.chunks[ahead].key);
                if (i + 3 >= match.chunks.size()) store->prefetch(match.snapshot.key);
                const auto & chunk = match.chunks[i];
                const auto parts = store->load(chunk.key);
                const auto rows = rows_of(chunk.first, chunk.key.position, chunk.key.position - 1);
                if (parts.size() != 1 || parts[0]->size != rows_bytes(rows)) throw std::runtime_error("Cache store: a chunk does not fit the engine");
                write_rows(rows, parts[0]->data.get(), rope);
            }
            snapshot = store->load(match.snapshot.key);
            const auto rows = rows_of(match.snapshot.first, p, match.snapshot.mtp_next);
            if (snapshot.size() != 2 || snapshot[0]->size != checkpoint_bytes(size_t(match.snapshot.captured)) || snapshot[1]->size != rows_bytes(rows))
                throw std::runtime_error("Cache store: a snapshot does not fit the engine");
            if (p > live) write_rows(rows, snapshot[1]->data.get(), rope);
            if (rope.size() != size_t(p)) throw std::runtime_error("Cache store: the stored rows do not reach the snapshot");
        } catch (const std::runtime_error &) { return false; }
        // From here the sequence is the stored one. Snapshots of the replaced
        // sequence stay valid within the prefix both share.
        while (!checkpoints.empty() && checkpoints.back().position > std::min(live, p)) checkpoints.pop_back();
        sequence.assign(tokens.begin(), tokens.begin() + p);
        sequence_hash.assign(hashes.begin(), hashes.begin() + p);
        rope_table = std::move(rope);
        for (auto & s : states) if (s.attention) s.attention->resize(p);
        checkpoints.push_back({p, snapshot[0], size_t(match.snapshot.captured), match.snapshot.mtp_next, -1, false, match.snapshot.role,
                               match.snapshot.anchor_position});
        restore_checkpoint(&checkpoints.back());
        trim_checkpoints();
        ++stats.cache_store_restores;
        stats.cache_store_restored_tokens += uint64_t(p - floor);
        stats.cache_store_restore_ms += elapsed(start);
        return true;
    }
    void commit_hashes(int n) {
        if (pending_hash.size() == size_t(n)) sequence_hash.insert(sequence_hash.end(), pending_hash.begin(), pending_hash.end());
        else sequence_hash.insert(sequence_hash.end(), size_t(n), 0);
        pending_hash.clear();
    }
    // An image of a prompt: absolute placeholder range, merged grid and hash.
    struct SpanInfo { int offset = 0, count = 0, grid_w = 0, grid_h = 0; uint64_t hash = 0; const ImageSpan * span = nullptr; };
    static uint64_t embedding_hash(const ImageEmbedding & e) {
        Image bytes;
        bytes.width = e.grid_width; bytes.height = e.grid_height;
        bytes.rgb.resize(e.values.size() * sizeof(float));
        std::memcpy(bytes.rgb.data(), e.values.data(), bytes.rgb.size());
        return bytes.hash();
    }
    // `tokens` occupy sequence indices [base, base + size); offsets are relative to it.
    std::vector<SpanInfo> describe(const std::vector<int32_t> & tokens, const std::vector<ImageSpan> & images, int base) const {
        std::vector<SpanInfo> spans;
        for (const auto & s : images) {
            SpanInfo info;
            info.span = &s;
            if (s.embedding) {
                info.grid_w = s.embedding->grid_width; info.grid_h = s.embedding->grid_height;
                if (info.grid_w < 1 || info.grid_h < 1 || s.embedding->values.size() != size_t(info.grid_w) * info.grid_h * c.hidden)
                    throw std::invalid_argument("Image embedding must hold grid_width * grid_height rows of the model's hidden size");
                info.hash = s.embedding->hash ? s.embedding->hash : embedding_hash(*s.embedding);
            } else if (s.image) {
                if (!vision) throw std::logic_error("Image input requires Options::vision_model");
                const auto size = vision->resized(s.image->width, s.image->height);
                info.grid_w = size[0] / vision->config().factor(); info.grid_h = size[1] / vision->config().factor();
                info.hash = s.image->hash();
            } else throw std::invalid_argument("An image span needs an image or an embedding");
            info.count = info.grid_w * info.grid_h;
            if (s.offset < 0 || size_t(s.offset) + size_t(info.count) > tokens.size())
                throw std::out_of_range("Image placeholders extend past the prompt (" + std::to_string(info.count) + " tokens at offset " +
                                        std::to_string(s.offset) + ")");
            if (c.image_token >= 0)
                for (int j = 0; j < info.count; ++j)
                    if (tokens[size_t(s.offset + j)] != c.image_token)
                        throw std::invalid_argument("Image positions must hold the image placeholder token " + std::to_string(c.image_token));
            info.offset = base + s.offset;
            spans.push_back(info);
        }
        std::sort(spans.begin(), spans.end(), [](const SpanInfo & a, const SpanInfo & b) { return a.offset < b.offset; });
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].offset < spans[i - 1].offset + spans[i - 1].count) throw std::invalid_argument("Image spans overlap");
        return spans;
    }
    std::shared_ptr<const ImageEmbedding> embedding_for(const SpanInfo & s) {
        if (s.span->embedding) return s.span->embedding;
        for (const auto & e : recent_images)
            if (e->hash == s.hash && e->grid_width == s.grid_w && e->grid_height == s.grid_h) return e;
        auto e = std::make_shared<const ImageEmbedding>(vision->encode(*s.span->image, stats, profiler));
        recent_images.push_back(e);
        while (recent_images.size() > 8) recent_images.pop_front();
        return e;
    }
    // Prefills `tokens` at the current position. Image rows replace token
    // embeddings and take grid positions; images starting before the current
    // position (a prompt-cache restore inside an image) continue from the
    // rotary base recorded for their first token.
    std::vector<Step> prefill_spans(const std::vector<int32_t> & tokens, const std::vector<SpanInfo> & spans, bool capture) {
        if (failed) throw std::runtime_error("Previous execution failed; call reset() before prefill");
        if (tokens.size() > size_t(c.context - position)) throw std::out_of_range("Prompt exceeds context capacity");
        for (auto token : tokens) if (token < 0 || token >= c.vocab) throw std::out_of_range("Prompt token outside vocabulary");
        const int start = position, n = int(tokens.size());
        const bool any = std::any_of(spans.begin(), spans.end(), [&](const SpanInfo & s) { return s.offset + s.count > start && s.offset < start + n; });
        if (!any) return prefill(tokens, capture);
        if (int(rope_table.size()) != position) throw std::logic_error("MRoPE positions are inconsistent with the sequence");
        std::vector<std::array<int32_t, 4>> entries(static_cast<size_t>(n));
        std::vector<uint64_t> hashes(size_t(n), 0);
        std::vector<const float *> rows(size_t(n), nullptr);
        std::vector<std::shared_ptr<const ImageEmbedding>> embeddings(spans.size());
        std::vector<int> bases(spans.size(), 0);
        int next = rope_entry(start)[0];
        size_t si = 0;
        for (int i = 0; i < n; ++i) {
            const int index = start + i;
            while (si < spans.size() && spans[si].offset + spans[si].count <= index) ++si;
            if (si < spans.size() && spans[si].offset <= index) {
                const auto & s = spans[si];
                if (!embeddings[si]) {
                    embeddings[si] = embedding_for(s);
                    if (embeddings[si]->tokens() != s.count || embeddings[si]->values.size() != size_t(s.count) * c.hidden)
                        throw std::logic_error("Vision tower output does not match the image's placeholder count");
                    bases[si] = s.offset < start ? rope_table[size_t(s.offset)][0] : next;
                }
                const int j = index - s.offset, base = bases[si];
                entries[size_t(i)] = {base, base + j / s.grid_w, base + j % s.grid_w, base + std::max(s.grid_w, s.grid_h)};
                rows[size_t(i)] = embeddings[si]->values.data() + size_t(j) * c.hidden;
                hashes[size_t(i)] = s.hash;
                next = entries[size_t(i)][3];
            } else {
                entries[size_t(i)] = {next, next, next, next + 1};
                ++next;
            }
        }
        rope_table.insert(rope_table.end(), entries.begin(), entries.end());
        injected = std::move(rows);
        pending_hash = std::move(hashes);
        try {
            auto result = prefill(tokens, capture);
            injected.clear(); pending_hash.clear();
            return result;
        } catch (...) {
            injected.clear(); pending_hash.clear();
            if (!failed) rope_table.resize(size_t(position));
            throw;
        }
    }
    std::vector<Step> prefill_images(const std::vector<int32_t> & tokens, const std::vector<ImageSpan> & images, bool capture) {
        if (failed) throw std::runtime_error("Previous execution failed; call reset() before prefill");
        return prefill_spans(tokens, describe(tokens, images, position), capture);
    }
    std::vector<Step> prefill_cached(const std::vector<int32_t> & tokens, const std::vector<ImageSpan> & images, bool capture,
                                     const std::vector<int> & pins = {}, bool reuse = true) {
        if (failed) throw std::runtime_error("Previous execution failed; call reset() before prefill");
        if (tokens.empty()) throw std::invalid_argument("Empty prompt");
        if (tokens.size() > size_t(c.context)) throw std::out_of_range("Prompt exceeds context capacity");
        for (auto token : tokens) if (token < 0 || token >= c.vocab) throw std::out_of_range("Prompt token outside vocabulary");
        const auto spans = describe(tokens, images, 0);
        std::vector<uint64_t> hashes(tokens.size(), 0);
        for (const auto & s : spans) std::fill(hashes.begin() + s.offset, hashes.begin() + s.offset + s.count, s.hash);
        // A position matches when its token and its image content both match.
        size_t common = 0;
        while (reuse && common < sequence.size() && common < tokens.size() && sequence[common] == tokens[common] &&
               sequence_hash[common] == hashes[common]) ++common;
        // The prompt either extends the sequence or rolls it back to a snapshot.
        const bool extends = common == sequence.size();
        const Checkpoint * checkpoint = nullptr;
        if (!extends) for (const auto & candidate : checkpoints) if (size_t(candidate.position) <= common) checkpoint = &candidate;
        bool restored = false;
        int branch = 0;
        if (store) try {
            const auto prefix = prefix_chain(tokens, hashes, tokens.size());
            const uint64_t stamp = store->tick();
            const int floor = extends ? position : checkpoint ? checkpoint->position : 0;
            // The match is pinned first: saving the replaced sequence may evict.
            std::optional<StoreMatch> match;
            if (reuse) match = store->find({prefix, tokens, hashes, int(common), floor}, stamp);
            struct Release {
                CacheStore & store; const std::optional<StoreMatch> & match;
                ~Release() { if (match) store.release(*match); }
            } release{*store, match};
            // A prompt that does not even keep the previous prompt belongs to
            // another sequence: the replaced one is saved up to its last reply.
            const bool replaces = !extends && int(common) < last_prompt_end;
            if (!extends) save_sequence(int(common), replaces);
            if (match) restored = restore_stored(*match, tokens, hashes, int(common), floor);
            if (!restored && checkpoint) store->used({StoreKind::Snapshot, checkpoint->position, prefix[size_t(checkpoint->position)]}, stamp);
            if (reuse && options.cache_store.branch_tokens > 0) {
                // Where this prompt parts from the sequence it replaces, or from a stored one.
                int parting = replaces ? int(common) : 0;
                for (int end = store_chunk; size_t(end) <= tokens.size() && store->contains({StoreKind::Chunk, end, prefix[size_t(end)]}); end += store_chunk)
                    parting = std::max(parting, end);
                const int resume = restored || extends ? position : checkpoint ? checkpoint->position : 0;
                if (parting - resume >= options.cache_store.branch_tokens && size_t(parting) < tokens.size()) branch = parting;
            }
        } catch (...) { failed = true; throw; }
        if (!restored && !extends) try { restore_checkpoint(checkpoint); } catch (...) { failed = true; throw; }
        last_prompt_end = int(tokens.size());
        stats.prompt_cache_reused_tokens += uint64_t(position);
        std::vector<int> stops;
        for (const int p : pins) if (p > 0 && size_t(p) <= tokens.size()) stops.push_back(p);
        std::sort(stops.begin(), stops.end());
        stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
        // Snapshots that already exist inside the reused prefix are pinned as they are.
        for (auto & checkpoint : checkpoints)
            if (checkpoint.position <= position && std::binary_search(stops.begin(), stops.end(), checkpoint.position))
                checkpoint.pinned = true;
        update_checkpoint_bytes();
        const bool pin_end = std::binary_search(stops.begin(), stops.end(), int(tokens.size()));
        // The state (and logits) of the whole prompt is already resident.
        if (size_t(position) == tokens.size()) {
            if (pin_end) try { save_checkpoint(true); } catch (...) { failed = true; throw; }
            return {};
        }
        std::vector<Step> result;
        // The parting point is a stop like the pins, with an unpinned snapshot.
        std::vector<int> breaks = stops;
        if (branch && !std::binary_search(stops.begin(), stops.end(), branch)) breaks.insert(std::upper_bound(breaks.begin(), breaks.end(), branch), branch);
        for (const int stop : breaks) {
            if (stop <= position || size_t(stop) >= tokens.size()) continue;
            auto steps = prefill_spans({tokens.begin() + position, tokens.begin() + stop}, spans, capture);
            result.insert(result.end(), std::make_move_iterator(steps.begin()), std::make_move_iterator(steps.end()));
            try { save_checkpoint(std::binary_search(stops.begin(), stops.end(), stop), SnapshotRole::Break); } catch (...) { failed = true; throw; }
        }
        auto steps = prefill_spans({tokens.begin() + position, tokens.end()}, spans, capture);
        result.insert(result.end(), std::make_move_iterator(steps.begin()), std::make_move_iterator(steps.end()));
        try { save_checkpoint(pin_end); } catch (...) { failed = true; throw; }
        return result;
    }
    std::vector<TensorPlacement> tensor_placements() const {
        std::vector<TensorPlacement> out;
        const std::string device = ggml_backend_name(backend.get());
        const auto shape = [](const ggml_tensor * t) {
            std::vector<int64_t> s;
            for (int i = 0; i < ggml_n_dims(t); ++i) s.push_back(t->ne[i]);
            return s;
        };
        for (const auto & g : model.groups)
            for (const auto * t : g.tensors) {
                TensorPlacement p;
                p.name = ggml_get_name(t);
                p.component = g.layer == c.layers && g.part != WeightPart::Head ? "mtp" : "text";
                p.role = "weight"; p.group = g.name; p.type = ggml_type_name(t->type); p.shape = shape(t);
                p.bytes = ggml_nbytes(t); p.resident = t->buffer != nullptr;
                p.memory = t->buffer ? ggml_backend_buffer_name(t->buffer) : "";
                p.compute = device;
                out.push_back(std::move(p));
            }
        const std::string state_memory = ggml_backend_buffer_name(state_buffer.get());
        const auto state = [&](std::string name, const char * role, std::string group, const ggml_tensor * t, const std::string & component = "text") {
            if (!t) return;
            TensorPlacement p;
            p.name = std::move(name); p.component = component; p.role = role; p.group = std::move(group);
            p.type = ggml_type_name(t->type); p.shape = shape(t); p.bytes = ggml_nbytes(t); p.resident = true;
            p.memory = state_memory; p.compute = device;
            out.push_back(std::move(p));
        };
        state("hidden", "state", "sequence", hidden);
        state("logits", "state", "sequence", last_logits);
        for (int l = 0; l < c.layers; ++l) {
            const auto & s = states[size_t(l)];
            const auto p = "blk." + std::to_string(l) + ".";
            state(p + "gdn.conv_state", "state", p + "attention", s.conv);
            state(p + "gdn.recurrent_state", "state", p + "attention", s.recurrent);
            state(p + "ple.conv_state", "state", p + "ple", s.ple_conv);
            state(p + "qsa.raw_index", "state", p + "attention", s.raw_index);
            state(p + "qsa.index_cache", "state", p + "attention", s.index_cache);
            state(p + "attn.gate", "state", p + "attention", s.gate);
            state(p + "attn.inject", "state", p + "attention", s.inject);
            state(p + "kv_cache.k", "kv_cache", p + "attention", s.device_keys);
            state(p + "kv_cache.v", "kv_cache", p + "attention", s.device_values);
            if (s.attention) {
                // Host K/V rows; QK, softmax and V run on CPU worker threads.
                TensorPlacement t;
                t.name = p + "kv_cache"; t.component = "text"; t.role = "kv_cache"; t.group = p + "attention";
                t.type = ggml_type_name(s.attention->type());
                t.shape = {c.head_dim, c.context, c.kv_heads, 2};
                t.bytes = s.attention->bytes(); t.resident = true; t.memory = "CPU"; t.compute = "CPU";
                out.push_back(std::move(t));
            }
        }
        state("mtp.kv_cache.k", "kv_cache", "mtp.attention", mtp_state.device_keys, "mtp");
        state("mtp.kv_cache.v", "kv_cache", "mtp.attention", mtp_state.device_values, "mtp");
        state("mtp.backlog", "state", "mtp.attention", mtp_backlog, "mtp");
        if (drafter) drafter->placements(out);
        if (vision) vision->placements(out);
        return out;
    }
    void reset() {
        decode_graph.reset();
        hybrid.clear();
        model.wait_all();
        for (size_t id=0; id<model.groups.size(); ++id) model.load(int(id));
        ggml_backend_synchronize(backend.get());
        ggml_backend_buffer_clear(state_buffer.get(), 0);
        for (auto & s : states) {
            if (s.attention) s.attention->reset();
            s.device_kv_size = 0;
        }
        mtp_state.device_kv_size = 0; mtp_next = 0; mtp_drafted_for = -1;
        if (drafter) drafter->reset();
        if (kv_token_ids) {
            std::vector<int32_t> ids(c.context); std::iota(ids.begin(), ids.end(), 0);
            ggml_backend_tensor_set(kv_token_ids, ids.data(), 0, ids.size()*sizeof(int32_t));
        }
        refresh_derived_weights();
        previous_tokens.clear();
        sequence.clear();
        sequence_hash.clear(); pending_hash.clear();
        rope_table.clear();
        injected.clear(); injected_row = nullptr;
        checkpoints.clear();
        last_prompt_end = 0;
        captured_logits.clear();
        sampler->reset();
        position = 0;
        failed = false;
        stats = {};
        stats.gpu_kv_bytes = gpu_kv_bytes;
        profiler.clear();
    }
};

Engine::Engine(const std::string & path, Options options) : impl_(std::make_unique<Impl>(path, std::move(options))) {}
Engine::~Engine() = default;
Step Engine::decode(int32_t token, bool capture_logits) { return impl_->decode(token, capture_logits); }
int32_t Engine::sample() { return impl_->sample(); }
void Engine::set_sampling(const SamplingConfig & sampling) { impl_->sampler->configure(sampling, impl_->sequence); }
std::vector<float> Engine::logits() { return impl_->logits(); }
std::string Engine::sampling_backend_name() const { return impl_->sampler->backend_name(); }
std::vector<Step> Engine::prefill(const std::vector<int32_t> & tokens, bool capture_logits) {
    return impl_->prefill(tokens, capture_logits);
}
std::vector<Step> Engine::prefill_cached(const std::vector<int32_t> & tokens, bool capture_logits) {
    return impl_->prefill_cached(tokens, {}, capture_logits);
}
std::vector<Step> Engine::prefill(const std::vector<int32_t> & tokens, const std::vector<ImageSpan> & images, bool capture_logits) {
    return impl_->prefill_images(tokens, images, capture_logits);
}
std::vector<Step> Engine::prefill_cached(const std::vector<int32_t> & tokens, const std::vector<ImageSpan> & images,
                                         bool capture_logits) {
    return impl_->prefill_cached(tokens, images, capture_logits);
}
std::vector<Step> Engine::prefill_cached(const std::vector<int32_t> & tokens, const std::vector<ImageSpan> & images,
                                         bool capture_logits, const std::vector<int> & pin_positions) {
    return impl_->prefill_cached(tokens, images, capture_logits, pin_positions);
}
std::vector<Step> Engine::prefill_cached(const std::vector<int32_t> & tokens, const std::vector<ImageSpan> & images,
                                         bool capture_logits, const std::vector<int> & pin_positions, bool reuse) {
    return impl_->prefill_cached(tokens, images, capture_logits, pin_positions, reuse);
}
bool Engine::cache_sync(const std::function<bool()> & interrupt) { return impl_->sync_store(interrupt); }
void Engine::cache_flush() { impl_->flush_store(); }
void Engine::cache_clear() { if (impl_->store) impl_->store->clear(); }
CacheStoreInfo Engine::cache_store() const {
    CacheStoreInfo out;
    if (!impl_->store) return out;
    const auto info = impl_->store->info();
    const auto & o = impl_->options.cache_store;
    out.enabled = true;
    out.ram_bytes = info.ram_bytes; out.ram_limit = o.ram_bytes; out.disk_bytes = info.disk_bytes; out.disk_limit = o.disk_bytes;
    out.chunks = info.chunks; out.snapshots = info.snapshots; out.tokens = info.tokens;
    out.written_bytes = info.written_bytes; out.read_bytes = info.read_bytes;
    out.dropped = info.dropped; out.dropped_bytes = info.dropped_bytes;
    out.chunk_tokens = impl_->store_chunk;
    out.error = info.error;
    return out;
}
void Engine::keep_checkpoints(const std::vector<int> & positions) { impl_->keep_checkpoints(positions); }
std::vector<std::pair<int, bool>> Engine::checkpoints() const {
    std::vector<std::pair<int, bool>> out;
    for (const auto & checkpoint : impl_->checkpoints) out.emplace_back(checkpoint.position, checkpoint.pinned);
    return out;
}
bool Engine::has_vision() const { return impl_->vision != nullptr; }
VisionInfo Engine::vision_info() const { return impl_->vision ? impl_->vision->info() : VisionInfo{}; }
int Engine::image_tokens(int width, int height) const {
    if (!impl_->vision) throw std::logic_error("Image input requires Options::vision_model");
    return impl_->vision->tokens(width, height);
}
ImageEmbedding Engine::encode_image(const Image & image) {
    if (!impl_->vision) throw std::logic_error("Image input requires Options::vision_model");
    return impl_->vision->encode(image, impl_->stats, impl_->profiler);
}
std::vector<TensorPlacement> Engine::tensor_placements() const { return impl_->tensor_placements(); }
const std::vector<int32_t> & Engine::tokens() const { return impl_->sequence; }
std::vector<int32_t> Engine::verify(int32_t token, const std::vector<int32_t> & drafts) { return impl_->verify(token, drafts); }
std::vector<int32_t> Engine::draft(int32_t token, int count) { return impl_->draft(token, count); }
bool Engine::has_drafter() const { return impl_->drafter != nullptr; }
DrafterInfo Engine::drafter_info() const { return impl_->drafter ? impl_->drafter->info() : DrafterInfo{}; }
void Engine::reset() { impl_->reset(); }
const Config & Engine::config() const { return impl_->c; }
const Statistics & Engine::statistics() const { return impl_->stats; }
const ModelInfo & Engine::model_info() const { return impl_->model.info; }
std::string Engine::backend_name() const { return ggml_backend_name(impl_->backend.get()); }
std::string Engine::backend_description() const {
    return ggml_backend_dev_description(ggml_backend_get_device(impl_->backend.get()));
}
void Engine::set_profile(ProfileMode mode) { impl_->profiler.mode = mode; impl_->profiler.clear(); }
const std::vector<ProfileEvent> & Engine::profile_events() const { return impl_->profiler.events; }
uint64_t Engine::profile_dropped_events() const { return impl_->profiler.dropped; }
} // namespace tidal
