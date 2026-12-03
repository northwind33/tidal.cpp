#pragma once
#include "residency.hpp"
#include "profiler.hpp"
#include <functional>
#include <limits>

namespace tidal {
// Only pre-compute allocation failures are retryable. Execution errors must
// never replay a range that may already have updated recurrent state or KV.
class PrefillAllocationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
// The execution order is controlled by the prefill driver. This allocator only
// chooses weight victims and overlaps an optional future upload with compute.
class PrefillMemory {
    Model & model_;
    ggml_backend_t backend_;
    Statistics & stats_;
    Profiler & profiler_;
    uint64_t limit_, reserve_, workspace_ = 0;
    int layer_ = -1;
    std::vector<int> protected_;
    bool device_;
    ggml_backend_buffer_type_t graph_buft_ = nullptr;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> graph_alloc_{nullptr, ggml_gallocr_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> graph_probe_{nullptr, ggml_gallocr_free};
    uint64_t graph_reserved_bytes_ = 0;
    bool graph_in_use_ = false;
    uint64_t available() const;
    bool make_room(uint64_t bytes, bool required);
    void upload(int id, bool asynchronous, const char * phase);
public:
    // Called before evicting weights so completed KV copies can relinquish space.
    std::function<void()> reclaim_completed;
    std::function<void()> wait_transfers;
    PrefillMemory(Model &, ggml_backend_t, Statistics &, Profiler &, const Options &);
    ~PrefillMemory();
    void protect(int layer, std::vector<int> groups);
    void acquire(uint64_t bytes);
    void release(uint64_t bytes);
    // Reuses one compute allocator across prefill chunks; throws PrefillAllocationError
    // if the graph cannot fit even after reclaiming idle workspace and evictable weights.
    ggml_gallocr * alloc_graph(ggml_backend_t backend, ggml_cgraph * graph);
    void end_graph();
    void release_graph();
    void prefetch(std::vector<int> groups);
    void restore();
    int initial_chunk(int tokens, uint64_t bytes_per_token, int requested) const;
    uint64_t workspace_bytes() const { return workspace_; }
};
} // namespace tidal
