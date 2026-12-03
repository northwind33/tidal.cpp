#include "kv_export.hpp"
#include "device.hpp"
#include "ggml-cpu.h"
#include <algorithm>

namespace tidal {
KVExporter::KVExporter(ggml_backend_t backend, Statistics & stats, Profiler & profiler)
    : host_type_(nullptr), stats_(stats), profiler_(profiler) {
    if (ggml_backend_is_cpu(backend)) throw std::runtime_error("GPU KV export requires a GPU backend");
    transfer_ = init_transfer_backend(backend);
    host_type_ = host_buffer_type(backend);
    if (!transfer_ || !host_type_) throw std::runtime_error("Cannot create the KV export stream or its pinned host memory");
}
KVExporter::~KVExporter() {
    // A failure must not destroy a source buffer while its transfer is in flight.
    for (auto & p : pending_) if (p.work.valid()) p.work.wait();
}
void KVExporter::finish_front() {
    auto item = std::move(pending_.front());
    pending_.pop_front();
    const double ms = item.work.get();
    stats_.transfer_ms += ms;
    if (item.staging && staging_pool_.size() < 2)
        staging_pool_.emplace_back(item.staging_bytes, std::move(item.staging));
}
void KVExporter::reap() {
    while (!pending_.empty() && pending_.front().work.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        finish_front();
}
void KVExporter::finish() { while (!pending_.empty()) finish_front(); }
void KVExporter::enqueue(std::shared_ptr<void> owner, ggml_tensor * keys, ggml_tensor * values,
                         SparseAttention & destination, int start, int count, int layer) {
    if (count <= 0 || start != destination.size() || keys->type != destination.type() || values->type != destination.type() ||
        !ggml_is_contiguous(keys) || !ggml_is_contiguous(values) || !ggml_are_same_shape(keys, values) ||
        keys->ne[1] < start + count || keys->ne[2] != 1 || keys->ne[3] != 1)
        throw std::invalid_argument("Invalid contiguous 16-bit KV export range");
    reap();
    // Bound both pinned memory and outstanding source buffers. Attention and FFN
    // can still overlap the current layer's transfer on a separate stream.
    if (pending_.size() >= 2) finish_front();
    const size_t row_bytes = size_t(keys->ne[0]) * sizeof(uint16_t);
    const int chunk_rows = int(std::min<size_t>(size_t(count), std::max<size_t>(1, (32ull * 1024 * 1024) / row_bytes)));
    const size_t half_bytes = size_t(chunk_rows) * row_bytes;
    const size_t needed_bytes = 2 * half_bytes;
    Pending item;
    item.source_owner = std::move(owner);
    for (auto it = staging_pool_.begin(); it != staging_pool_.end(); ++it) {
        if (it->first >= needed_bytes) {
            item.staging_bytes = it->first;
            item.staging = std::move(it->second);
            staging_pool_.erase(it);
            break;
        }
    }
    if (!item.staging) {
        if (!staging_pool_.empty()) staging_pool_.pop_back();
        item.staging.reset(ggml_backend_buft_alloc_buffer(host_type_, needed_bytes));
        item.staging_bytes = needed_bytes;
    }
    if (!item.staging || ggml_backend_buffer_get_type(item.staging.get()) != host_type_)
        throw std::runtime_error("Pinned host memory is required for asynchronous KV export");
    auto * host = static_cast<char *>(ggml_backend_buffer_get_base(item.staging.get()));
    ProfileScope enqueue(&profiler_, "host", "kv_export_enqueue", "prefill.kv", start, layer, "CPU");
    item.work = std::async(std::launch::async, [this, keys, values, &destination, start, count, layer, host, row_bytes, chunk_rows, half_bytes] {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        double transfer_ms = 0;
        try {
            for (int offset = 0; offset < count; offset += chunk_rows) {
                const int rows = std::min(chunk_rows, count - offset);
                const size_t bytes = size_t(rows) * row_bytes, source_offset = size_t(start + offset) * row_bytes;
                ProfileScope copy(&profiler_, "transfer", "D2H_async", "prefill.kv", start + offset, layer, ggml_backend_name(transfer_.get()));
                copy.event.bytes = 2 * bytes;
                const auto tick = std::chrono::steady_clock::now();
                ggml_backend_tensor_get_async(transfer_.get(), keys, host, source_offset, bytes);
                ggml_backend_tensor_get_async(transfer_.get(), values, host + half_bytes, source_offset, bytes);
                ggml_backend_synchronize(transfer_.get());
                transfer_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tick).count();
                copy.finish();
                ProfileScope commit(&profiler_, "host", "kv_commit_bf16", "prefill.kv", start + offset, layer, "CPU");
                try {
                    destination.append_raw(reinterpret_cast<const uint16_t *>(host),
                                           reinterpret_cast<const uint16_t *>(host + half_bytes), rows);
                } catch (const std::overflow_error & error) {
                    throw std::overflow_error(std::string(error.what()) + " in layer " + std::to_string(layer) +
                        " during prefill; use --cpu-kv-precision bf16 for this model");
                }
            }
        } catch (...) { ggml_backend_synchronize(transfer_.get()); throw; }
        return transfer_ms;
    });
    pending_.push_back(std::move(item));
    stats_.device_to_host_bytes += 2 * size_t(count) * row_bytes;
    stats_.prefill_kv_to_host_bytes += 2 * size_t(count) * row_bytes;
}
} // namespace tidal
