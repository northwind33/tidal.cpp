#pragma once
#include "tidal/tidal.hpp"
#include <string>

// Options of an engine test on `backend` (cpu, cuda or vulkan). Vulkan has no
// device sampler, so its engines sample on the CPU.
inline tidal::Options test_options(const std::string & backend, int threads = 2) {
    tidal::Options options{backend, 0, threads};
    if (backend == "vulkan") options.sampling.backend = tidal::SamplingBackend::CPU;
    return options;
}
// Whether a profile event's ggml backend name belongs to `backend`.
inline bool on_backend(const std::string & event_backend, const std::string & backend) {
    return event_backend.rfind(backend == "vulkan" ? "Vulkan" : backend == "cuda" ? "CUDA" : "CPU", 0) == 0;
}
// Relative logit tolerance between batched and single-token execution on one
// GPU backend. Vulkan multiplies FP16 operands in batches wider than eight
// columns (BF16 activations for BF16 weights); CUDA keeps F32 activations.
inline float batch_tolerance(const std::string & backend) { return backend == "vulkan" ? .012f : .004f; }
