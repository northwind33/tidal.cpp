#pragma once
#include "internal.hpp"

namespace tidal {
// Execution backends by Options::backend name: "cpu", plus the GPU backends
// compiled in ("cuda" with TIDAL_CUDA, "vulkan" with TIDAL_VULKAN). Nothing
// here substitutes one backend for another.
bool gpu_backend(const std::string & name);
// GPU backends of this build, e.g. "cuda, vulkan"; empty for a CPU-only build.
std::string compiled_gpu_backends();
// The GPU backend of a request that names none (GPU vision placement beside a
// CPU text model): CUDA when compiled, else Vulkan, else empty.
std::string default_gpu_backend();
// Throws when the backend is unknown, not compiled or the device is absent.
Backend init_backend(const std::string & name, int device, int threads);
// Another instance on the device of `backend`, so transfers on a second thread
// can overlap its compute.
Backend init_transfer_backend(ggml_backend_t backend);
// Pinned host memory of the backend's device; pageable memory for the CPU.
ggml_backend_buffer_type_t host_buffer_type(ggml_backend_t backend);
} // namespace tidal
