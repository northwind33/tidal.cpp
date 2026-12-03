#include "device.hpp"
#include "ggml-cpu.h"
#ifdef TIDAL_CUDA
#include "ggml-cuda.h"
#endif
#ifdef TIDAL_VULKAN
#include "ggml-vulkan.h"
#endif

namespace tidal {
bool gpu_backend(const std::string & name) { return name == "cuda" || name == "vulkan"; }

std::string compiled_gpu_backends() {
    std::string names;
#ifdef TIDAL_CUDA
    names += "cuda";
#endif
#ifdef TIDAL_VULKAN
    names += names.empty() ? "vulkan" : ", vulkan";
#endif
    return names;
}

std::string default_gpu_backend() {
#if defined(TIDAL_CUDA)
    return "cuda";
#elif defined(TIDAL_VULKAN)
    return "vulkan";
#else
    return "";
#endif
}

Backend init_backend(const std::string & name, int device, int threads) {
    if (device < 0) throw std::invalid_argument("Negative device index");
    ggml_backend_t raw = nullptr;
    if (name == "cpu") {
        raw = ggml_backend_cpu_init();
        if (raw) ggml_backend_cpu_set_n_threads(raw, threads);
    } else if (name == "cuda") {
#ifdef TIDAL_CUDA
        if (device >= ggml_backend_cuda_get_device_count())
            throw std::runtime_error("Requested CUDA device is unavailable; no CPU fallback");
        raw = ggml_backend_cuda_init(device);
#else
        throw std::runtime_error("CUDA was not compiled: rebuild with -DTIDAL_CUDA=ON, or explicitly use --backend cpu for reference testing");
#endif
    } else if (name == "vulkan") {
#ifdef TIDAL_VULKAN
        int count = 0;
        try {
            count = ggml_backend_vk_get_device_count();
        } catch (const std::exception & error) {
            // Without a driver, instance creation throws (e.g. ErrorIncompatibleDriver).
            throw std::runtime_error(std::string("Vulkan is unavailable (") + error.what() +
                                     "); check the Vulkan loader and driver ICD; no CPU fallback");
        }
        if (device >= count)
            throw std::runtime_error("Requested Vulkan device is unavailable (check the Vulkan loader and driver ICD); no CPU fallback");
        raw = ggml_backend_vk_init(size_t(device));
#else
        throw std::runtime_error("Vulkan was not compiled: rebuild with -DTIDAL_VULKAN=ON, or explicitly use --backend cpu for reference testing");
#endif
    } else {
        throw std::invalid_argument("Backend must be cuda, vulkan or cpu");
    }
    if (!raw) throw std::runtime_error("Failed to initialize " + name + "; no CPU fallback");
    return Backend(raw, ggml_backend_free);
}

Backend init_transfer_backend(ggml_backend_t backend) {
    return Backend(ggml_backend_dev_init(ggml_backend_get_device(backend), nullptr), ggml_backend_free);
}

ggml_backend_buffer_type_t host_buffer_type(ggml_backend_t backend) {
    if (ggml_backend_is_cpu(backend)) return ggml_backend_cpu_buffer_type();
    return ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
}
} // namespace tidal
