# Vulkan backend

`--backend vulkan` runs the GPU part of tidal through ggml's Vulkan backend. It
uses the same execution model as `--backend cuda`: by default the KV cache and
attention stay in CPU RAM while every other operation runs on the GPU, prompts
run as hybrid batches or layer-major GPU prefill, and `--kv-placement gpu` keeps
KV and attention on the GPU. Speculative verification, MTP drafting, the vision
tower, weight eviction/reload during prefill and the prompt cache work unchanged.
As with CUDA, an operation the device cannot run is an error; nothing falls back
to the CPU.

## Build

Requirements: the Vulkan headers and loader, `glslc` and SPIRV-Headers (on
Ubuntu 24.04: `libvulkan-dev glslc spirv-headers`). ggml compiles its compute
shaders with `glslc` during the build.

```sh
cmake -S . -B build-vulkan -DCMAKE_BUILD_TYPE=Release -DTIDAL_VULKAN=ON
cmake --build build-vulkan -j

# Or the presets: Vulkan only, or both GPU backends in one build.
cmake --preset dev-vulkan && cmake --build --preset dev-vulkan
cmake --preset dev-cuda-vulkan && cmake --build --preset dev-cuda-vulkan
```

The configure step reports which shader extensions `glslc` supports
(`GL_KHR_cooperative_matrix`, `GL_NV_cooperative_matrix2`, `GL_EXT_bfloat16`,
`GL_EXT_integer_dot_product`, ...). ggml only uses a device feature when both the
driver and the shader compiler support it; a recent Vulkan SDK `glslc` enables
more variants than a distribution package. Without the integer-dot shaders,
quantized weights are dequantized for matrix products instead of multiplying
quantized activations.

`TIDAL_CUDA` and `TIDAL_VULKAN` may be combined: `--backend` chooses one per run.

## Run

```sh
build-vulkan/bin/tidal-cli --model models/tiny-q4.gguf --backend vulkan \
  --tokens 1,7,23,9,42,5,6,2,77,13,84,11,90 --steps 8
build-vulkan/bin/tidal-server --model MODEL.gguf --backend vulkan --device 0
```

`--device N` selects the Nth Vulkan device that ggml enumerates (`vulkaninfo
--summary` lists them). The first run of a model compiles the shader pipelines it
uses; drivers cache them, so later runs start faster.

## Differences from CUDA

**Sampling.** There is no Vulkan device sampler. `tidal-cli`, `tidal-bench`,
`tidal-vision` and `tidal-server` default to the CPU sampler with `--backend
vulkan`, which reads the F32 vocabulary back for every draw. Library callers set
`SamplingConfig::backend = SamplingBackend::CPU`; requesting the device sampler on
Vulkan fails with an explicit error.

**Matrix precision.** Matrix products of at most eight columns (decoding,
verification of up to seven drafts) multiply the stored weights by F32
activations, like CUDA. Wider products (hybrid batches and layer-major prefill)
round both operands to FP16, or only the activations to BF16 for BF16 weights,
and accumulate in F32; the shaders stage their tiles in FP16, and a request for
F32 operands is not supported. Expert matrix-vector products with BF16 weights
round activations to BF16. Batched and single-token logits therefore differ more
than on CUDA: the tests allow a relative error of 0.012 between them instead of
0.004, and the NumPy oracle (`tests/reference.py`, `vulkan_matmul`) models this
rounding.

**QSA block selection.** For the same reason, batched index scores carry FP16
rounding, and a near-tie at the top-k budget boundary may rank differently in a
batched prefill than in a single-token pass, as already observed between CUDA
prefill and decode at real-model scale. The selected block count and causality
are unchanged. `tidal-gpu-kv-test` allows such boundary differences on at most 1%
of the compared positions with Vulkan and none with CUDA.

**Sparse attention mask.** ggml's Vulkan backend has no fused `TOP_K_MASK`. The
engine builds the same mask from `FILL`, `SET_ROWS`, `REPEAT`, `CONCAT` and `ADD`
when the backend lacks the fused operator.

**RoPE positions.** The Vulkan RoPE kernel ignores the offset of a position view
that is not aligned to the storage-buffer alignment. Reusable decode segments
therefore keep the MRoPE position of a QSA block in a separate input tensor
instead of a view into the per-token scalars.

## Validation

Every numerical suite accepts `--backend vulkan`; with `TIDAL_VULKAN` they are
registered as ctest cases labeled `vulkan`:

```sh
ctest --preset dev-vulkan -L vulkan       # Vulkan runtime checks only
ctest --preset dev-vulkan -LE vulkan      # everything that needs no Vulkan device
python3 tests/test_reference.py --bin-dir build/dev-vulkan/bin --backend vulkan
python3 tests/test_gpu_kv.py --bin-dir build/dev-vulkan/bin --backend vulkan
python3 tests/test_qwen35_real.py --bin-dir build/dev-vulkan/bin \
  --model-dir models/qwen35 --backend vulkan
```

If `vulkaninfo --summary` finds no device inside a container, see
[the dev container guide](devcontainer.md#vulkan-in-the-container).
