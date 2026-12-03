cmake_minimum_required(VERSION 3.24)
project(tidal VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
option(TIDAL_CUDA "Build the strict CUDA execution path" OFF)
option(TIDAL_VULKAN "Build the strict Vulkan execution path" OFF)
option(TIDAL_SERVER "Build tidal-server, the HTTP API server (POSIX sockets)" ON)
option(TIDAL_SANITIZE "Enable address and undefined-behavior sanitizers" OFF)
set(TIDAL_GGML_SOURCE_DIR "" CACHE PATH "Use an existing checkout of the pinned ggml revision")

set(GGML_CUDA ${TIDAL_CUDA} CACHE BOOL "" FORCE)
if(TIDAL_CUDA)
    set(GGML_CUDA_FA ON CACHE BOOL "Required by GPU layer prefill" FORCE)
    # CUDA graph replay measured neutral for GPU KV decode and 0.3-0.4 ms/token
    # slower for reused CPU KV segments: host submission already stays ahead of
    # the GPU, so there is no launch gap to remove.
    set(GGML_CUDA_GRAPHS OFF CACHE BOOL "" FORCE)
endif()
set(GGML_VULKAN ${TIDAL_VULKAN} CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
if(TIDAL_GGML_SOURCE_DIR)
    add_subdirectory("${TIDAL_GGML_SOURCE_DIR}" ggml)
    set(TIDAL_GGML_BUILD_SOURCE "${TIDAL_GGML_SOURCE_DIR}")
else()
    include(FetchContent)
    FetchContent_Declare(ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG 417a024b4fb6bc3116d41af7c067166a039bdf12) # v1.0.0
    FetchContent_MakeAvailable(ggml)
    set(TIDAL_GGML_BUILD_SOURCE "${ggml_SOURCE_DIR}")
endif()

add_library(tidal src/model.cpp src/qwen35.cpp src/quant.cpp src/ple.cpp src/engine.cpp src/sparse_attention.cpp src/sampling.cpp src/prefill_memory.cpp src/kv_export.cpp
    src/vision.cpp src/image.cpp src/cache_store.cpp src/device.cpp src/drafter.cpp)
target_include_directories(tidal PUBLIC include PRIVATE src)
target_link_libraries(tidal PUBLIC ggml ggml-cpu)
if(TIDAL_CUDA)
    enable_language(CUDA)
    target_sources(tidal PRIVATE src/sampling_cuda.cu)
    set_target_properties(tidal PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(tidal PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    target_link_libraries(tidal PRIVATE ggml-cuda)
    target_compile_definitions(tidal PRIVATE TIDAL_CUDA=1)
    find_package(CUDAToolkit REQUIRED)
    find_path(TIDAL_NVTX_INCLUDE nvtx3/nvToolsExt.h HINTS ${CUDAToolkit_INCLUDE_DIRS})
    if(TIDAL_NVTX_INCLUDE)
        target_include_directories(tidal PRIVATE ${TIDAL_NVTX_INCLUDE})
        target_link_libraries(tidal PRIVATE ${CMAKE_DL_LIBS})
        target_compile_definitions(tidal PRIVATE TIDAL_NVTX=1)
    endif()
endif()
if(TIDAL_VULKAN)
    # ggml compiles its compute shaders with glslc; a recent Vulkan SDK adds the
    # cooperative-matrix, bfloat16 and integer-dot-product shader variants.
    target_link_libraries(tidal PRIVATE ggml-vulkan)
    target_compile_definitions(tidal PRIVATE TIDAL_VULKAN=1)
endif()
if(MSVC)
    target_compile_options(tidal PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    target_compile_options(tidal PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
endif()
if(TIDAL_SANITIZE AND NOT MSVC)
    target_compile_options(tidal PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>)
    target_link_options(tidal PUBLIC -fsanitize=address,undefined)
endif()

add_executable(tidal-cli tools/main.cpp)
target_link_libraries(tidal-cli PRIVATE tidal)
add_executable(tidal-dummy tools/dummy.cpp)
target_link_libraries(tidal-dummy PRIVATE tidal)
target_include_directories(tidal-dummy PRIVATE src)

add_executable(tidal-vision tools/vision.cpp)
target_link_libraries(tidal-vision PRIVATE tidal)

add_executable(tidal-bench tools/bench.cpp)
target_link_libraries(tidal-bench PRIVATE tidal)
add_custom_target(tidal-build-info
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
        -DGGML_DIR=${TIDAL_GGML_BUILD_SOURCE}
        -DOUTPUT=${CMAKE_BINARY_DIR}/tidal-build-info.hpp -P ${CMAKE_SOURCE_DIR}/cmake/build_info.cmake
    BYPRODUCTS ${CMAKE_BINARY_DIR}/tidal-build-info.hpp
    VERBATIM)
add_dependencies(tidal-bench tidal-build-info)
target_include_directories(tidal-bench PRIVATE ${CMAKE_BINARY_DIR})
if(TIDAL_CUDA)
    target_link_libraries(tidal-bench PRIVATE CUDA::cudart)
    target_compile_definitions(tidal-bench PRIVATE TIDAL_BENCH_CUDA=1)
endif()
target_compile_definitions(tidal-bench PRIVATE
    TIDAL_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    TIDAL_BUILD_TYPE="${CMAKE_BUILD_TYPE}")

if(TIDAL_SERVER AND NOT WIN32)
    set(TIDAL_WEBUI_HEADER "${CMAKE_BINARY_DIR}/server/webui.hpp")
    add_custom_command(OUTPUT "${TIDAL_WEBUI_HEADER}"
        COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_SOURCE_DIR}/server/webui.html -DOUTPUT=${TIDAL_WEBUI_HEADER}
            -DNAME=webui_html -P ${CMAKE_SOURCE_DIR}/cmake/embed.cmake
        DEPENDS server/webui.html cmake/embed.cmake
        VERBATIM)
    find_package(Threads REQUIRED)
    add_library(tidal-server-core STATIC server/json.cpp server/tokenizer.cpp server/chat.cpp server/http.cpp server/media.cpp
        server/prompt_cache.cpp server/runtime.cpp server/app.cpp "${TIDAL_WEBUI_HEADER}")
    target_include_directories(tidal-server-core PUBLIC server PRIVATE "${CMAKE_BINARY_DIR}/server")
    target_link_libraries(tidal-server-core PUBLIC tidal Threads::Threads)
    target_compile_options(tidal-server-core PRIVATE -Wall -Wextra -Wpedantic)
    add_executable(tidal-server server/main.cpp)
    target_include_directories(tidal-server PRIVATE tools)
    target_link_libraries(tidal-server PRIVATE tidal-server-core)
    target_compile_options(tidal-server PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(tidal-prefill-test tests/prefill.cpp)
    target_link_libraries(tidal-prefill-test PRIVATE tidal)
    add_executable(tidal-gpu-kv-test tests/gpu_kv.cpp)
    target_link_libraries(tidal-gpu-kv-test PRIVATE tidal)
    add_executable(tidal-residency-test tests/residency.cpp)
    target_link_libraries(tidal-residency-test PRIVATE tidal)
    target_include_directories(tidal-residency-test PRIVATE src)
    if(TIDAL_CUDA AND TIDAL_NVTX_INCLUDE)
        target_include_directories(tidal-residency-test PRIVATE ${TIDAL_NVTX_INCLUDE})
        target_compile_definitions(tidal-residency-test PRIVATE TIDAL_NVTX=1)
    endif()
    add_executable(tidal-sampling-test tests/sampling.cpp)
    target_link_libraries(tidal-sampling-test PRIVATE tidal)
    target_include_directories(tidal-sampling-test PRIVATE src tools)
    if(TIDAL_CUDA AND TIDAL_NVTX_INCLUDE)
        target_include_directories(tidal-sampling-test PRIVATE ${TIDAL_NVTX_INCLUDE})
        target_compile_definitions(tidal-sampling-test PRIVATE TIDAL_NVTX=1)
    endif()
    add_executable(tidal-weights-test tests/weights.cpp)
    target_link_libraries(tidal-weights-test PRIVATE tidal)
    target_include_directories(tidal-weights-test PRIVATE src)
    add_executable(tidal-speculative-test tests/speculative.cpp)
    target_link_libraries(tidal-speculative-test PRIVATE tidal)
    add_executable(tidal-drafter-test tests/drafter.cpp)
    target_link_libraries(tidal-drafter-test PRIVATE tidal)
    add_executable(tidal-state-test tests/state.cpp)
    target_link_libraries(tidal-state-test PRIVATE tidal)
    add_executable(tidal-matvec-test tests/matvec.cpp)
    target_link_libraries(tidal-matvec-test PRIVATE tidal)
    target_include_directories(tidal-matvec-test PRIVATE src)
    add_executable(tidal-tests tests/test_core.cpp)
    target_link_libraries(tidal-tests PRIVATE tidal)
    target_include_directories(tidal-tests PRIVATE src)
    add_test(NAME core COMMAND tidal-tests)
    add_executable(tidal-cache-store-test tests/cache_store.cpp)
    target_link_libraries(tidal-cache-store-test PRIVATE tidal)
    target_include_directories(tidal-cache-store-test PRIVATE src)
    add_test(NAME cache-store COMMAND tidal-cache-store-test)
    add_executable(tidal-session-cache-test tests/session_cache.cpp)
    target_link_libraries(tidal-session-cache-test PRIVATE tidal)
    if(TARGET tidal-server)
        add_executable(tidal-server-test tests/server.cpp)
        target_link_libraries(tidal-server-test PRIVATE tidal-server-core)
        add_test(NAME server-text COMMAND tidal-server-test)
    endif()
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME model-plan COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_plan.py --bin-dir $<TARGET_FILE_DIR:tidal-dummy>)
        add_test(NAME benchmark COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_benchmark.py
            --bin-dir $<TARGET_FILE_DIR:tidal-bench>)
        set_tests_properties(benchmark PROPERTIES TIMEOUT 180)
        if(TARGET tidal-server)
            add_test(NAME server COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_server.py --bin-dir $<TARGET_FILE_DIR:tidal-server>)
            set_tests_properties(server PROPERTIES TIMEOUT 180)
        endif()
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
            RESULT_VARIABLE TIDAL_NUMPY_STATUS OUTPUT_QUIET ERROR_QUIET)
        if(TIDAL_NUMPY_STATUS EQUAL 0)
            if(TIDAL_CUDA)
                add_test(NAME speculative COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_speculative.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
                set_tests_properties(speculative PROPERTIES TIMEOUT 600)
                add_test(NAME drafter COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_drafter.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
                set_tests_properties(drafter PROPERTIES TIMEOUT 600)
                add_test(NAME gpu-kv COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gpu_kv.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
                set_tests_properties(gpu-kv PROPERTIES TIMEOUT 600)
            endif()
            add_test(NAME prefill COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prefill.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
            set_tests_properties(prefill PROPERTIES TIMEOUT 240)
            add_test(NAME session-cache COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_session_cache.py --bin-dir $<TARGET_FILE_DIR:tidal-cli> --backend cpu)
            set_tests_properties(session-cache PROPERTIES TIMEOUT 300)
            if(TIDAL_CUDA)
                add_test(NAME session-cache-cuda COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_session_cache.py --bin-dir $<TARGET_FILE_DIR:tidal-cli> --backend cuda)
                set_tests_properties(session-cache-cuda PROPERTIES TIMEOUT 600)
            endif()
            add_test(NAME residency COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_residency.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
            set_tests_properties(residency PROPERTIES TIMEOUT 180)
            add_test(NAME sampling COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sampling.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
            set_tests_properties(sampling PROPERTIES TIMEOUT 180)
            if(TARGET tidal-server)
                # CPU: sequential reference path; GPU: hybrid, layer-major and GPU KV prefill.
                add_test(NAME vision-cpu COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vision.py --bin-dir $<TARGET_FILE_DIR:tidal-vision> --backend cpu)
                set_tests_properties(vision-cpu PROPERTIES TIMEOUT 300)
                if(TIDAL_CUDA)
                    add_test(NAME vision COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vision.py --bin-dir $<TARGET_FILE_DIR:tidal-vision> --backend cuda)
                    set_tests_properties(vision PROPERTIES TIMEOUT 300)
                endif()
            endif()
            add_test(NAME qwen35-reference COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen35.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
            set_tests_properties(qwen35-reference PROPERTIES TIMEOUT 180)
            add_test(NAME quantization COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quant.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
            set_tests_properties(quantization PROPERTIES TIMEOUT 600)
            add_test(NAME moe-reference COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_moe.py --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
            set_tests_properties(moe-reference PROPERTIES TIMEOUT 180)
            add_test(NAME numerical-reference COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reference.py
                --bin-dir $<TARGET_FILE_DIR:tidal-cli>)
            set_tests_properties(numerical-reference PROPERTIES TIMEOUT 180)
            if(TIDAL_VULKAN)
                # Vulkan runtime checks need a Vulkan device; they carry the label
                # "vulkan" (ctest -L vulkan runs them, -LE vulkan skips them).
                foreach(check IN ITEMS reference:test_reference.py:300 prefill:test_prefill.py:600
                        session-cache:test_session_cache.py:600
                        residency:test_residency.py:180 sampling:test_sampling.py:300 qwen35:test_qwen35.py:300
                        moe:test_moe.py:300 quantization:test_quant.py:900 gpu-kv:test_gpu_kv.py:900
                        speculative:test_speculative.py:600 drafter:test_drafter.py:600 benchmark:test_benchmark.py:300)
                    string(REPLACE ":" ";" check "${check}")
                    list(GET check 0 name)
                    list(GET check 1 script)
                    list(GET check 2 timeout)
                    add_test(NAME vulkan-${name} COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/${script} --bin-dir $<TARGET_FILE_DIR:tidal-cli> --backend vulkan)
                    set_tests_properties(vulkan-${name} PROPERTIES TIMEOUT ${timeout} LABELS vulkan)
                endforeach()
                if(TARGET tidal-server)
                    add_test(NAME vulkan-vision COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vision.py --bin-dir $<TARGET_FILE_DIR:tidal-vision> --backend vulkan)
                    set_tests_properties(vulkan-vision PROPERTIES TIMEOUT 300 LABELS vulkan)
                endif()
            endif()
        else()
            message(STATUS "NumPy unavailable: numerical-reference test not registered")
        endif()
    endif()
endif()
