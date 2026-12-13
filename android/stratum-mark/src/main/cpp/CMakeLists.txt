cmake_minimum_required(VERSION 3.22.1)
project(stratum_mark_android C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# Stratum Mark repo root (passed from Gradle); llama.cpp comes from the pinned submodule,
# not from FetchContent master as in ARPLApp, so device and desktop run the same llama.cpp.
if(NOT STRATUM_MARK_ROOT)
    get_filename_component(STRATUM_MARK_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../.. ABSOLUTE)
endif()
set(LLAMA_DIR ${STRATUM_MARK_ROOT}/third_party/llama.cpp)

# llama.cpp: shared libs + all CPU variants, picked at runtime by ggml_backend_load_all_from_path().
# ARPLApp hard-coded armv8.6-a+i8mm, which SIGILLs on the CMF Phone 1 (Cortex-A78/A55: dotprod, no i8mm).
set(BUILD_SHARED_LIBS      ON  CACHE BOOL "" FORCE)
set(GGML_NATIVE            OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL        ON  CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS  ON  CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE         OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP            OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON     OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL             OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL          OFF CACHE BOOL "" FORCE)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    set(GGML_SYSTEM_ARCH "ARM")
endif()
add_subdirectory(${LLAMA_DIR} llama.cpp)

add_library(stratummark SHARED
    sm_engine.cpp
    sm_jni.cpp
    arpl_isa_detect.c
    ${STRATUM_MARK_ROOT}/core/src/sm_crypto.c
    ${STRATUM_MARK_ROOT}/core/src/sm_kgw.c
    ${STRATUM_MARK_ROOT}/core/src/sm_gumbel.c
    ${STRATUM_MARK_ROOT}/llama-sampler/src/sm_llama_sampler.cpp
)
target_include_directories(stratummark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${STRATUM_MARK_ROOT}/core/include
    ${STRATUM_MARK_ROOT}/llama-sampler/include
)
target_compile_options(stratummark PRIVATE -O3)
target_link_libraries(stratummark PRIVATE llama android log m)
