cmake_minimum_required(VERSION 3.16)
project(stratum_mark C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SM_BUILD_TESTS "Build tests" ON)
option(SM_BUILD_LLAMA "Build the llama.cpp integration" ON)
set(SM_LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp" CACHE PATH "llama.cpp source tree")

if(SM_BUILD_TESTS)
  enable_testing()
endif()

set(SM_CORE_BUILD_TESTS ${SM_BUILD_TESTS} CACHE BOOL "" FORCE)
add_subdirectory(core)

if(SM_BUILD_LLAMA)
  set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)
  add_subdirectory(${SM_LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)
  add_subdirectory(llama-sampler)
endif()
