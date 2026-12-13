cmake_minimum_required(VERSION 3.16)
project(stratum_mark_core C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(sm_core STATIC src/sm_crypto.c src/sm_kgw.c src/sm_gumbel.c)
target_include_directories(sm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(NOT MSVC)
  target_compile_options(sm_core PRIVATE -O3 -Wall -Wextra)
  target_link_libraries(sm_core PUBLIC m)
endif()

# shared library for ctypes users (detector-py fast path / cross-checks)
add_library(sm_core_shared SHARED src/sm_crypto.c src/sm_kgw.c src/sm_gumbel.c)
target_include_directories(sm_core_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(sm_core_shared PROPERTIES OUTPUT_NAME stratum_mark_core)
if(NOT MSVC)
  target_compile_options(sm_core_shared PRIVATE -O3)
  target_link_libraries(sm_core_shared PUBLIC m)
endif()

option(SM_CORE_BUILD_TESTS "Build core tests" ${PROJECT_IS_TOP_LEVEL})
if(SM_CORE_BUILD_TESTS)
  enable_testing()
  add_executable(sm_gen_vectors tools/sm_gen_vectors.c)
  target_link_libraries(sm_gen_vectors sm_core)
  add_executable(test_core tests/test_core.c)
  target_link_libraries(test_core sm_core)
  add_test(NAME core_unit COMMAND test_core)
  # committed vectors must match what the C reference produces today
  add_test(NAME core_vectors_stable
    COMMAND ${CMAKE_COMMAND}
      -DGEN=$<TARGET_FILE:sm_gen_vectors>
      -DEXPECTED=${CMAKE_CURRENT_SOURCE_DIR}/testvectors/kgw_v1.json
      -DOUT=${CMAKE_CURRENT_BINARY_DIR}/kgw_v1.generated.json
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare_vectors.cmake)
endif()
