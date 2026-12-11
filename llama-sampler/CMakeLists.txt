# libstratum_mark_llama: watermark sampler + tokenizer shim (links libllama)
add_library(stratum_mark_llama SHARED src/sm_llama_sampler.cpp src/sm_tok.c)
target_include_directories(stratum_mark_llama PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(stratum_mark_llama PUBLIC sm_core llama)
set_target_properties(stratum_mark_llama PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden)

# desktop generator / evaluation tool
add_executable(sm-generate tools/sm_generate.cpp)
target_link_libraries(sm-generate PRIVATE stratum_mark_llama)
target_include_directories(sm-generate PRIVATE ${SM_LLAMA_CPP_DIR}/vendor)

if(SM_BUILD_TESTS)
  add_executable(test_sampler tests/test_sampler.cpp)
  target_link_libraries(test_sampler PRIVATE stratum_mark_llama)
  add_test(NAME sampler_unit COMMAND test_sampler)
  add_test(NAME tokenizer_shim COMMAND test_sampler --vocab ${SM_LLAMA_CPP_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif()
