cmake_minimum_required(VERSION 3.21)
project(lucebox_vulkan LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(../cmake/VulkanGGML.cmake)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(Threads REQUIRED)
set(S ${CMAKE_CURRENT_SOURCE_DIR}/../src)
set(J ${CMAKE_CURRENT_SOURCE_DIR}/../deps/llama.cpp/common)
add_library(lucebox_vulkan_core STATIC
 qwen2_backend.cpp lfm2_backend.cpp pflash_pool_shim.cpp
 ${S}/engine/luce_engine.cpp ${S}/errors.cpp ${S}/common/daemon_loop.cpp ${S}/common/sampler.cpp
 ${S}/common/gbnf.cpp ${S}/common/output_constraint.cpp
 ${S}/common/concurrency/paged_kv_offload.cpp
 ${S}/common/concurrency/paged_kv_pool.cpp ${S}/common/concurrency/seq_slot_manager.cpp
 ${S}/common/pflash_drafter_ipc.cpp ${S}/common/backend_ipc.cpp
 ${S}/server/http_server.cpp ${S}/server/api_adapters.cpp ${S}/server/image_input.cpp
 ${S}/server/scheduler.cpp ${S}/server/tokenizer.cpp
 ${S}/server/residency.cpp ${S}/server/swap_group.cpp
 ${S}/server/chat_template.cpp ${S}/server/chat_codec.cpp ${S}/server/tool_parser.cpp
 ${S}/server/tool_hint.cpp ${S}/server/tool_checks.cpp
 ${S}/server/tool_memory.cpp ${S}/server/response_error.cpp
 ${S}/server/sse_emitter.cpp ${S}/server/pin_friendly_prompt.cpp
 ${S}/server/kv/chat_boundaries.cpp ${S}/server/kv/checkpoint_store.cpp ${S}/server/kv/cuts.cpp
 ${S}/server/kv/kv_cache.cpp ${S}/server/kv/shared_prefixes.cpp ${S}/server/kv/prefix_pins.cpp
 ${S}/server/kv/prefix_hash.cpp ${S}/server/kv/prefix_cache.cpp
 ${S}/server/kv/disk_prefix_cache.cpp ${S}/server/kv/disk_store.cpp
 ${S}/server/prompt_normalize.cpp ${S}/server/model_card.cpp
 ${S}/server/json_schema_grammar.cpp ${S}/server/pflash_unified.cpp
 ${S}/pflash/pflash_selection.cpp
 ${S}/pflash/pflash_request_probe.cpp
 ${S}/pflash/pflash_query_candidates.cpp ${S}/pflash/pflash_scoring_resume.cpp
 ${S}/pflash/pflash_session_offload.cpp
 ${S}/pflash/pflash_compress.cpp
 ${S}/pflash/pflash_seg_kcos.cpp ${S}/pflash/pflash_seg_reranker.cpp ${S}/pflash/pflash_window.cpp
 pflash_drafter_unavailable.cpp
 ${S}/pflash/kvflash_drafter_scorer.cpp
 ${J}/jinja/lexer.cpp ${J}/jinja/parser.cpp ${J}/jinja/runtime.cpp
 ${J}/jinja/value.cpp ${J}/jinja/string.cpp ${J}/jinja/caps.cpp ${J}/unicode.cpp)
# pflash_window.cpp calls a CUDA/HIP-only ggml symbol; see pflash_pool_shim.h.
set_source_files_properties(${S}/pflash/pflash_window.cpp PROPERTIES
    COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/pflash_pool_shim.h")
target_include_directories(lucebox_vulkan_core PUBLIC ${S} ${S}/common ${S}/server ${J} ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(lucebox_vulkan_core PRIVATE LUCE_VULKAN_ISOLATED=1)
target_link_libraries(lucebox_vulkan_core PUBLIC ggml ggml-vulkan ggml-base nlohmann_json::nlohmann_json Threads::Threads)
add_executable(lucebox-vulkan main.cpp)
target_link_libraries(lucebox-vulkan PRIVATE lucebox_vulkan_core)
enable_testing()
include(cpu_tests.cmake)
add_executable(test-vulkan-pflash-unavailable test_pflash_unavailable.cpp)
target_link_libraries(test-vulkan-pflash-unavailable PRIVATE lucebox_vulkan_core)
target_link_options(test-vulkan-pflash-unavailable PRIVATE -Wl,--wrap=ggml_backend_dev_count)
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
add_test(NAME vulkan_pflash_unavailable COMMAND test-vulkan-pflash-unavailable ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
add_executable(test-vulkan-server-integration test_server_integration.cpp)
target_link_libraries(test-vulkan-server-integration PRIVATE lucebox_vulkan_core)
add_test(NAME vulkan_server_integration COMMAND test-vulkan-server-integration ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME vulkan_shim_isolation COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_shim_isolation.py ${CMAKE_CXX_COMPILER}
    ${luce_vulkan_ggml_SOURCE_DIR}/ggml/include ${CMAKE_CURRENT_BINARY_DIR})
# Explicitly opt in on a monitored Vulkan host; CPU-only CTest stays GPU-free.
add_executable(test-vulkan-kquants test_kquants.cpp)
target_link_libraries(test-vulkan-kquants PRIVATE ggml ggml-vulkan ggml-base)
option(LUCE_VULKAN_GPU_TESTS "Enable hardware-dependent K-quant tests" OFF)
if(LUCE_VULKAN_GPU_TESTS)
    add_test(NAME vulkan_kquants COMMAND test-vulkan-kquants)
endif()
