cmake_minimum_required(VERSION 3.25)

project(GhostAneEmbed
  VERSION 0.1.0
  DESCRIPTION "ANE-first native multimodal embedding service"
  LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

add_library(ghostane_core STATIC
  src/cli.cpp
  src/gguf.cpp
  src/health.cpp
  src/http_server.cpp
  src/json.cpp
  src/readiness.cpp
  src/signals.cpp
  src/tokenizer.cpp
  src/tokenizer_http.cpp)
target_include_directories(ghostane_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(ghostane_core PUBLIC GHOSTANE_VERSION="${PROJECT_VERSION}")
target_compile_options(ghostane_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(ghost-ane-embed src/main.cpp)
target_link_libraries(ghost-ane-embed PRIVATE ghostane_core)
target_compile_options(ghost-ane-embed PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
  add_executable(health_fixture tests/health_fixture.cpp)
  target_link_libraries(health_fixture PRIVATE ghostane_core)
  target_compile_options(health_fixture PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(blackbox_tests tests/blackbox_tests.cpp)
  target_link_libraries(blackbox_tests PRIVATE ghostane_core)
  target_compile_options(blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME blackbox
    COMMAND blackbox_tests $<TARGET_FILE:ghost-ane-embed> $<TARGET_FILE:health_fixture>)
  set_tests_properties(blackbox PROPERTIES TIMEOUT 180)

  add_executable(tokenizer_blackbox_tests tests/tokenizer_blackbox_tests.cpp)
  target_link_libraries(tokenizer_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(tokenizer_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  # The GGUF source is read-only reference input. Override the path with
  # -DGHOSTANE_GEMMA_GGUF=<file> or the GHOSTANE_GEMMA_GGUF environment
  # variable; when it is absent the test registers as skipped with a message.
  set(GHOSTANE_GEMMA_GGUF "" CACHE FILEPATH "EmbeddingGemma 2 GGUF with embedded tokenizer metadata")
  add_test(NAME gemma_tokenizer_blackbox
    COMMAND tokenizer_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF}>,${GHOSTANE_GEMMA_GGUF},$ENV{GHOSTANE_GEMMA_GGUF}>")
  set_tests_properties(gemma_tokenizer_blackbox PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
endif()
