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

find_package(ZLIB REQUIRED)
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
find_library(COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
find_library(ICU_CORE_LIBRARY icucore REQUIRED)

add_library(ghostane_core STATIC
  src/cli.cpp
  src/health.cpp
  src/http_server.cpp
  src/json_dom.cpp
  src/readiness.cpp
  src/self_check.cpp
  src/signals.cpp
  src/wemm_attention.cpp
  src/wemm_gdn.cpp
  src/wemm_model.cpp
  src/wemm_npz.cpp
  src/wemm_tensor.cpp
  src/wemm_tokenizer.cpp
  src/wemm_weights.cpp)
target_include_directories(ghostane_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(ghostane_core PUBLIC GHOSTANE_VERSION="${PROJECT_VERSION}")
target_compile_definitions(ghostane_core PRIVATE ACCELERATE_NEW_LAPACK)
target_compile_options(ghostane_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(ghostane_core PUBLIC
  ${ACCELERATE_FRAMEWORK}
  ${COREFOUNDATION_FRAMEWORK}
  ${ICU_CORE_LIBRARY}
  ZLIB::ZLIB)

add_executable(ghost-ane-embed src/main.cpp)
target_link_libraries(ghost-ane-embed PRIVATE ghostane_core)
target_compile_options(ghost-ane-embed PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
  add_executable(health_fixture tests/health_fixture.cpp)
  target_link_libraries(health_fixture PRIVATE ghostane_core)
  target_compile_options(health_fixture PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(blackbox_tests tests/blackbox_tests.cpp)
  target_compile_options(blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME blackbox
    COMMAND blackbox_tests $<TARGET_FILE:ghost-ane-embed> $<TARGET_FILE:health_fixture>)
  set_tests_properties(blackbox PROPERTIES TIMEOUT 180)

  add_executable(wemm_tests tests/wemm_tests.cpp)
  target_link_libraries(wemm_tests PRIVATE ghostane_core)
  target_compile_options(wemm_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_unit COMMAND wemm_tests)

  # Read-only official WeMM-Embedding-Omni-0.9B checkpoint used by integration
  # tests when present; tokenizer/numeric unit tests skip explicitly otherwise.
  set(WEMM_MODEL_DIR "/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official"
      CACHE PATH "Official read-only WeMM-Embedding-Omni-0.9B checkpoint directory for tests")
  set(WEMM_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B")

  add_executable(wemm_tokenizer_tests tests/wemm_tokenizer_tests.cpp)
  target_link_libraries(wemm_tokenizer_tests PRIVATE ghostane_core)
  target_compile_options(wemm_tokenizer_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_tokenizer
    COMMAND wemm_tokenizer_tests
      "${WEMM_MODEL_DIR}/tokenizer.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/wemm_tokenizer_cases.json")

  add_executable(wemm_selfcheck_tests tests/wemm_selfcheck_tests.cpp)
  target_link_libraries(wemm_selfcheck_tests PRIVATE ghostane_core)
  target_compile_options(wemm_selfcheck_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_selfcheck
    COMMAND wemm_selfcheck_tests
      $<TARGET_FILE:ghost-ane-embed>
      "${WEMM_MODEL_DIR}"
      "${WEMM_REFERENCE_DIR}")
  set_tests_properties(wemm_selfcheck PROPERTIES TIMEOUT 300)
endif()
