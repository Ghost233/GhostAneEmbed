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
  src/health.cpp
  src/http_server.cpp
  src/readiness.cpp
  src/signals.cpp)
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
  target_compile_options(blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME blackbox
    COMMAND blackbox_tests $<TARGET_FILE:ghost-ane-embed> $<TARGET_FILE:health_fixture>)
  set_tests_properties(blackbox PROPERTIES TIMEOUT 180)
endif()
