cmake_minimum_required(VERSION 3.25)

project(GhostAneEmbed
  VERSION 0.1.2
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
find_package(Threads REQUIRED)
find_library(AUDIOTOOLBOX_FRAMEWORK AudioToolbox REQUIRED)
find_library(AVFoundation_FRAMEWORK AVFoundation REQUIRED)
find_library(COREMEDIA_FRAMEWORK CoreMedia REQUIRED)
find_library(COREVIDEO_FRAMEWORK CoreVideo REQUIRED)
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
find_library(COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
find_library(COREGRAPHICS_FRAMEWORK CoreGraphics REQUIRED)
find_library(COREML_FRAMEWORK CoreML REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(IMAGEIO_FRAMEWORK ImageIO REQUIRED)
find_library(IOSURFACE_FRAMEWORK IOSurface REQUIRED)
find_library(ICU_CORE_LIBRARY icucore REQUIRED)

add_library(ghostane_core STATIC
  src/ane_private.mm
  src/ane_quant.cpp
  src/ane_w8a8.cpp
  src/ane_w4a16.cpp
  src/ane_w8a16.cpp
  src/audio_decode.mm
  src/cli.cpp
  src/coreai_cache.cpp
  src/coreml_cache.cpp
  src/embedding_http.cpp
  src/gemma_audio.mm
  src/gemma_audio_converter.cpp
  src/gemma_audio_cache.cpp
  src/gemma_embedding.mm
  src/gemma_media_context.cpp
  src/gemma_gguf_converter.cpp
  src/gemma_gguf_media.cpp
  src/gemma_mlx_converter.cpp
  src/gemma_mlx_media.cpp
  src/gemma_safetensors_converter.cpp
  src/gemma_task_prompt.cpp
  src/gemma_text_buckets.cpp
  src/gemma_vision.mm
  src/gemma_vision_converter.cpp
  src/gguf.cpp
  src/health.cpp
  src/http_auth.cpp
  src/http_server.cpp
  src/image_decode.mm
  src/json.cpp
  src/json_dom.cpp
  src/metrics.cpp
  src/mlprogram_writer.cpp
  src/modality_idle.cpp
  src/model_metadata.cpp
  src/pooling.cpp
  src/quant_selection.cpp
  src/readiness.cpp
  src/self_check.cpp
  src/signals.cpp
  src/tokenizer.cpp
  src/tokenizer_http.cpp
  src/video_decode.mm
  src/wemm_attention.cpp
  src/wemm_ane_model.cpp
  src/wemm_ane_cache.cpp
  src/wemm_ane_segment.cpp
  src/wemm_audio.cpp
  src/wemm_chunk_check.cpp
  src/wemm_embedding.cpp
  src/wemm_gdn.cpp
  src/wemm_long_context.cpp
  src/wemm_gguf_audio.cpp
  src/wemm_gguf_source.cpp
  src/wemm_interleave.cpp
  src/wemm_mlx_source.cpp
  src/wemm_model.cpp
  src/wemm_npz.cpp
  src/wemm_task_prompt.cpp
  src/wemm_tensor.cpp
  src/wemm_tokenizer.cpp
  src/wemm_video.cpp
  src/wemm_vision.cpp
  src/wemm_vision_gguf.cpp
  src/wemm_weights.cpp)
set_source_files_properties(src/gemma_embedding.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_source_files_properties(src/gemma_vision.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_source_files_properties(src/gemma_audio.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_source_files_properties(src/audio_decode.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_source_files_properties(src/image_decode.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
set_source_files_properties(src/video_decode.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(ghostane_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_source_files_properties(src/ane_private.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_compile_definitions(ghostane_core PUBLIC GHOSTANE_VERSION="${PROJECT_VERSION}")
target_compile_definitions(ghostane_core PRIVATE ACCELERATE_NEW_LAPACK)
target_compile_options(ghostane_core PRIVATE -Wall -Wextra -Wpedantic)
execute_process(
  COMMAND xcrun --sdk macosx --show-sdk-path
  OUTPUT_VARIABLE GHOSTANE_MACOS_SDK_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
execute_process(
  COMMAND xcrun --sdk macosx --find swiftc
  OUTPUT_VARIABLE GHOSTANE_SWIFTC
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
set(GHOSTANE_HAS_COREAI OFF)
if(GHOSTANE_MACOS_SDK_PATH AND GHOSTANE_SWIFTC AND
   EXISTS "${GHOSTANE_MACOS_SDK_PATH}/System/Library/Frameworks/CoreAI.framework")
  set(GHOSTANE_HAS_COREAI ON)
  set(GHOSTANE_COREAI_BRIDGE_OBJ "${CMAKE_CURRENT_BINARY_DIR}/coreai_bridge.o")
  if(CMAKE_OSX_DEPLOYMENT_TARGET)
    set(GHOSTANE_COREAI_SWIFT_TARGET "arm64-apple-macos${CMAKE_OSX_DEPLOYMENT_TARGET}")
  else()
    set(GHOSTANE_COREAI_SWIFT_TARGET "arm64-apple-macos15.0")
  endif()
  get_filename_component(GHOSTANE_SWIFTC_BIN_DIR "${GHOSTANE_SWIFTC}" DIRECTORY)
  get_filename_component(GHOSTANE_SWIFTC_USR_DIR "${GHOSTANE_SWIFTC_BIN_DIR}" DIRECTORY)
  set(GHOSTANE_SWIFT_LIB_DIR "${GHOSTANE_SWIFTC_USR_DIR}/lib/swift/macosx")
  add_custom_command(
    OUTPUT "${GHOSTANE_COREAI_BRIDGE_OBJ}"
    COMMAND "${GHOSTANE_SWIFTC}" -O -parse-as-library -emit-object
            -sdk "${GHOSTANE_MACOS_SDK_PATH}"
            -target "${GHOSTANE_COREAI_SWIFT_TARGET}"
            -o "${GHOSTANE_COREAI_BRIDGE_OBJ}"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/coreai_bridge.swift"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/coreai_bridge.swift"
    COMMENT "Compiling Swift Core AI bridge (${GHOSTANE_COREAI_SWIFT_TARGET})"
    VERBATIM)
  target_sources(ghostane_core PRIVATE "${GHOSTANE_COREAI_BRIDGE_OBJ}")
  target_compile_definitions(ghostane_core PUBLIC GHOSTANE_HAS_COREAI=1)
  target_link_options(ghostane_core PUBLIC
    "-weak_framework" "CoreAI"
    "-L${GHOSTANE_SWIFT_LIB_DIR}"
    "-Wl,-rpath,/usr/lib/swift")
  message(STATUS "Core AI bridge enabled (SDK: ${GHOSTANE_MACOS_SDK_PATH}, target: ${GHOSTANE_COREAI_SWIFT_TARGET})")
else()
  message(STATUS "Core AI bridge disabled (CoreAI.framework not found in macOS SDK)")
endif()

target_link_libraries(ghostane_core PUBLIC
  ${ACCELERATE_FRAMEWORK}
  ${AUDIOTOOLBOX_FRAMEWORK}
  ${AVFoundation_FRAMEWORK}
  ${COREMEDIA_FRAMEWORK}
  ${COREVIDEO_FRAMEWORK}
  ${COREFOUNDATION_FRAMEWORK}
  ${COREGRAPHICS_FRAMEWORK}
  ${COREML_FRAMEWORK}
  ${FOUNDATION_FRAMEWORK}
  ${IMAGEIO_FRAMEWORK}
  ${IOSURFACE_FRAMEWORK}
  ${ICU_CORE_LIBRARY}
  Threads::Threads
  ZLIB::ZLIB)

add_executable(ghost-ane-embed src/main.cpp)
target_link_libraries(ghost-ane-embed PRIVATE ghostane_core)
target_compile_options(ghost-ane-embed PRIVATE -Wall -Wextra -Wpedantic)
# Core AI scopes specializations by the code signing identifier. An ad-hoc
# signature derived from the build UUID would lose all hits on every rebuild.
if(APPLE)
  add_custom_command(TARGET ghost-ane-embed POST_BUILD
    COMMAND /usr/bin/codesign --force --sign - --identifier ghost-ane-embed "$<TARGET_FILE:ghost-ane-embed>"
    VERBATIM)
endif()

add_executable(ane_trace tools/ane_trace/ane_trace.cpp)
target_link_libraries(ane_trace PRIVATE ${COREFOUNDATION_FRAMEWORK})
target_compile_options(ane_trace PRIVATE -Wall -Wextra -Wpedantic)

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

  add_executable(wemm_tests tests/wemm_tests.cpp)
  target_link_libraries(wemm_tests PRIVATE ghostane_core)
  target_compile_options(wemm_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_unit COMMAND wemm_tests)

  add_executable(wemm_multishard_config_tests tests/wemm_multishard_config_tests.cpp)
  target_link_libraries(wemm_multishard_config_tests PRIVATE ghostane_core)
  target_compile_options(wemm_multishard_config_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_multishard_config COMMAND wemm_multishard_config_tests)

  add_executable(wemm_vision_tests tests/wemm_vision_tests.cpp)
  target_link_libraries(wemm_vision_tests PRIVATE ghostane_core)
  target_compile_options(wemm_vision_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_vision COMMAND wemm_vision_tests)

  add_executable(wemm_vision_gguf_tests tests/wemm_vision_gguf_tests.cpp)
  target_link_libraries(wemm_vision_gguf_tests PRIVATE ghostane_core)
  target_compile_options(wemm_vision_gguf_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_vision_gguf COMMAND wemm_vision_gguf_tests)

  # T44a: real WeMM GGUF language pack + independent read-only clip mmproj
  # vision resource acceptance. Skips (77) when external read-only inputs are
  # absent; optional writable prepared-weight cache stays outside the repo.
  set(GHOSTANE_T44A_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj" CACHE PATH "T44a same-source vision references for blackbox tests")
  set(GHOSTANE_T44A_TEST_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for WeMM GGUF vision blackbox tests")
  add_executable(wemm_vision_gguf_blackbox_tests tests/wemm_vision_gguf_blackbox_tests.cpp)
  target_link_libraries(wemm_vision_gguf_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_vision_gguf_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_vision_gguf_blackbox
    COMMAND wemm_vision_gguf_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "${GHOSTANE_T44A_REFERENCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_vision_reference/images"
            "$<IF:$<BOOL:${GHOSTANE_T44A_TEST_CACHE_DIR}>,${GHOSTANE_T44A_TEST_CACHE_DIR},$ENV{GHOSTANE_T44A_TEST_CACHE_DIR}>")
  set_tests_properties(wemm_vision_gguf_blackbox PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)

  add_executable(wemm_video_tests tests/wemm_video_tests.cpp)
  target_link_libraries(wemm_video_tests PRIVATE ghostane_core)
  target_compile_options(wemm_video_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_video COMMAND wemm_video_tests)

  # T54h: WeMM-Embedding-2B audio-less video offline acceptance (native
  # AVFoundation decode, qwen_vl_utils sampling, torchvision resize, Qwen3VL
  # prompt/MRoPE and CPU FP32 24-block vision tower vs official FP32 reference).
  # Pure CPU; skips with code 77 when the read-only model dir is absent.
  set(GHOSTANE_WEMM_2B_MODEL_DIR "" CACHE PATH "Read-only official WeMM-Embedding-2B checkpoint directory for T54h offline tests")
  add_executable(wemm_video_2b_offline_tests tests/wemm_video_2b_offline_tests.cpp)
  target_link_libraries(wemm_video_2b_offline_tests PRIVATE ghostane_core)
  target_compile_options(wemm_video_2b_offline_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_video_2b_offline
    COMMAND wemm_video_2b_offline_tests
            "$<IF:$<BOOL:${GHOSTANE_WEMM_2B_MODEL_DIR}>,${GHOSTANE_WEMM_2B_MODEL_DIR},$ENV{GHOSTANE_WEMM_2B_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54h_reference/references/WeMM-Embedding-2B-video"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54h_reference/videos")
  set_tests_properties(wemm_video_2b_offline PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  # T54i: WeMM-Embedding-4B audio-less video/media offline acceptance (native
  # AVFoundation decode, qwen_vl_utils sampling, torchvision resize, Qwen3VL
  # prompt/MRoPE, 4B image-text/token order, and 24-block CPU FP32 vision tower
  # with out_hidden=2560 against official 4B FP32 references). Pure CPU; skips
  # with code 77 when the read-only model dir or references are absent.
  set(GHOSTANE_WEMM_4B_MODEL_DIR "" CACHE PATH "Read-only official WeMM-Embedding-4B checkpoint directory for T54i offline tests")
  add_executable(wemm_video_4b_offline_tests tests/wemm_video_4b_offline_tests.cpp)
  target_link_libraries(wemm_video_4b_offline_tests PRIVATE ghostane_core)
  target_compile_options(wemm_video_4b_offline_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_video_4b_offline
    COMMAND wemm_video_4b_offline_tests
            "$<IF:$<BOOL:${GHOSTANE_WEMM_4B_MODEL_DIR}>,${GHOSTANE_WEMM_4B_MODEL_DIR},$ENV{GHOSTANE_WEMM_4B_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54i_reference/references/WeMM-Embedding-4B-video"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54h_reference/videos"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t50_reference/images")
  set_tests_properties(wemm_video_4b_offline PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  # T54j: WeMM-Embedding-9B audio-less video/media offline acceptance (native
  # AVFoundation decode, qwen_vl_utils sampling, torchvision resize, Qwen3VL
  # prompt/MRoPE, 9B image-text/token order, and 27-block CPU FP32 vision tower
  # with hidden=1152/out_hidden=4096 against official 9B FP32 references).
  # Pure CPU; skips with code 77 when the read-only model dir or references are absent.
  set(GHOSTANE_WEMM_9B_MODEL_DIR "" CACHE PATH "Read-only official WeMM-Embedding-9B checkpoint directory for T54j offline tests")
  add_executable(wemm_video_9b_offline_tests tests/wemm_video_9b_offline_tests.cpp)
  target_link_libraries(wemm_video_9b_offline_tests PRIVATE ghostane_core)
  target_compile_options(wemm_video_9b_offline_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_video_9b_offline
    COMMAND wemm_video_9b_offline_tests
            "$<IF:$<BOOL:${GHOSTANE_WEMM_9B_MODEL_DIR}>,${GHOSTANE_WEMM_9B_MODEL_DIR},$ENV{GHOSTANE_WEMM_9B_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54j_reference/references/WeMM-Embedding-9B-video"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54h_reference/videos"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t50_reference/images")
  set_tests_properties(wemm_video_9b_offline PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)

  # T54g: Omni-9B offline video checks (0.1 s/300-token joint geometry and
  # 8192 AV budget, NFC-only 7-token video/joint prompt planning and MRoPE,
  # real CPU AVFoundation/AudioToolbox frame order, PTS timestamps and
  # optional-audio-track behavior on committed fixtures). No model weights.
  add_executable(wemm_omni9b_video_tests tests/wemm_omni9b_video_tests.cpp)
  target_link_libraries(wemm_omni9b_video_tests PRIVATE ghostane_core)
  target_compile_options(wemm_omni9b_video_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_omni9b_video
    COMMAND wemm_omni9b_video_tests
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_video_reference/videos"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_video_audio_reference/videos")
  set_tests_properties(wemm_omni9b_video PROPERTIES TIMEOUT 300)

  add_executable(wemm_video_audio_tests tests/wemm_video_audio_tests.cpp)
  target_link_libraries(wemm_video_audio_tests PRIVATE ghostane_core)
  target_compile_options(wemm_video_audio_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_video_audio COMMAND wemm_video_audio_tests)

  add_executable(wemm_video_audio_decode_tests tests/wemm_video_audio_decode_tests.cpp)
  target_link_libraries(wemm_video_audio_decode_tests PRIVATE ghostane_core)
  target_compile_options(wemm_video_audio_decode_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_video_audio_decode
    COMMAND wemm_video_audio_decode_tests
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_video_audio_reference/videos"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54e_reference/golden"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54e_reference/fixtures"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_video_reference/videos/audio_only_2s.m4a")

  add_executable(wemm_audio_tests tests/wemm_audio_tests.cpp)
  target_link_libraries(wemm_audio_tests PRIVATE ghostane_core)
  target_compile_options(wemm_audio_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_audio COMMAND wemm_audio_tests)

  # T52b: native media prompt/tokenizer parity against an external official reference manifest.
  add_executable(wemm_media_tokenizer_tests tests/wemm_media_tokenizer_tests.cpp)
  target_link_libraries(wemm_media_tokenizer_tests PRIVATE ghostane_core)
  target_compile_options(wemm_media_tokenizer_tests PRIVATE -Wall -Wextra -Wpedantic)

  # T52c: Omni-9B native config/probe checks and official-processor parity for media front ends.
  add_executable(wemm_omni9b_media_tests tests/wemm_omni9b_media_tests.cpp)
  target_link_libraries(wemm_omni9b_media_tests PRIVATE ghostane_core)
  target_compile_options(wemm_omni9b_media_tests PRIVATE -Wall -Wextra -Wpedantic)

  # T43b: pure C++ interleaved prompt/position planning tests.
  add_executable(wemm_interleave_tests tests/wemm_interleave_tests.cpp)
  target_link_libraries(wemm_interleave_tests PRIVATE ghostane_core)
  target_compile_options(wemm_interleave_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_interleave COMMAND wemm_interleave_tests)

  # Read-only official WeMM-Embedding-Omni-0.9B checkpoint used by integration
  # tests when present; override with -DWEMM_MODEL_DIR=<dir> or WEMM_MODEL_DIR.
  set(WEMM_MODEL_DIR "" CACHE PATH "Official read-only WeMM-Embedding-Omni-0.9B checkpoint directory for tests")
  set(WEMM_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B")

  # T40: real WeMM vision/joint-encoding acceptance. Skips (77) when the
  # read-only official checkpoint is absent; optional cache dir comes from
  # -DWEMM_VISION_TEST_CACHE_DIR or GHOSTANE_WEMM_VISION_TEST_CACHE_DIR.
  set(WEMM_VISION_TEST_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for WeMM vision blackbox tests")
  add_executable(wemm_vision_blackbox_tests tests/wemm_vision_blackbox_tests.cpp)
  target_link_libraries(wemm_vision_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_vision_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_vision_blackbox
    COMMAND wemm_vision_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_vision_reference/images"
            "$<IF:$<BOOL:${WEMM_VISION_TEST_CACHE_DIR}>,${WEMM_VISION_TEST_CACHE_DIR},$ENV{GHOSTANE_WEMM_VISION_TEST_CACHE_DIR}>")
  set_tests_properties(wemm_vision_blackbox PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  # T41: real WeMM audio/joint-encoding acceptance. Skips (77) when the
  # read-only official checkpoint is absent; optional cache dir comes from
  # -DWEMM_AUDIO_TEST_CACHE_DIR or GHOSTANE_WEMM_AUDIO_TEST_CACHE_DIR.
  set(WEMM_AUDIO_TEST_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for WeMM audio blackbox tests")
  add_executable(wemm_audio_blackbox_tests tests/wemm_audio_blackbox_tests.cpp)
  target_link_libraries(wemm_audio_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_audio_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_audio_blackbox
    COMMAND wemm_audio_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_audio_reference/audio"
            "$<IF:$<BOOL:${WEMM_AUDIO_TEST_CACHE_DIR}>,${WEMM_AUDIO_TEST_CACHE_DIR},$ENV{GHOSTANE_WEMM_AUDIO_TEST_CACHE_DIR}>")
  set_tests_properties(wemm_audio_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T42: real WeMM video/joint-encoding acceptance. Skips (77) when the
  # read-only official checkpoint is absent; optional cache dir comes from
  # -DWEMM_VIDEO_TEST_CACHE_DIR or GHOSTANE_WEMM_VIDEO_TEST_CACHE_DIR.
  set(WEMM_VIDEO_TEST_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for WeMM video blackbox tests")
  # T43a: WeMM joint video-audio toggle (offline decode/towers/prompt and real
  # service when not in offline-only mode); skips 77 without checkpoint/reference.
  set(WEMM_VIDEO_AUDIO_TEST_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for WeMM joint video-audio blackbox tests")
  add_executable(wemm_video_audio_blackbox_tests tests/wemm_video_audio_blackbox_tests.cpp)
  target_link_libraries(wemm_video_audio_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_video_audio_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_video_audio_blackbox
    COMMAND wemm_video_audio_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_video_audio_reference/videos"
            "$<IF:$<BOOL:${WEMM_VIDEO_AUDIO_TEST_CACHE_DIR}>,${WEMM_VIDEO_AUDIO_TEST_CACHE_DIR},$ENV{GHOSTANE_WEMM_VIDEO_AUDIO_TEST_CACHE_DIR}>")
  set_tests_properties(wemm_video_audio_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)

  add_executable(wemm_video_blackbox_tests tests/wemm_video_blackbox_tests.cpp)
  target_link_libraries(wemm_video_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_video_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_video_blackbox
    COMMAND wemm_video_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_video_reference/videos"
            "$<IF:$<BOOL:${WEMM_VIDEO_TEST_CACHE_DIR}>,${WEMM_VIDEO_TEST_CACHE_DIR},$ENV{GHOSTANE_WEMM_VIDEO_TEST_CACHE_DIR}>")
  set_tests_properties(wemm_video_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T43b: real WeMM interleaved image/audio/text acceptance. Skips (77) when
  # the read-only official checkpoint is absent; optional cache dir comes from
  # -DWEMM_INTERLEAVE_TEST_CACHE_DIR or GHOSTANE_WEMM_INTERLEAVE_TEST_CACHE_DIR.
  set(WEMM_INTERLEAVE_TEST_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for WeMM interleave blackbox tests")
  add_executable(wemm_interleave_blackbox_tests tests/wemm_interleave_blackbox_tests.cpp)
  target_link_libraries(wemm_interleave_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_interleave_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_interleave_blackbox
    COMMAND wemm_interleave_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_vision_reference/images"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_audio_reference/audio"
            "$<IF:$<BOOL:${WEMM_INTERLEAVE_TEST_CACHE_DIR}>,${WEMM_INTERLEAVE_TEST_CACHE_DIR},$ENV:GHOSTANE_WEMM_INTERLEAVE_TEST_CACHE_DIR>")
  set_tests_properties(wemm_interleave_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)

  add_executable(wemm_tokenizer_tests tests/wemm_tokenizer_tests.cpp)
  target_link_libraries(wemm_tokenizer_tests PRIVATE ghostane_core)
  target_compile_options(wemm_tokenizer_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_tokenizer
    COMMAND wemm_tokenizer_tests
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>/tokenizer.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/wemm_tokenizer_cases.json")

  add_executable(wemm_tokenizer_normalizer_tests tests/wemm_tokenizer_normalizer_tests.cpp)
  target_link_libraries(wemm_tokenizer_normalizer_tests PRIVATE ghostane_core)
  target_compile_options(wemm_tokenizer_normalizer_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_tokenizer_normalizer COMMAND wemm_tokenizer_normalizer_tests)

  add_executable(wemm_selfcheck_tests tests/wemm_selfcheck_tests.cpp)
  target_link_libraries(wemm_selfcheck_tests PRIVATE ghostane_core)
  target_compile_options(wemm_selfcheck_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_selfcheck
    COMMAND wemm_selfcheck_tests
      $<TARGET_FILE:ghost-ane-embed>
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
      "${WEMM_REFERENCE_DIR}")
  set_tests_properties(wemm_selfcheck PROPERTIES TIMEOUT 300)

  add_executable(wemm_ane_segment_tests tests/wemm_ane_segment_tests.cpp)
  target_link_libraries(wemm_ane_segment_tests PRIVATE ghostane_core)
  target_compile_options(wemm_ane_segment_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_ane_segment
    COMMAND wemm_ane_segment_tests
      $<TARGET_FILE:ghost-ane-embed>
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
      "${WEMM_REFERENCE_DIR}")
  set_tests_properties(wemm_ane_segment PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)

  add_executable(wemm_chunk_state_tests tests/wemm_chunk_state_tests.cpp)
  target_link_libraries(wemm_chunk_state_tests PRIVATE ghostane_core)
  target_compile_options(wemm_chunk_state_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_chunk_state
    COMMAND wemm_chunk_state_tests
      $<TARGET_FILE:ghost-ane-embed>
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
      "${WEMM_REFERENCE_DIR}")
  set_tests_properties(wemm_chunk_state PROPERTIES TIMEOUT 300)

  add_executable(wemm_serving_tests tests/wemm_serving_tests.cpp)
  target_link_libraries(wemm_serving_tests PRIVATE ghostane_core)
  target_compile_options(wemm_serving_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_serving
    COMMAND wemm_serving_tests
      $<TARGET_FILE:ghost-ane-embed>
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
      "${WEMM_REFERENCE_DIR}")
  set_tests_properties(wemm_serving PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  # T24 long-context service black-box tests use the real private ANE service.
  set(T24_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text")
  set(GHOSTANE_T24_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for T24 WeMM long-context blackbox tests")
  add_executable(wemm_long_context_blackbox_tests tests/wemm_long_context_blackbox_tests.cpp)
  target_link_libraries(wemm_long_context_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_long_context_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_long_context_blackbox
    COMMAND wemm_long_context_blackbox_tests
      $<TARGET_FILE:ghost-ane-embed>
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
      "${T24_REFERENCE_DIR}"
      "$<IF:$<BOOL:${GHOSTANE_T24_CACHE_DIR}>,${GHOSTANE_T24_CACHE_DIR},$ENV{GHOSTANE_T24_CACHE_DIR}>")
  set_tests_properties(wemm_long_context_blackbox PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)

  add_executable(wemm_task_blackbox_tests tests/wemm_task_blackbox_tests.cpp)
  target_link_libraries(wemm_task_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_task_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  set(T25A_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/t25a_reference/references/WeMM-Embedding-Omni-0.9B-t25a")
  add_test(NAME wemm_task_blackbox
    COMMAND wemm_task_blackbox_tests
      $<TARGET_FILE:ghost-ane-embed>
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
      "${WEMM_REFERENCE_DIR}" "${T25A_REFERENCE_DIR}" "$ENV{GHOSTANE_T25A_CACHE_DIR}")
  set_tests_properties(wemm_task_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  # T25d: real WeMM process batch retrieval cross-validation across task
  # prefixes, MRL dimensions, isolation, retrieval ranking and rejection recovery.
  set(T25D_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/t25d_reference/references/WeMM-Embedding-Omni-0.9B-t25d")
  add_executable(wemm_retrieval_blackbox_tests tests/wemm_retrieval_blackbox_tests.cpp)
  target_link_libraries(wemm_retrieval_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_retrieval_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_retrieval_blackbox
    COMMAND wemm_retrieval_blackbox_tests
      $<TARGET_FILE:ghost-ane-embed>
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
      "${T25D_REFERENCE_DIR}" "$ENV{GHOSTANE_T25D_CACHE_DIR}")
  set_tests_properties(wemm_retrieval_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  add_executable(embedding_http_tests tests/embedding_http_tests.cpp)
  target_link_libraries(embedding_http_tests PRIVATE ghostane_core)
  target_compile_options(embedding_http_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME embedding_http COMMAND embedding_http_tests)

  add_executable(gemma_task_prompt_tests tests/gemma_task_prompt_tests.cpp)
  target_link_libraries(gemma_task_prompt_tests PRIVATE ghostane_core)
  target_compile_options(gemma_task_prompt_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_task_prompt COMMAND gemma_task_prompt_tests)

  add_executable(wemm_task_prompt_tests tests/wemm_task_prompt_tests.cpp)
  target_link_libraries(wemm_task_prompt_tests PRIVATE ghostane_core)
  target_compile_options(wemm_task_prompt_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_task_prompt
    COMMAND wemm_task_prompt_tests
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/wemm_task_prompt_cases.json"
      "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>/tokenizer.json")
  set_tests_properties(wemm_task_prompt PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(http_timeout_tests tests/http_timeout_tests.cpp)
  target_link_libraries(http_timeout_tests PRIVATE ghostane_core)
  target_compile_options(http_timeout_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME http_timeout COMMAND http_timeout_tests)
  set_tests_properties(http_timeout PROPERTIES TIMEOUT 120)

  # T09b: real-service read/write timeout tests reuse the read-only warm
  # compiled cache when provided; both directories default to empty and fall
  # back to the GHOSTANE_* environment variables, so nothing machine-specific
  # is baked into the build.
  set(GHOSTANE_TIMEOUT_TEST_CACHE_DIR "" CACHE PATH "Warm compiled Core ML cache directory reused read-only by T09b timeout tests")
  add_executable(http_timeout_blackbox_tests tests/http_timeout_blackbox_tests.cpp)
  target_link_libraries(http_timeout_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(http_timeout_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME http_timeout_blackbox
    COMMAND http_timeout_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${GHOSTANE_TIMEOUT_TEST_CACHE_DIR}>,${GHOSTANE_TIMEOUT_TEST_CACHE_DIR},$ENV{GHOSTANE_TIMEOUT_TEST_CACHE_DIR}>")
  set_tests_properties(http_timeout_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  add_executable(cli_long_text_tests tests/cli_long_text_tests.cpp)
  target_link_libraries(cli_long_text_tests PRIVATE ghostane_core)
  target_compile_options(cli_long_text_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME cli_long_text COMMAND cli_long_text_tests)

  add_executable(wemm_long_context_tests tests/wemm_long_context_tests.cpp)
  target_link_libraries(wemm_long_context_tests PRIVATE ghostane_core)
  target_compile_options(wemm_long_context_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_long_context COMMAND wemm_long_context_tests)

  add_executable(gemma_text_buckets_tests tests/gemma_text_buckets_tests.cpp)
  target_link_libraries(gemma_text_buckets_tests PRIVATE ghostane_core)
  target_compile_options(gemma_text_buckets_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_text_buckets COMMAND gemma_text_buckets_tests)

  add_executable(gemma_media_context_tests tests/gemma_media_context_tests.cpp)
  target_link_libraries(gemma_media_context_tests PRIVATE ghostane_core)
  target_compile_options(gemma_media_context_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_media_context COMMAND gemma_media_context_tests)

  add_executable(shared_media_http_tests tests/shared_media_http_tests.cpp)
  target_link_libraries(shared_media_http_tests PRIVATE ghostane_core)
  target_compile_options(shared_media_http_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME shared_media_http COMMAND shared_media_http_tests)

  add_executable(interleaved_media_http_tests tests/interleaved_media_http_tests.cpp)
  target_link_libraries(interleaved_media_http_tests PRIVATE ghostane_core)
  target_compile_options(interleaved_media_http_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME interleaved_media_http COMMAND interleaved_media_http_tests)

  add_executable(shared_media_audio_decode_tests tests/shared_media_audio_decode_tests.cpp)
  target_link_libraries(shared_media_audio_decode_tests PRIVATE ghostane_core)
  target_compile_options(shared_media_audio_decode_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME shared_media_audio_decode
    COMMAND shared_media_audio_decode_tests
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_shared_media_reference/videos/video_motion_tone_audio_2s.mov"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_video_reference/videos/video_motion_short_160x96.mov")

  add_executable(model_metadata_tests tests/model_metadata_tests.cpp)
  target_link_libraries(model_metadata_tests PRIVATE ghostane_core)
  target_compile_options(model_metadata_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME model_metadata COMMAND model_metadata_tests)

  add_executable(pooling_tests tests/pooling_tests.cpp)
  target_link_libraries(pooling_tests PRIVATE ghostane_core)
  target_compile_options(pooling_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME pooling COMMAND pooling_tests)

  # T11: optional runtime metrics (--metrics). Unit tests cover the registry,
  # Prometheus exposition and CLI flag; the black-box test drives the real
  # service process against the read-only EmbeddingGemma 2 Core ML package and
  # skips with 77 when GHOSTANE_GEMMA_COREML_DIR is absent.
  add_executable(metrics_tests tests/metrics_tests.cpp)
  target_link_libraries(metrics_tests PRIVATE ghostane_core)
  target_compile_options(metrics_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME metrics COMMAND metrics_tests)

  # T09a: -np/--parallel concurrency isolation unit tests (loopback server).
  add_executable(concurrency_tests tests/concurrency_tests.cpp)
  target_link_libraries(concurrency_tests PRIVATE ghostane_core)
  target_compile_options(concurrency_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME concurrency COMMAND concurrency_tests)

  # T09a: real-service concurrent request isolation and metrics evidence.
  add_executable(concurrency_blackbox_tests tests/concurrency_blackbox_tests.cpp)
  target_link_libraries(concurrency_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(concurrency_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME concurrency_blackbox
    COMMAND concurrency_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${GHOSTANE_TIMEOUT_TEST_CACHE_DIR}>,${GHOSTANE_TIMEOUT_TEST_CACHE_DIR},$ENV{GHOSTANE_TIMEOUT_TEST_CACHE_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images")
  set_tests_properties(concurrency_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  add_executable(metrics_blackbox_tests tests/metrics_blackbox_tests.cpp)
  target_link_libraries(metrics_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(metrics_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME metrics_blackbox
    COMMAND metrics_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images")
  set_tests_properties(metrics_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  add_executable(gemma_tokenizer_json_tests tests/gemma_tokenizer_json_tests.cpp)
  target_link_libraries(gemma_tokenizer_json_tests PRIVATE ghostane_core)
  target_compile_options(gemma_tokenizer_json_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_tokenizer_json COMMAND gemma_tokenizer_json_tests)

  add_executable(gemma_converter_tests tests/gemma_converter_tests.cpp)
  target_link_libraries(gemma_converter_tests PRIVATE ghostane_core)
  target_compile_options(gemma_converter_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_converter COMMAND gemma_converter_tests)

  add_executable(coreml_w8a16_tests tests/coreml_w8a16_tests.cpp)
  target_link_libraries(coreml_w8a16_tests PRIVATE ghostane_core)
  target_compile_options(coreml_w8a16_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME coreml_w8a16 COMMAND coreml_w8a16_tests)

  add_executable(coreml_w8a8_tests tests/coreml_w8a8_tests.cpp)
  target_link_libraries(coreml_w8a8_tests PRIVATE ghostane_core)
  target_compile_options(coreml_w8a8_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME coreml_w8a8 COMMAND coreml_w8a8_tests)

  add_executable(coreml_w4a16_tests tests/coreml_w4a16_tests.cpp)
  target_link_libraries(coreml_w4a16_tests PRIVATE ghostane_core)
  target_compile_options(coreml_w4a16_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME coreml_w4a16 COMMAND coreml_w4a16_tests)

  add_executable(gemma_gguf_converter_tests tests/gemma_gguf_converter_tests.cpp)
  target_link_libraries(gemma_gguf_converter_tests PRIVATE ghostane_core)
  target_compile_options(gemma_gguf_converter_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_gguf_converter COMMAND gemma_gguf_converter_tests)

  add_executable(gemma_ud_mixed_tests tests/gemma_ud_mixed_tests.cpp)
  target_link_libraries(gemma_ud_mixed_tests PRIVATE ghostane_core)
  target_compile_options(gemma_ud_mixed_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_ud_mixed COMMAND gemma_ud_mixed_tests)

  add_executable(gemma_gguf_media_tests tests/gemma_gguf_media_tests.cpp)
  target_link_libraries(gemma_gguf_media_tests PRIVATE ghostane_core)
  target_compile_options(gemma_gguf_media_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_gguf_media COMMAND gemma_gguf_media_tests)

  add_executable(gemma_mlx_converter_tests tests/gemma_mlx_converter_tests.cpp)
  target_link_libraries(gemma_mlx_converter_tests PRIVATE ghostane_core)
  target_compile_options(gemma_mlx_converter_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(gemma_mlx_converter_tests PRIVATE GHOSTANE_T17_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/gemma_mlx_affine_reference.json"
    GHOSTANE_T18A_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/gemma_mlx_mxfp_reference.json"
    GHOSTANE_T18B_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/gemma_mlx_nvfp4_reference.json")
  add_test(NAME gemma_mlx_converter COMMAND gemma_mlx_converter_tests)

  # T54c2: MLX multi-tower media module inventory, per-tower group config,
  # shared weight decoding and cache-source metadata (synthetic fixtures).
  add_executable(gemma_mlx_media_tests tests/gemma_mlx_media_tests.cpp)
  target_link_libraries(gemma_mlx_media_tests PRIVATE ghostane_core)
  target_compile_options(gemma_mlx_media_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_mlx_media COMMAND gemma_mlx_media_tests)

  add_executable(gemma_vision_tests tests/gemma_vision_tests.cpp)
  target_link_libraries(gemma_vision_tests PRIVATE ghostane_core)
  target_compile_options(gemma_vision_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_vision
    COMMAND gemma_vision_tests "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images")
  add_executable(gemma_vision_converter_tests tests/gemma_vision_converter_tests.cpp)
  target_link_libraries(gemma_vision_converter_tests PRIVATE ghostane_core)
  target_compile_options(gemma_vision_converter_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_vision_converter COMMAND gemma_vision_converter_tests)
  set_tests_properties(gemma_vision_converter PROPERTIES TIMEOUT 120)

  add_executable(gemma_audio_tests tests/gemma_audio_tests.cpp)
  target_link_libraries(gemma_audio_tests PRIVATE ghostane_core)
  target_compile_options(gemma_audio_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_audio
    COMMAND gemma_audio_tests "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/audio")

  add_executable(gemma_audio_blackbox_tests tests/gemma_audio_blackbox_tests.cpp)
  target_link_libraries(gemma_audio_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_audio_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_audio_blackbox
    COMMAND gemma_audio_blackbox_tests
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/audio"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/references/google-embeddinggemma-2")
  set_tests_properties(gemma_audio_blackbox PROPERTIES TIMEOUT 120)
  # T45b: native audio package auto conversion + content-addressed cache
  # black-box acceptance against the real engine and official audio references.
  add_executable(gemma_audio_auto_blackbox_tests tests/gemma_audio_auto_blackbox_tests.cpp)
  target_link_libraries(gemma_audio_auto_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_audio_auto_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_audio_auto_blackbox
    COMMAND gemma_audio_auto_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_SAFETENSORS_DIR}>,${GHOSTANE_GEMMA_SAFETENSORS_DIR},$ENV{GHOSTANE_GEMMA_SAFETENSORS_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/audio"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/references/google-embeddinggemma-2")
  set_tests_properties(gemma_audio_auto_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)
  add_executable(gemma_video_tests tests/gemma_video_tests.cpp)
  target_link_libraries(gemma_video_tests PRIVATE ghostane_core)
  target_compile_options(gemma_video_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_video COMMAND gemma_video_tests)

  add_executable(gemma_cache_tests tests/gemma_cache_tests.cpp)
  target_link_libraries(gemma_cache_tests PRIVATE ghostane_core)
  target_compile_options(gemma_cache_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_cache COMMAND gemma_cache_tests)

  # Read-only compatible EmbeddingGemma 2 Core ML package directory used by the
  # live-service embedding tests; override with -DGHOSTANE_GEMMA_COREML_DIR=<dir>
  # or the GHOSTANE_GEMMA_COREML_DIR environment variable.
  set(GHOSTANE_GEMMA_COREML_DIR "" CACHE PATH "Compatible EmbeddingGemma 2 Core ML package directory for tests")
  set(GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_embedding_reference/references/google-embeddinggemma-2")
  add_executable(batch_text_blackbox_tests tests/batch_text_blackbox_tests.cpp)
  target_link_libraries(batch_text_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(batch_text_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME batch_text_blackbox
    COMMAND batch_text_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}")
  set_tests_properties(batch_text_blackbox PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  # T33: ordered messages and nested message batches (text segments first).
  add_executable(messages_blackbox_tests tests/messages_blackbox_tests.cpp)
  target_link_libraries(messages_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(messages_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME messages_blackbox
    COMMAND messages_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}")
  set_tests_properties(messages_blackbox PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  add_executable(embedding_blackbox_tests tests/embedding_blackbox_tests.cpp)
  target_link_libraries(embedding_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(embedding_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME embedding_blackbox
    COMMAND embedding_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}")
  set_tests_properties(embedding_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  # T10: API key authentication unit tests and real-service black-box tests.
  # The black-box test uses the same read-only Gemma Core ML package and
  # official reference vectors; GHOSTANE_TEST_CACHE_DIR may point at a warm
  # cache and GHOSTANE_TEST_HOME at a writable isolated HOME.
  add_executable(http_auth_tests tests/http_auth_tests.cpp)
  target_link_libraries(http_auth_tests PRIVATE ghostane_core)
  target_compile_options(http_auth_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME http_auth COMMAND http_auth_tests)

  add_executable(http_auth_blackbox_tests tests/http_auth_blackbox_tests.cpp)
  target_link_libraries(http_auth_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(http_auth_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME http_auth_blackbox
    COMMAND http_auth_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}")
  set_tests_properties(http_auth_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  # T14: read-only official EmbeddingGemma 2 safetensors checkpoint for native
  # raw-weight conversion tests; override with -DGHOSTANE_GEMMA_SAFETENSORS_DIR
  # or the GHOSTANE_GEMMA_SAFETENSORS_DIR environment variable.
  set(GHOSTANE_GEMMA_SAFETENSORS_DIR "" CACHE PATH "Read-only official EmbeddingGemma 2 safetensors checkpoint directory for tests")
  add_executable(gemma_safetensors_blackbox_tests tests/gemma_safetensors_blackbox_tests.cpp)
  target_link_libraries(gemma_safetensors_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_safetensors_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_safetensors_blackbox
    COMMAND gemma_safetensors_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_SAFETENSORS_DIR}>,${GHOSTANE_GEMMA_SAFETENSORS_DIR},$ENV{GHOSTANE_GEMMA_SAFETENSORS_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}")
  set_tests_properties(gemma_safetensors_blackbox PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  # T15: read-only high-precision EmbeddingGemma 2 GGUF files (F16 and BF16)
  # for native GGUF import tests; override with -DGHOSTANE_GEMMA_GGUF_F16 /
  # -DGHOSTANE_GEMMA_GGUF_BF16 or the matching environment variables.
  set(GHOSTANE_GEMMA_GGUF_F16 "" CACHE FILEPATH "Read-only EmbeddingGemma 2 F16 GGUF for T15 tests")
  set(GHOSTANE_GEMMA_GGUF_BF16 "" CACHE FILEPATH "Read-only EmbeddingGemma 2 BF16 GGUF for T15 tests")
  set(GHOSTANE_GEMMA_GGUF_F32 "" CACHE FILEPATH "Read-only EmbeddingGemma 2 F32 GGUF (derived high-precision source) for T53a tests")
  set(GHOSTANE_GEMMA_GGUF_Q8_0 "" CACHE FILEPATH "Read-only EmbeddingGemma 2 Q8_0 GGUF for T16a tests")
  set(GHOSTANE_GEMMA_GGUF_Q4_K_M "" CACHE FILEPATH "Read-only EmbeddingGemma 2 Q4_K_M GGUF for T16b tests")
  set(GHOSTANE_GEMMA_GGUF_Q5_K_M "" CACHE FILEPATH "Read-only EmbeddingGemma 2 Q5_K_M GGUF for T16b tests")
  set(GHOSTANE_GEMMA_GGUF_Q6_K "" CACHE FILEPATH "Read-only EmbeddingGemma 2 Q6_K GGUF for T16b tests")
  set(GHOSTANE_GEMMA_GGUF_Q3_K_M "" CACHE FILEPATH "Read-only EmbeddingGemma 2 Q3_K_M GGUF for T16b mixed-type tests")
  set(GHOSTANE_GEMMA_GGUF_Q2_K "" CACHE FILEPATH "Read-only EmbeddingGemma 2 Q2_K GGUF for T16b mixed-type tests")
  set(GHOSTANE_GEMMA_GGUF_Q4_K_M_MIX_Q8_0 "" CACHE FILEPATH "Read-only EmbeddingGemma 2 Q4_K_M mixed with Q8_0 GGUF for T16b tests")
  set(GHOSTANE_GEMMA_Q8_0_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/t16a_reference/references/q8_0")
  set(GHOSTANE_GEMMA_K_QUANT_REFERENCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/tools/t16b_reference/references")
  add_executable(gemma_gguf_blackbox_tests tests/gemma_gguf_blackbox_tests.cpp)
  target_link_libraries(gemma_gguf_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_gguf_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_gguf_blackbox
    COMMAND gemma_gguf_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_F16}>,${GHOSTANE_GEMMA_GGUF_F16},$ENV{GHOSTANE_GEMMA_GGUF_F16}>"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_BF16}>,${GHOSTANE_GEMMA_GGUF_BF16},$ENV{GHOSTANE_GEMMA_GGUF_BF16}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json")
  set_tests_properties(gemma_gguf_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T53a: high-precision F32 GGUF source (llama-quantize F32 conversion of the
  # read-only F16 source; F32 embedding table + F32 graph weights with one F16
  # per_layer_model_proj tensor). Gated by the official high-precision reference.
  add_test(NAME gemma_gguf_f32_blackbox
    COMMAND ${CMAKE_COMMAND} -E env
            "GHOSTANE_GGUF_F32=$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_F32}>,${GHOSTANE_GEMMA_GGUF_F32},$ENV{GHOSTANE_GEMMA_GGUF_F32}>"
            $<TARGET_FILE:gemma_gguf_blackbox_tests> $<TARGET_FILE:ghost-ane-embed>
            "" ""
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json")
  set_tests_properties(gemma_gguf_f32_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  add_test(NAME gemma_q8_0_blackbox
    COMMAND gemma_gguf_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            ""
            ""
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_Q8_0}>,${GHOSTANE_GEMMA_GGUF_Q8_0},$ENV{GHOSTANE_GEMMA_GGUF_Q8_0}>"
            "${GHOSTANE_GEMMA_Q8_0_REFERENCE_DIR}")
  set_tests_properties(gemma_q8_0_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T16b: real K-quant GGUF sources (Q4_K_M/Q5_K_M/Q6_K plus mixed Q2_K/Q3_K/Q8_0
  # layouts), each paired with its independent same-source FP32 dequant reference.
  add_test(NAME gemma_k_quant_blackbox
    COMMAND gemma_gguf_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "" ""
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json"
            "" ""
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_Q4_K_M}>,${GHOSTANE_GEMMA_GGUF_Q4_K_M},$ENV{GHOSTANE_GEMMA_GGUF_Q4_K_M}>"
            "${GHOSTANE_GEMMA_K_QUANT_REFERENCE_ROOT}/q4_k_m"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_Q5_K_M}>,${GHOSTANE_GEMMA_GGUF_Q5_K_M},$ENV{GHOSTANE_GEMMA_GGUF_Q5_K_M}>"
            "${GHOSTANE_GEMMA_K_QUANT_REFERENCE_ROOT}/q5_k_m"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_Q6_K}>,${GHOSTANE_GEMMA_GGUF_Q6_K},$ENV{GHOSTANE_GEMMA_GGUF_Q6_K}>"
            "${GHOSTANE_GEMMA_K_QUANT_REFERENCE_ROOT}/q6_k"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_Q3_K_M}>,${GHOSTANE_GEMMA_GGUF_Q3_K_M},$ENV{GHOSTANE_GEMMA_GGUF_Q3_K_M}>"
            "${GHOSTANE_GEMMA_K_QUANT_REFERENCE_ROOT}/q3_k_m"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_Q2_K}>,${GHOSTANE_GEMMA_GGUF_Q2_K},$ENV{GHOSTANE_GEMMA_GGUF_Q2_K}>"
            "${GHOSTANE_GEMMA_K_QUANT_REFERENCE_ROOT}/q2_k"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_Q4_K_M_MIX_Q8_0}>,${GHOSTANE_GEMMA_GGUF_Q4_K_M_MIX_Q8_0},$ENV{GHOSTANE_GEMMA_GGUF_Q4_K_M_MIX_Q8_0}>"
            "${GHOSTANE_GEMMA_K_QUANT_REFERENCE_ROOT}/q4_k_m_mix_q8_0")
  set_tests_properties(gemma_k_quant_blackbox PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)

  # T16c: read-only Unsloth Dynamic (UD) mixed-precision GGUFs (per-tensor
  # K-quant/Q8_0/BF16/F32 and IQ4_NL/IQ4_XS layouts), each paired with its
  # independent same-source CPU FP32 dequantization reference.
  set(GHOSTANE_GEMMA_GGUF_UD_Q4_K_XL "" CACHE FILEPATH "Read-only EmbeddingGemma 2 UD-Q4_K_XL GGUF for T16c tests")
  set(GHOSTANE_GEMMA_GGUF_UD_Q5_K_XL "" CACHE FILEPATH "Read-only EmbeddingGemma 2 UD-Q5_K_XL GGUF for T16c tests")
  set(GHOSTANE_GEMMA_GGUF_UD_Q6_K_XL "" CACHE FILEPATH "Read-only EmbeddingGemma 2 UD-Q6_K_XL GGUF for T16c tests")
  set(GHOSTANE_GEMMA_GGUF_UD_IQ4_K_XL "" CACHE FILEPATH "Read-only EmbeddingGemma 2 UD-IQ4_K_XL mixed GGUF for T16c tests")
  set(GHOSTANE_GEMMA_UD_REFERENCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/tools/t16c_reference/references")
  add_test(NAME gemma_ud_mixed_blackbox
    COMMAND gemma_gguf_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "" ""
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json"
            "" ""
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_UD_Q4_K_XL}>,${GHOSTANE_GEMMA_GGUF_UD_Q4_K_XL},$ENV{GHOSTANE_GEMMA_GGUF_UD_Q4_K_XL}>"
            "${GHOSTANE_GEMMA_UD_REFERENCE_ROOT}/ud_q4_k_xl"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_UD_Q5_K_XL}>,${GHOSTANE_GEMMA_GGUF_UD_Q5_K_XL},$ENV{GHOSTANE_GEMMA_GGUF_UD_Q5_K_XL}>"
            "${GHOSTANE_GEMMA_UD_REFERENCE_ROOT}/ud_q5_k_xl"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_UD_Q6_K_XL}>,${GHOSTANE_GEMMA_GGUF_UD_Q6_K_XL},$ENV{GHOSTANE_GEMMA_GGUF_UD_Q6_K_XL}>"
            "${GHOSTANE_GEMMA_UD_REFERENCE_ROOT}/ud_q6_k_xl"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_UD_IQ4_K_XL}>,${GHOSTANE_GEMMA_GGUF_UD_IQ4_K_XL},$ENV{GHOSTANE_GEMMA_GGUF_UD_IQ4_K_XL}>"
            "${GHOSTANE_GEMMA_UD_REFERENCE_ROOT}/ud_iq4_k_xl")
  set_tests_properties(gemma_ud_mixed_blackbox PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)


  # T54c1: EmbeddingGemma 2 GGUF text pack paired with companion vision/audio
  # media packages (read-only external media source, real process CLI/HTTP).
  set(GHOSTANE_T54C1_MEDIA_DIR "" CACHE PATH "Read-only EmbeddingGemma 2 GGUF companion media source dir for T54c1")
  add_executable(gemma_gguf_media_blackbox_tests tests/gemma_gguf_media_blackbox_tests.cpp)
  target_link_libraries(gemma_gguf_media_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_gguf_media_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_gguf_media_blackbox
    COMMAND gemma_gguf_media_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_BF16}>,${GHOSTANE_GEMMA_GGUF_BF16},$ENV{GHOSTANE_GEMMA_GGUF_BF16}>"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_GGUF_Q8_0}>,${GHOSTANE_GEMMA_GGUF_Q8_0},$ENV{GHOSTANE_GEMMA_GGUF_Q8_0}>"
            "$<IF:$<BOOL:${GHOSTANE_T54C1_MEDIA_DIR}>,${GHOSTANE_T54C1_MEDIA_DIR},$ENV{GHOSTANE_T54C1_MEDIA_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54c1_reference/references"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/audio")
  set_tests_properties(gemma_gguf_media_blackbox PROPERTIES TIMEOUT 7200 SKIP_RETURN_CODE 77)
  # T17: read-only MLX affine quantized EmbeddingGemma 2 sources manifest generated
  # by tools/t17_reference/build_mlx_sources.py; override with
  # -DGHOSTANE_GEMMA_MLX_SOURCES_MANIFEST or the matching environment variable.
  set(GHOSTANE_GEMMA_MLX_SOURCES_MANIFEST "" CACHE FILEPATH "T17 MLX affine sources manifest.json for blackbox tests")
  add_executable(gemma_mlx_blackbox_tests tests/gemma_mlx_blackbox_tests.cpp)
  target_link_libraries(gemma_mlx_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_mlx_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_mlx_blackbox
    COMMAND gemma_mlx_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_MLX_SOURCES_MANIFEST}>,${GHOSTANE_GEMMA_MLX_SOURCES_MANIFEST},$ENV{GHOSTANE_GEMMA_MLX_SOURCES_MANIFEST}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json")
  set_tests_properties(gemma_mlx_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)

  # T18a: read-only MLX MXFP4/MXFP8 quantized EmbeddingGemma 2 sources manifest
  # generated by tools/t18a_reference/build_mlx_sources.py; override with
  # -DGHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST or the matching environment variable.
  set(GHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST "" CACHE FILEPATH "T18a MLX MXFP sources manifest.json for blackbox tests")
  add_executable(gemma_mlx_mxfp_blackbox_tests tests/gemma_mlx_mxfp_blackbox_tests.cpp)
  target_link_libraries(gemma_mlx_mxfp_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_mlx_mxfp_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_mlx_mxfp_blackbox
    COMMAND gemma_mlx_mxfp_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST}>,${GHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST},$ENV{GHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json")
  set_tests_properties(gemma_mlx_mxfp_blackbox PROPERTIES TIMEOUT 5400 SKIP_RETURN_CODE 77)

  # T18b: read-only MLX NVFP4 quantized EmbeddingGemma 2 sources manifest
  # generated by tools/t18b_reference/build_mlx_sources.py; override with
  # -DGHOSTANE_GEMMA_MLX_NVFP4_SOURCES_MANIFEST or the matching environment variable.
  set(GHOSTANE_GEMMA_MLX_NVFP4_SOURCES_MANIFEST "" CACHE FILEPATH "T18b MLX NVFP4 sources manifest.json for blackbox tests")
  add_executable(gemma_mlx_nvfp4_blackbox_tests tests/gemma_mlx_nvfp4_blackbox_tests.cpp)
  target_link_libraries(gemma_mlx_nvfp4_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_mlx_nvfp4_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_mlx_nvfp4_blackbox
    COMMAND gemma_mlx_nvfp4_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_MLX_NVFP4_SOURCES_MANIFEST}>,${GHOSTANE_GEMMA_MLX_NVFP4_SOURCES_MANIFEST},$ENV{GHOSTANE_GEMMA_MLX_NVFP4_SOURCES_MANIFEST}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json")
  set_tests_properties(gemma_mlx_nvfp4_blackbox PROPERTIES TIMEOUT 5400 SKIP_RETURN_CODE 77)

  # T27: WeMM MLX affine text-pack unit tests (config parsing, T17 decoder
  # reuse, tensor validation and source_dtype IndexSignature isolation).
  add_executable(wemm_mlx_source_tests tests/wemm_mlx_source_tests.cpp)
  target_link_libraries(wemm_mlx_source_tests PRIVATE ghostane_core)
  target_compile_options(wemm_mlx_source_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(wemm_mlx_source_tests PRIVATE GHOSTANE_T17_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/gemma_mlx_affine_reference.json")
  add_test(NAME wemm_mlx_source COMMAND wemm_mlx_source_tests)

  # T53b1: WeMM MLX MXFP4/MXFP8 shared-decoder, mixed-plan, rejection and
  # source_dtype cache/IndexSignature isolation unit tests (synthetic only).
  add_executable(wemm_mlx_mxfp_source_tests tests/wemm_mlx_mxfp_source_tests.cpp)
  target_link_libraries(wemm_mlx_mxfp_source_tests PRIVATE ghostane_core)
  target_compile_options(wemm_mlx_mxfp_source_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(wemm_mlx_mxfp_source_tests PRIVATE GHOSTANE_T18A_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/gemma_mlx_mxfp_reference.json")
  add_test(NAME wemm_mlx_mxfp_source COMMAND wemm_mlx_mxfp_source_tests)

  # T53b2: WeMM MLX NVFP4 shared-decoder, global_scale, mixed-plan,
  # rejection and source_dtype cache/IndexSignature isolation unit tests
  # (synthetic only; reuses the T18b NVFP4 reference fixture).
  add_executable(wemm_mlx_nvfp4_source_tests tests/wemm_mlx_nvfp4_source_tests.cpp)
  target_link_libraries(wemm_mlx_nvfp4_source_tests PRIVATE ghostane_core)
  target_compile_options(wemm_mlx_nvfp4_source_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(wemm_mlx_nvfp4_source_tests PRIVATE GHOSTANE_T18B_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/gemma_mlx_nvfp4_reference.json")
  add_test(NAME wemm_mlx_nvfp4_source COMMAND wemm_mlx_nvfp4_source_tests)

  # T26: pure C++ unit tests for WeMM GGUF text-pack import (no model/ANE).
  add_executable(wemm_gguf_source_tests tests/wemm_gguf_source_tests.cpp)
  target_link_libraries(wemm_gguf_source_tests PRIVATE ghostane_core)
  target_compile_options(wemm_gguf_source_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_gguf_source COMMAND wemm_gguf_source_tests)

  # T44b: pure C++ unit tests for the WeMM audio GGUF projection resource
  # importer (metadata/config validation, 244-tensor mapping, decode reuse,
  # diagnostics and provenance metadata). No model/ANE or real process needed.
  add_executable(wemm_gguf_audio_tests tests/wemm_gguf_audio_tests.cpp)
  target_link_libraries(wemm_gguf_audio_tests PRIVATE ghostane_core)
  target_compile_options(wemm_gguf_audio_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_gguf_audio COMMAND wemm_gguf_audio_tests)

  # T44b offline audio tower reference check (no ANE, no real service process):
  # loads the read-only official audio GGUF + language pack tokenizer and
  # replays the T41 official PyTorch FP32 audio reference cases. Skips (77) when
  # the external read-only GGUF paths are not supplied.
  set(GHOSTANE_T44B_AUDIO_GGUF "" CACHE FILEPATH "T44b read-only official WeMM audio.gguf for offline/unit tests")
  set(GHOSTANE_T44B_LANGUAGE_GGUF "" CACHE FILEPATH "T44b read-only WeMM GGUF language pack for offline tests")
  add_executable(wemm_gguf_audio_offline_tests tests/wemm_gguf_audio_offline_tests.cpp)
  target_link_libraries(wemm_gguf_audio_offline_tests PRIVATE ghostane_core)
  target_compile_options(wemm_gguf_audio_offline_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_gguf_audio_offline
    COMMAND wemm_gguf_audio_offline_tests
            "$<IF:$<BOOL:${GHOSTANE_T44B_AUDIO_GGUF}>,${GHOSTANE_T44B_AUDIO_GGUF},$ENV{GHOSTANE_T44B_AUDIO_GGUF}>"
            "$<IF:$<BOOL:${GHOSTANE_T44B_LANGUAGE_GGUF}>,${GHOSTANE_T44B_LANGUAGE_GGUF},$ENV{GHOSTANE_T44B_LANGUAGE_GGUF}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_audio_reference/audio")
  set_tests_properties(wemm_gguf_audio_offline PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  # T54b: pure C++ tests for WeMM GGUF dual companion mounting (CLI
  # --mmproj + --audio-mmproj rules and read-only companion validation).
  # No engine process or private ANE work is executed.
  add_executable(wemm_gguf_companion_tests tests/wemm_gguf_companion_tests.cpp)
  target_link_libraries(wemm_gguf_companion_tests PRIVATE ghostane_core)
  target_compile_options(wemm_gguf_companion_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_gguf_companion COMMAND wemm_gguf_companion_tests)

  # T54b real-process blackbox acceptance for WeMM GGUF dual companion
  # mounting (vision clip mmproj + audio.gguf on one text pack). External
  # read-only GGUF inputs are supplied via cache variables or env; missing
  # inputs skip with exit code 77. Checked-in official references/fixtures
  # are resolved from the compile-time tools directory.
  set(GHOSTANE_T54B_BF16_GGUF "" CACHE FILEPATH "T54b read-only WeMM GGUF language-BF16.gguf")
  set(GHOSTANE_T54B_Q6K_GGUF "" CACHE FILEPATH "T54b read-only WeMM GGUF language-Q6_K.gguf")
  set(GHOSTANE_T54B_VISION_GGUF "" CACHE FILEPATH "T54b read-only WeMM vision mmproj.gguf")
  set(GHOSTANE_T54B_AUDIO_GGUF "" CACHE FILEPATH "T54b read-only WeMM audio.gguf")
  set(GHOSTANE_T54B_BLACKBOX_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for T54b blackbox tests")
  add_executable(wemm_gguf_companion_blackbox_tests tests/wemm_gguf_companion_blackbox_tests.cpp)
  target_link_libraries(wemm_gguf_companion_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_gguf_companion_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(wemm_gguf_companion_blackbox_tests PRIVATE
    GHOSTANE_T54B_TOOLS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tools")
  add_test(NAME wemm_gguf_companion_blackbox
    COMMAND wemm_gguf_companion_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_T54B_BF16_GGUF}>,${GHOSTANE_T54B_BF16_GGUF},$ENV{GHOSTANE_T54B_BF16_GGUF}>"
            "$<IF:$<BOOL:${GHOSTANE_T54B_Q6K_GGUF}>,${GHOSTANE_T54B_Q6K_GGUF},$ENV{GHOSTANE_T54B_Q6K_GGUF}>"
            "$<IF:$<BOOL:${GHOSTANE_T54B_VISION_GGUF}>,${GHOSTANE_T54B_VISION_GGUF},$ENV{GHOSTANE_T54B_VISION_GGUF}>"
            "$<IF:$<BOOL:${GHOSTANE_T54B_AUDIO_GGUF}>,${GHOSTANE_T54B_AUDIO_GGUF},$ENV{GHOSTANE_T54B_AUDIO_GGUF}>"
            "$<IF:$<BOOL:${GHOSTANE_T54B_BLACKBOX_CACHE_DIR}>,${GHOSTANE_T54B_BLACKBOX_CACHE_DIR},$ENV{GHOSTANE_T54B_BLACKBOX_CACHE_DIR}>")
  set_tests_properties(wemm_gguf_companion_blackbox PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)

  # T44b real-process blackbox acceptance for the WeMM audio GGUF resource
  # paired with a WeMM GGUF language pack. Skips (77) when inputs are absent.
  set(GHOSTANE_T44B_BLACKBOX_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache for T44b blackbox tests")
  add_executable(wemm_gguf_audio_blackbox_tests tests/wemm_gguf_audio_blackbox_tests.cpp)
  target_link_libraries(wemm_gguf_audio_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_gguf_audio_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_gguf_audio_blackbox
    COMMAND wemm_gguf_audio_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_T44B_LANGUAGE_GGUF}>,${GHOSTANE_T44B_LANGUAGE_GGUF},$ENV{GHOSTANE_T44B_LANGUAGE_GGUF}>"
            "$<IF:$<BOOL:${GHOSTANE_T44B_AUDIO_GGUF}>,${GHOSTANE_T44B_AUDIO_GGUF},$ENV{GHOSTANE_T44B_AUDIO_GGUF}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_audio_reference/audio"
            "$<IF:$<BOOL:${GHOSTANE_T44B_BLACKBOX_CACHE_DIR}>,${GHOSTANE_T44B_BLACKBOX_CACHE_DIR},$ENV{GHOSTANE_T44B_BLACKBOX_CACHE_DIR}>")
  set_tests_properties(wemm_gguf_audio_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T27: real-process WeMM MLX affine text-pack blackbox acceptance. Sources
  # manifest generated by tools/t27_reference/build_mlx_sources.py; override
  # with -DGHOSTANE_WEMM_MLX_SOURCES_MANIFEST or the matching env variable.
  set(GHOSTANE_WEMM_MLX_SOURCES_MANIFEST "" CACHE FILEPATH "T27 WeMM MLX affine sources manifest.json for blackbox tests")
  add_executable(wemm_mlx_blackbox_tests tests/wemm_mlx_blackbox_tests.cpp)
  target_link_libraries(wemm_mlx_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_mlx_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_mlx_blackbox
    COMMAND wemm_mlx_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_WEMM_MLX_SOURCES_MANIFEST}>,${GHOSTANE_WEMM_MLX_SOURCES_MANIFEST},$ENV{GHOSTANE_WEMM_MLX_SOURCES_MANIFEST}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json")
  set_tests_properties(wemm_mlx_blackbox PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)

  # T53b1: real-process WeMM MLX MXFP4/MXFP8/mixed text-pack blackbox
  # acceptance. Sources manifest generated by tools/t53b1_reference/
  # build_mlx_sources.py; override with -DGHOSTANE_WEMM_MLX_MXFP_SOURCES_MANIFEST
  # or the matching environment variable. Missing manifest/reference -> SKIP 77.
  set(GHOSTANE_WEMM_MLX_MXFP_SOURCES_MANIFEST "" CACHE FILEPATH "T53b1 WeMM MLX MXFP sources manifest.json for blackbox tests")
  add_executable(wemm_mlx_mxfp_blackbox_tests tests/wemm_mlx_mxfp_blackbox_tests.cpp)
  target_link_libraries(wemm_mlx_mxfp_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_mlx_mxfp_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_mlx_mxfp_blackbox
    COMMAND wemm_mlx_mxfp_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_WEMM_MLX_MXFP_SOURCES_MANIFEST}>,${GHOSTANE_WEMM_MLX_MXFP_SOURCES_MANIFEST},$ENV{GHOSTANE_WEMM_MLX_MXFP_SOURCES_MANIFEST}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json")
  set_tests_properties(wemm_mlx_mxfp_blackbox PROPERTIES TIMEOUT 5400 SKIP_RETURN_CODE 77)

  # T53b2: real-process WeMM MLX NVFP4/mixed text-pack blackbox acceptance
  # (plain nvfp4 group scales, nvfp4+global_scale, mixed overrides). Sources
  # manifest generated by tools/t53b2_reference/build_mlx_sources.py; override
  # with -DGHOSTANE_WEMM_MLX_NVFP4_SOURCES_MANIFEST or the matching env var.
  # Missing manifest/reference -> SKIP 77.
  set(GHOSTANE_WEMM_MLX_NVFP4_SOURCES_MANIFEST "" CACHE FILEPATH "T53b2 WeMM MLX NVFP4 sources manifest.json for blackbox tests")
  add_executable(wemm_mlx_nvfp4_blackbox_tests tests/wemm_mlx_nvfp4_blackbox_tests.cpp)
  target_link_libraries(wemm_mlx_nvfp4_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_mlx_nvfp4_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_mlx_nvfp4_blackbox
    COMMAND wemm_mlx_nvfp4_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_WEMM_MLX_NVFP4_SOURCES_MANIFEST}>,${GHOSTANE_WEMM_MLX_NVFP4_SOURCES_MANIFEST},$ENV{GHOSTANE_WEMM_MLX_NVFP4_SOURCES_MANIFEST}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json")
  set_tests_properties(wemm_mlx_nvfp4_blackbox PROPERTIES TIMEOUT 5400 SKIP_RETURN_CODE 77)

  # T26: WeMM-Embedding-Omni-0.9B GGUF text-pack real-process blackbox.
  # Sources manifest + same-source CPU FP32 reference JSON are external
  # read-only caches; missing inputs skip explicitly with exit code 77.
  set(GHOSTANE_WEMM_GGUF_SOURCES_MANIFEST "" CACHE FILEPATH "T26 WeMM GGUF sources manifest.json for blackbox tests")
  add_executable(wemm_gguf_blackbox_tests tests/wemm_gguf_blackbox_tests.cpp)
  target_link_libraries(wemm_gguf_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_gguf_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_gguf_blackbox
    COMMAND wemm_gguf_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_WEMM_GGUF_SOURCES_MANIFEST}>,${GHOSTANE_WEMM_GGUF_SOURCES_MANIFEST},$ENV{GHOSTANE_WEMM_GGUF_SOURCES_MANIFEST}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json")
  set_tests_properties(wemm_gguf_blackbox PROPERTIES TIMEOUT 7200 SKIP_RETURN_CODE 77)

  add_executable(gemma_cache_blackbox_tests tests/gemma_cache_blackbox_tests.cpp)
  target_link_libraries(gemma_cache_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_cache_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_cache_blackbox
    COMMAND gemma_cache_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}")
  set_tests_properties(gemma_cache_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  # T13b: independent offline pre-packaging (--pack-only) unit and real-process
  # black-box acceptance tests.
  add_executable(pack_only_tests tests/pack_only_tests.cpp)
  target_link_libraries(pack_only_tests PRIVATE ghostane_core)
  target_compile_options(pack_only_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME pack_only COMMAND pack_only_tests)

  add_executable(pack_only_blackbox_tests tests/pack_only_blackbox_tests.cpp)
  target_link_libraries(pack_only_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(pack_only_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME pack_only_blackbox
    COMMAND pack_only_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}")
  set_tests_properties(pack_only_blackbox PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  add_executable(gemma_vision_blackbox_tests tests/gemma_vision_blackbox_tests.cpp)
  target_link_libraries(gemma_vision_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_vision_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_vision_blackbox
    COMMAND gemma_vision_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images")
  set_tests_properties(gemma_vision_blackbox PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

  # T35: interleaved multi-image documents (flat ordered parts, messages content
  # segments, multi-group batches, mixed flat batches and length buckets).
  add_executable(multi_image_blackbox_tests tests/multi_image_blackbox_tests.cpp)
  target_link_libraries(multi_image_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(multi_image_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME multi_image_blackbox
    COMMAND multi_image_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_multi_image_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_multi_image_reference/images")
  set_tests_properties(multi_image_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)

  # T07: EmbeddingGemma 2 long-text length buckets, -c/--ctx-size and --allow-truncate.
  add_executable(gemma_long_text_blackbox_tests tests/gemma_long_text_blackbox_tests.cpp)
  target_link_libraries(gemma_long_text_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_long_text_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_long_text_blackbox
    COMMAND gemma_long_text_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}")
  set_tests_properties(gemma_long_text_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)
  add_executable(gemma_video_blackbox_tests tests/gemma_video_blackbox_tests.cpp)
  target_link_libraries(gemma_video_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(gemma_video_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME gemma_video_blackbox
    COMMAND gemma_video_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_video_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_video_reference/videos")
  set_tests_properties(gemma_video_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)

  add_executable(ane_quant_tests tests/ane_quant_tests.cpp)
  target_link_libraries(ane_quant_tests PRIVATE ghostane_core)
  target_compile_options(ane_quant_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME ane_quant COMMAND ane_quant_tests)

  add_executable(ane_quant_auto_tests tests/ane_quant_auto_tests.cpp)
  target_link_libraries(ane_quant_auto_tests PRIVATE ghostane_core)
  target_compile_options(ane_quant_auto_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(ane_quant_auto_tests PRIVATE
    GHOSTANE_T32_RECORDS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/docs/evidence/t32-records")
  add_test(NAME ane_quant_auto COMMAND ane_quant_auto_tests)

  # T53c: Core ML --ane-quant auto across fp16/w8a16/w8a8/w4a16 pure unit
  # tests (source/device scoping, rejection, fallback, explicit precedence,
  # cache/signature isolation and replayable records).
  add_executable(ane_quant_coreml_auto_tests tests/ane_quant_coreml_auto_tests.cpp)
  target_link_libraries(ane_quant_coreml_auto_tests PRIVATE ghostane_core)
  target_compile_options(ane_quant_coreml_auto_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(ane_quant_coreml_auto_tests PRIVATE
    GHOSTANE_T53C_RECORDS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/docs/evidence/t53c-records")
  add_test(NAME ane_quant_coreml_auto COMMAND ane_quant_coreml_auto_tests)

  # T53d: pure C++ unit checks for WeMM private ANE multi-profile --ane-quant auto.
  add_executable(wemm_ane_quant_auto_tests tests/wemm_ane_quant_auto_tests.cpp)
  target_link_libraries(wemm_ane_quant_auto_tests PRIVATE ghostane_core)
  target_compile_options(wemm_ane_quant_auto_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_ane_quant_auto COMMAND wemm_ane_quant_auto_tests)

  add_executable(ane_w8a16_tests tests/ane_w8a16_tests.cpp)
  target_link_libraries(ane_w8a16_tests PRIVATE ghostane_core)
  target_compile_options(ane_w8a16_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME ane_w8a16 COMMAND ane_w8a16_tests)

  add_executable(ane_w8a8_tests tests/ane_w8a8_tests.cpp)
  target_link_libraries(ane_w8a8_tests PRIVATE ghostane_core)
  target_compile_options(ane_w8a8_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME ane_w8a8 COMMAND ane_w8a8_tests)
  add_executable(ane_w4a16_tests tests/ane_w4a16_tests.cpp)
  target_link_libraries(ane_w4a16_tests PRIVATE ghostane_core)
  target_compile_options(ane_w4a16_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME ane_w4a16 COMMAND ane_w4a16_tests)

  add_executable(pooling_blackbox_tests tests/pooling_blackbox_tests.cpp)
  target_link_libraries(pooling_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(pooling_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME pooling_blackbox
    COMMAND pooling_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "${WEMM_REFERENCE_DIR}")
  set_tests_properties(pooling_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  add_executable(ane_quant_blackbox_tests tests/ane_quant_blackbox_tests.cpp)
  target_link_libraries(ane_quant_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(ane_quant_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME ane_quant_blackbox
    COMMAND ane_quant_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "${WEMM_REFERENCE_DIR}")
  set_tests_properties(ane_quant_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T32: explicit --ane-quant auto real-process acceptance on the EmbeddingGemma 2
  # Core ML path (default original vs auto fallback/selection, replayable records,
  # public entry reporting, cache/IndexSignature isolation). An optional warm Core
  # ML cache clone supplies the default-original entry; auto's new requested_quant
  # cache key is compiled once by the first auto run and reused by the rest.
  set(GHOSTANE_T32_TEST_CACHE_DIR "" CACHE PATH "Warm Core ML cache clone reused by T32 auto blackbox tests")
  add_executable(ane_quant_auto_blackbox_tests tests/ane_quant_auto_blackbox_tests.cpp)
  target_link_libraries(ane_quant_auto_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(ane_quant_auto_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME ane_quant_auto_blackbox
    COMMAND ane_quant_auto_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "$<IF:$<BOOL:${GHOSTANE_T32_TEST_CACHE_DIR}>,${GHOSTANE_T32_TEST_CACHE_DIR},$ENV{GHOSTANE_T32_TEST_CACHE_DIR}>")
  set_tests_properties(ane_quant_auto_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T53c: real-process Core ML auto across fp16/w8a16/w8a8/w4a16 on the official
  # read-only safetensors source plus honest prebuilt-package fallback. Optional
  # warm Core ML cache clone supplies previously compiled explicit/auto-fp16
  # entries; new auto low-bit entries compile once and are reused warm.
  set(GHOSTANE_T53C_TEST_CACHE_DIR "" CACHE PATH "Warm Core ML cache clone reused by T53c Core ML auto blackbox tests")
  set(GHOSTANE_T53C_PREBUILT_COREML_DIR "" CACHE PATH "Prebuilt EmbeddingGemma 2 Core ML package directory used by T53c honest-range checks")
  add_executable(ane_quant_coreml_auto_blackbox_tests tests/ane_quant_coreml_auto_blackbox_tests.cpp)
  target_link_libraries(ane_quant_coreml_auto_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(ane_quant_coreml_auto_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(ane_quant_coreml_auto_blackbox_tests PRIVATE
    GHOSTANE_T53C_RECORDS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/docs/evidence/t53c-records")
  add_test(NAME ane_quant_coreml_auto_blackbox
    COMMAND ane_quant_coreml_auto_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_SAFETENSORS_DIR}>,${GHOSTANE_GEMMA_SAFETENSORS_DIR},$ENV{GHOSTANE_GEMMA_SAFETENSORS_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t31a_reference/references/w4a16-cpu-fp32-dequantized"
            "$<IF:$<BOOL:${GHOSTANE_T53C_PREBUILT_COREML_DIR}>,${GHOSTANE_T53C_PREBUILT_COREML_DIR},$ENV{GHOSTANE_T53C_PREBUILT_COREML_DIR}>"
            "$<IF:$<BOOL:${GHOSTANE_T53C_TEST_CACHE_DIR}>,${GHOSTANE_T53C_TEST_CACHE_DIR},$ENV{GHOSTANE_T53C_TEST_CACHE_DIR}>")
  set_tests_properties(ane_quant_coreml_auto_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T12: shared offline self-check CLI contract and real Gemma Core ML / ANE
  # golden-vector self-check acceptance. The optional warm compiled Core ML
  # cache directory is cloned/reused read-only by tests; model and golden
  # reference directories are always read-only inputs.
  set(GHOSTANE_OFFLINE_SELFCHECK_TEST_CACHE_DIR "" CACHE PATH "Warm compiled Core ML cache directory reused by T12 Gemma self-check tests")
  add_executable(selfcheck_cli_tests tests/selfcheck_cli_tests.cpp)
  target_link_libraries(selfcheck_cli_tests PRIVATE ghostane_core)
  target_compile_options(selfcheck_cli_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME selfcheck_cli COMMAND selfcheck_cli_tests)

  add_executable(offline_selfcheck_tests tests/offline_selfcheck_tests.cpp)
  target_link_libraries(offline_selfcheck_tests PRIVATE ghostane_core)
  target_compile_options(offline_selfcheck_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME offline_selfcheck
    COMMAND offline_selfcheck_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "${GHOSTANE_GEMMA_EMBEDDING_REFERENCE_DIR}"
            "$<IF:$<BOOL:${GHOSTANE_OFFLINE_SELFCHECK_TEST_CACHE_DIR}>,${GHOSTANE_OFFLINE_SELFCHECK_TEST_CACHE_DIR},$ENV{GHOSTANE_OFFLINE_SELFCHECK_TEST_CACHE_DIR}>")
  set_tests_properties(offline_selfcheck PROPERTIES TIMEOUT 1500 SKIP_RETURN_CODE 77)

  add_executable(instance_alias_tests tests/instance_alias_tests.cpp)
  target_link_libraries(instance_alias_tests PRIVATE ghostane_core)
  target_compile_options(instance_alias_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME instance_alias COMMAND instance_alias_tests)

  # T04: real dual-process instance binding/alias black-box acceptance.
  add_executable(instance_alias_blackbox_tests tests/instance_alias_blackbox_tests.cpp)
  target_link_libraries(instance_alias_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(instance_alias_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME instance_alias_blackbox
    COMMAND instance_alias_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>")
  set_tests_properties(instance_alias_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  set_tests_properties(instance_alias_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  add_executable(modality_preload_tests tests/modality_preload_tests.cpp)
  target_link_libraries(modality_preload_tests PRIVATE ghostane_core)
  target_compile_options(modality_preload_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME modality_preload COMMAND modality_preload_tests)

  set(GHOSTANE_GEMMA_AUDIO_MODEL_DIR "" CACHE PATH "Read-only EmbeddingGemma 2 audio package model directory for T39a tests")
  add_executable(preload_blackbox_tests tests/preload_blackbox_tests.cpp)
  target_link_libraries(preload_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(preload_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME preload_blackbox
    COMMAND preload_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_AUDIO_MODEL_DIR}>,${GHOSTANE_GEMMA_AUDIO_MODEL_DIR},$ENV{GHOSTANE_GEMMA_AUDIO_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/audio")
  set_tests_properties(preload_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  # T39b: idle unload and on-demand reload of media modality towers.
  add_executable(modality_idle_tests tests/modality_idle_tests.cpp)
  target_link_libraries(modality_idle_tests PRIVATE ghostane_core)
  target_compile_options(modality_idle_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME modality_idle COMMAND modality_idle_tests)

  add_executable(idle_unload_blackbox_tests tests/idle_unload_blackbox_tests.cpp)
  target_link_libraries(idle_unload_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(idle_unload_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME idle_unload_blackbox
    COMMAND idle_unload_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_AUDIO_MODEL_DIR}>,${GHOSTANE_GEMMA_AUDIO_MODEL_DIR},$ENV{GHOSTANE_GEMMA_AUDIO_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/audio")
  set_tests_properties(idle_unload_blackbox PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)

  # T54d: cross-family WeMM private-ANE modality tower reload acceptance
  # (lazy default + --preload-modalities alias, idle release, reload, mixed
  # requests, concurrency, memory and text continuity).
  set(GHOSTANE_WEMM_MODEL_DIR "" CACHE PATH "Read-only official WeMM-Embedding-Omni-0.9B model directory for T54d blackbox tests")
  set(GHOSTANE_T54D_WEMM_CACHE_DIR "" CACHE PATH "Writable prepared-weight cache directory for T54d WeMM blackbox tests")
  add_executable(wemm_tower_reload_blackbox_tests tests/wemm_tower_reload_blackbox_tests.cpp)
  target_link_libraries(wemm_tower_reload_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(wemm_tower_reload_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wemm_tower_reload_blackbox
    COMMAND wemm_tower_reload_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_WEMM_MODEL_DIR}>,${GHOSTANE_WEMM_MODEL_DIR},$ENV{GHOSTANE_WEMM_MODEL_DIR}>"
            "$<IF:$<BOOL:${GHOSTANE_T54D_WEMM_CACHE_DIR}>,${GHOSTANE_T54D_WEMM_CACHE_DIR},$ENV{GHOSTANE_T54D_WEMM_CACHE_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools")
  set_tests_properties(wemm_tower_reload_blackbox PROPERTIES TIMEOUT 1800 SKIP_RETURN_CODE 77)

  # T38: real-service shared multimodal context, -c/--allow-truncate and mixed
  # official-reference acceptance. Reuses read-only vision/audio model sources
  # and private cloned warm caches; skips when model/reference inputs are absent.
  add_executable(shared_media_context_blackbox_tests tests/shared_media_context_blackbox_tests.cpp)
  target_link_libraries(shared_media_context_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(shared_media_context_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME shared_media_context_blackbox
    COMMAND shared_media_context_blackbox_tests $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_AUDIO_MODEL_DIR}>,${GHOSTANE_GEMMA_AUDIO_MODEL_DIR},$ENV{GHOSTANE_GEMMA_AUDIO_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_shared_media_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/audio"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_shared_media_reference/videos")
  set_tests_properties(shared_media_context_blackbox PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)

  # T54a1: cross-model interleaved input order and offline media limits.
  add_executable(interleaved_order_offline_limits_blackbox_tests tests/interleaved_order_offline_limits_blackbox_tests.cpp)
  target_link_libraries(interleaved_order_offline_limits_blackbox_tests PRIVATE ghostane_core)
  target_compile_options(interleaved_order_offline_limits_blackbox_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME interleaved_order_gemma_blackbox
    COMMAND interleaved_order_offline_limits_blackbox_tests gemma $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_COREML_DIR}>,${GHOSTANE_GEMMA_COREML_DIR},$ENV{GHOSTANE_GEMMA_COREML_DIR}>"
            "$<IF:$<BOOL:${GHOSTANE_GEMMA_AUDIO_MODEL_DIR}>,${GHOSTANE_GEMMA_AUDIO_MODEL_DIR},$ENV{GHOSTANE_GEMMA_AUDIO_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/t54a1_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_shared_media_reference/references/google-embeddinggemma-2"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_vision_reference/images"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/gemma_audio_reference/audio")
  set_tests_properties(interleaved_order_gemma_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)
  add_test(NAME interleaved_order_wemm_blackbox
    COMMAND interleaved_order_offline_limits_blackbox_tests wemm $<TARGET_FILE:ghost-ane-embed>
            "$<IF:$<BOOL:${WEMM_MODEL_DIR}>,${WEMM_MODEL_DIR},$ENV{WEMM_MODEL_DIR}>"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_vision_reference/images"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/wemm_audio_reference/audio"
            "$<IF:$<BOOL:${WEMM_INTERLEAVE_TEST_CACHE_DIR}>,${WEMM_INTERLEAVE_TEST_CACHE_DIR},$ENV{GHOSTANE_WEMM_INTERLEAVE_TEST_CACHE_DIR}>")
  set_tests_properties(interleaved_order_wemm_blackbox PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)

  add_executable(coreai_cache_tests tests/coreai_cache_tests.cpp)
  target_link_libraries(coreai_cache_tests PRIVATE ghostane_core)
  target_compile_options(coreai_cache_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME coreai_cache COMMAND coreai_cache_tests $<TARGET_FILE:ghost-ane-embed>)
  set_tests_properties(coreai_cache PROPERTIES TIMEOUT 120)

endif()
