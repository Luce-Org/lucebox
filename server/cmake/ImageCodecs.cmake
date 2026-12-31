# JPEG and PNG decoders behind common/vision/image_decode: libjpeg-turbo from
# its pinned release archive, lodepng from two files at a pinned commit. License
# texts are in ImageCodecs.NOTICES.md and the libjpeg-turbo archive.
include_guard(GLOBAL)

include(ExternalProject)

# DOWNLOAD_EXTRACT_TIMESTAMP exists from CMake 3.24; older releases would read
# it as part of URL_HASH.
set(IMAGE_CODEC_EXTRACT_TIMESTAMP)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(IMAGE_CODEC_EXTRACT_TIMESTAMP DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
endif()

set(LUCE_IMAGE_CODECS_CACHE_DIR "" CACHE PATH
    "Optional persistent directory to cache downloaded image codec sources")
set(_luce_jpeg_download_dir_arg)
if(LUCE_IMAGE_CODECS_CACHE_DIR)
    file(MAKE_DIRECTORY "${LUCE_IMAGE_CODECS_CACHE_DIR}")
    set(_luce_jpeg_download_dir_arg DOWNLOAD_DIR "${LUCE_IMAGE_CODECS_CACHE_DIR}")
endif()

set(IMAGE_CODEC_JPEG_PREFIX ${CMAKE_CURRENT_BINARY_DIR}/libjpeg-turbo-prefix)
set(IMAGE_CODEC_JPEG_ARCHIVE_NAME jpeg)
if(MSVC OR CMAKE_C_SIMULATE_ID STREQUAL "MSVC")
    set(IMAGE_CODEC_JPEG_ARCHIVE_NAME jpeg-static)
endif()
set(IMAGE_CODEC_JPEG_ARCHIVE
    ${IMAGE_CODEC_JPEG_PREFIX}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}${IMAGE_CODEC_JPEG_ARCHIVE_NAME}${CMAKE_STATIC_LIBRARY_SUFFIX})
file(MAKE_DIRECTORY ${IMAGE_CODEC_JPEG_PREFIX}/include)
set(_luce_jpeg_cmake_args
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX=${IMAGE_CODEC_JPEG_PREFIX}
    -DCMAKE_INSTALL_LIBDIR=lib
    -DENABLE_SHARED=OFF
    -DENABLE_STATIC=ON
    -DWITH_TOOLS=OFF
    -DWITH_TESTS=OFF
    -DWITH_SIMD=OFF
    -DWITH_TURBOJPEG=OFF)
if(WIN32)
    # Match the parent MSVC runtime library for the active configuration:
    # default to MultiThreadedDLL (/MD) unless CMAKE_MSVC_RUNTIME_LIBRARY
    # resolves to a static (/MT) runtime.
    set(_luce_jpeg_crt_lib "${CMAKE_MSVC_RUNTIME_LIBRARY}")
    if(NOT _luce_jpeg_crt_lib)
        set(_luce_jpeg_crt_lib "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
    list(APPEND _luce_jpeg_cmake_args
        "-DWITH_CRT_DLL=$<IF:$<OR:$<STREQUAL:${_luce_jpeg_crt_lib},MultiThreadedDLL>,$<STREQUAL:${_luce_jpeg_crt_lib},MultiThreadedDebugDLL>>,ON,OFF>")
    unset(_luce_jpeg_crt_lib)
endif()
if(CMAKE_C_COMPILER_LAUNCHER)
    list(APPEND _luce_jpeg_cmake_args
        "-DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}")
endif()
include(ProcessorCount)
ProcessorCount(_luce_jpeg_jobs)
if(NOT _luce_jpeg_jobs OR _luce_jpeg_jobs LESS 1)
    set(_luce_jpeg_jobs 4)
elseif(_luce_jpeg_jobs GREATER 8)
    set(_luce_jpeg_jobs 8)
endif()
ExternalProject_Add(libjpeg_turbo_external
    URL https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz
    URL_HASH SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
    ${_luce_jpeg_download_dir_arg}
    ${IMAGE_CODEC_EXTRACT_TIMESTAMP}
    CMAKE_ARGS ${_luce_jpeg_cmake_args}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --parallel ${_luce_jpeg_jobs}
    BUILD_BYPRODUCTS ${IMAGE_CODEC_JPEG_ARCHIVE})
unset(_luce_jpeg_jobs)
unset(_luce_jpeg_cmake_args)
unset(_luce_jpeg_download_dir_arg)
add_library(image_codec_jpeg STATIC IMPORTED GLOBAL)
set_target_properties(image_codec_jpeg PROPERTIES
    IMPORTED_LOCATION ${IMAGE_CODEC_JPEG_ARCHIVE}
    INTERFACE_INCLUDE_DIRECTORIES ${IMAGE_CODEC_JPEG_PREFIX}/include)
add_dependencies(image_codec_jpeg libjpeg_turbo_external)

# lodepng has no release archives and GitHub's commit archives are not
# byte-stable, so fetch its two files at a pinned commit (raw files are) and
# check each against its hash. Retried with backoff and a hash-verified CDN
# fallback because raw.githubusercontent.com transiently rate-limits bursts
# of concurrent CI runners.
set(IMAGE_CODEC_PNG_COMMIT ed6fe5825c6a4fbb7f58ab35a4231c7543cd452a)
if(LUCE_IMAGE_CODECS_CACHE_DIR)
    set(IMAGE_CODEC_PNG_DIR ${LUCE_IMAGE_CODECS_CACHE_DIR}/lodepng-${IMAGE_CODEC_PNG_COMMIT})
else()
    set(IMAGE_CODEC_PNG_DIR ${CMAKE_CURRENT_BINARY_DIR}/lodepng-${IMAGE_CODEC_PNG_COMMIT})
endif()
string(MD5 _luce_png_tmp_tag "${CMAKE_CURRENT_BINARY_DIR}")
foreach(entry
        "lodepng.cpp=d98e1f40d303c1038a096ebf93b413a565a91cf2c72b9d2fa5c625c4279c3cb6"
        "lodepng.h=23c27abb06883ed98184d16d0b20771b526dca1e8e13236c2397316769c0dc8b")
    string(REPLACE "=" ";" entry "${entry}")
    list(GET entry 0 file)
    list(GET entry 1 hash)
    set(target ${IMAGE_CODEC_PNG_DIR}/${file})
    set(tmp_target "${IMAGE_CODEC_PNG_DIR}/.${file}.${_luce_png_tmp_tag}.tmp")
    set(have "")
    set(status "")
    set(_luce_png_urls
        "https://raw.githubusercontent.com/lvandeve/lodepng/${IMAGE_CODEC_PNG_COMMIT}/${file}"
        "https://cdn.jsdelivr.net/gh/lvandeve/lodepng@${IMAGE_CODEC_PNG_COMMIT}/${file}")
    file(MAKE_DIRECTORY "${IMAGE_CODEC_PNG_DIR}")
    foreach(backoff_sec IN ITEMS 0 1 2 4 8)
        if(EXISTS "${target}")
            file(SHA256 "${target}" have)
            if(have STREQUAL hash)
                break()
            endif()
            set(have "")
        endif()
        if(backoff_sec GREATER 0)
            message(STATUS "lodepng: retrying ${file} in ${backoff_sec}s (last status: ${status})")
            execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep ${backoff_sec})
        endif()
        foreach(url IN LISTS _luce_png_urls)
            file(REMOVE "${tmp_target}")
            file(DOWNLOAD "${url}" "${tmp_target}"
                TLS_VERIFY ON
                INACTIVITY_TIMEOUT 30
                TIMEOUT 60
                STATUS status)
            list(GET status 0 status_code)
            if(status_code EQUAL 0 AND EXISTS "${tmp_target}")
                file(SHA256 "${tmp_target}" have)
                if(have STREQUAL hash)
                    file(RENAME "${tmp_target}" "${target}" RESULT _rename_err)
                    if(NOT _rename_err STREQUAL "0")
                        set(status "rename failed: ${_rename_err}")
                        set(have "")
                        file(REMOVE "${tmp_target}")
                    endif()
                    break()
                endif()
                set(status "SHA256 mismatch from ${url}: got ${have}")
                set(have "")
            endif()
            file(REMOVE "${tmp_target}")
        endforeach()
        set(have "")
        if(EXISTS "${target}")
            file(SHA256 "${target}" have)
            if(have STREQUAL hash)
                break()
            endif()
        endif()
    endforeach()
    unset(_luce_png_urls)
    unset(_rename_err)
    unset(status_code)
    set(have "")
    if(EXISTS "${target}")
        file(SHA256 "${target}" have)
    endif()
    if(NOT have STREQUAL hash)
        message(FATAL_ERROR "lodepng: could not fetch ${file} with SHA256 ${hash} (${status})")
    endif()
endforeach()
unset(_luce_png_tmp_tag)
add_library(image_codec_png STATIC ${IMAGE_CODEC_PNG_DIR}/lodepng.cpp)
target_include_directories(image_codec_png PUBLIC ${IMAGE_CODEC_PNG_DIR})

# Expose the original JPEG notices for production installation after the
# dependency build has downloaded its hash-verified source archive.
ExternalProject_Get_Property(libjpeg_turbo_external SOURCE_DIR)
set(IMAGE_CODEC_JPEG_SOURCE_DIR "${SOURCE_DIR}")
unset(SOURCE_DIR)
