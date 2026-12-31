cmake_minimum_required(VERSION 3.15)
project(skippy-gpu-benchmark LANGUAGES CXX)

set(GGML_INCLUDE_DIR "" CACHE PATH "Headers of the ggml that the runtime ships")
# The tool must start on a PC without the Visual C++ redistributable.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")

add_executable(skippy-gpu-benchmark membench-fingerprint.cpp)
target_compile_features(skippy-gpu-benchmark PRIVATE cxx_std_17)
target_include_directories(skippy-gpu-benchmark PRIVATE "${GGML_INCLUDE_DIR}")
target_link_libraries(skippy-gpu-benchmark PRIVATE ${CMAKE_DL_LIBS})
if(MINGW)
    target_link_options(skippy-gpu-benchmark PRIVATE -static)
endif()
