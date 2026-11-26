cmake_minimum_required(VERSION 3.16)
project(gpu_hw LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCL REQUIRED)

add_library(gpu STATIC
    src/context.cpp
    src/device_memory.cpp
    src/kernel_registry.cpp)
target_include_directories(gpu PUBLIC include PRIVATE src)
target_link_libraries(gpu PRIVATE OpenCL::OpenCL)

if(MSVC)
    target_compile_options(gpu PRIVATE /W4 /utf-8)
else()
    target_compile_options(gpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(demo examples/demo.cpp)
target_link_libraries(demo PRIVATE gpu)
if(MSVC)
    target_compile_options(demo PRIVATE /W4 /utf-8)
else()
    target_compile_options(demo PRIVATE -Wall -Wextra -Wpedantic)
endif()