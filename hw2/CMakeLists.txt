cmake_minimum_required(VERSION 3.16)
project(gpu_hw LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(GPU_HW_BUILD_TESTS "Build GoogleTest correctness tests" ON)
option(GPU_HW_BUILD_BENCHMARKS "Build Google Benchmark load tests" ON)

if(MSVC)
    set(GPU_HW_WARNINGS /W4 /utf-8)
else()
    set(GPU_HW_WARNINGS -Wall -Wextra -Wpedantic)
endif()


find_package(OpenCL REQUIRED)

add_library(gpu STATIC
    src/context.cpp
    src/device_memory.cpp
    src/kernel_registry.cpp)
target_include_directories(gpu PUBLIC include PRIVATE src)
target_link_libraries(gpu PRIVATE OpenCL::OpenCL)
target_compile_options(gpu PRIVATE ${GPU_HW_WARNINGS})

add_executable(demo examples/demo.cpp)
target_link_libraries(demo PRIVATE gpu)
target_compile_options(demo PRIVATE ${GPU_HW_WARNINGS})


if(GPU_HW_BUILD_TESTS OR GPU_HW_BUILD_BENCHMARKS)
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
endif()

if(GPU_HW_BUILD_TESTS)
    find_package(GTest CONFIG QUIET)
    if(NOT GTest_FOUND)
        message(STATUS "GoogleTest not found in system, fetching v1.15.2")
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_Declare(googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz)
        FetchContent_MakeAvailable(googletest)
    endif()

    enable_testing()
    add_executable(gpu_tests tests/test_ops.cpp tests/test_infra.cpp)
    target_include_directories(gpu_tests PRIVATE common tests)
    target_link_libraries(gpu_tests PRIVATE gpu GTest::gtest_main)
    target_compile_options(gpu_tests PRIVATE ${GPU_HW_WARNINGS})
    add_test(NAME gpu_tests COMMAND gpu_tests)
endif()

if(GPU_HW_BUILD_BENCHMARKS)
    find_package(benchmark 1.8 CONFIG QUIET)
    if(NOT benchmark_FOUND)
        message(STATUS "Google Benchmark >= 1.8 not found in system, fetching v1.9.1")
        set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
        set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
        set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(benchmark
            URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz)
        FetchContent_MakeAvailable(benchmark)
    endif()

    add_executable(gpu_bench bench/bench_ops.cpp)
    target_include_directories(gpu_bench PRIVATE common)
    target_link_libraries(gpu_bench PRIVATE gpu benchmark::benchmark)
    target_compile_options(gpu_bench PRIVATE ${GPU_HW_WARNINGS})
endif()
