#pragma once

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#ifndef CL_SILENCE_DEPRECATION
#define CL_SILENCE_DEPRECATION
#endif

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <string>
#include <utility>

#include "gpu/error.hpp"

namespace gpu::detail {

inline const char* cl_error_name(cl_int code) noexcept {
    switch (code) {
#define GPU_CL_CASE(x) \
    case x:            \
        return #x;
        GPU_CL_CASE(CL_DEVICE_NOT_FOUND)
        GPU_CL_CASE(CL_DEVICE_NOT_AVAILABLE)
        GPU_CL_CASE(CL_COMPILER_NOT_AVAILABLE)
        GPU_CL_CASE(CL_MEM_OBJECT_ALLOCATION_FAILURE)
        GPU_CL_CASE(CL_OUT_OF_RESOURCES)
        GPU_CL_CASE(CL_OUT_OF_HOST_MEMORY)
        GPU_CL_CASE(CL_BUILD_PROGRAM_FAILURE)
        GPU_CL_CASE(CL_INVALID_VALUE)
        GPU_CL_CASE(CL_INVALID_DEVICE_TYPE)
        GPU_CL_CASE(CL_INVALID_PLATFORM)
        GPU_CL_CASE(CL_INVALID_DEVICE)
        GPU_CL_CASE(CL_INVALID_CONTEXT)
        GPU_CL_CASE(CL_INVALID_COMMAND_QUEUE)
        GPU_CL_CASE(CL_INVALID_MEM_OBJECT)
        GPU_CL_CASE(CL_INVALID_BUFFER_SIZE)
        GPU_CL_CASE(CL_INVALID_PROGRAM)
        GPU_CL_CASE(CL_INVALID_PROGRAM_EXECUTABLE)
        GPU_CL_CASE(CL_INVALID_KERNEL_NAME)
        GPU_CL_CASE(CL_INVALID_KERNEL)
        GPU_CL_CASE(CL_INVALID_ARG_INDEX)
        GPU_CL_CASE(CL_INVALID_ARG_VALUE)
        GPU_CL_CASE(CL_INVALID_ARG_SIZE)
        GPU_CL_CASE(CL_INVALID_KERNEL_ARGS)
        GPU_CL_CASE(CL_INVALID_WORK_DIMENSION)
        GPU_CL_CASE(CL_INVALID_WORK_GROUP_SIZE)
        GPU_CL_CASE(CL_INVALID_WORK_ITEM_SIZE)
        GPU_CL_CASE(CL_INVALID_GLOBAL_WORK_SIZE)
#undef GPU_CL_CASE
        default:
            return "unknown OpenCL error";
    }
}

inline void cl_check(cl_int code, const char* what) {
    if (code != CL_SUCCESS) {
        throw GpuError(std::string(what) + " failed: " + cl_error_name(code) + " (" +
                       std::to_string(code) + ")");
    }
}

// RAII-обёртка
template <class Handle, class Releaser>
class ClHandle {
public:
    ClHandle() noexcept = default;
    explicit ClHandle(Handle h) noexcept : handle_(h) {}
    ~ClHandle() { reset(); }

    ClHandle(const ClHandle&) = delete;
    ClHandle& operator=(const ClHandle&) = delete;
    ClHandle(ClHandle&& other) noexcept : handle_(std::exchange(other.handle_, Handle{})) {}
    ClHandle& operator=(ClHandle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, Handle{});
        }
        return *this;
    }

    Handle get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return handle_ != Handle{}; }

    void reset() noexcept {
        if (handle_ != Handle{}) {
            Releaser::release(handle_);
            handle_ = Handle{};
        }
    }

private:
    Handle handle_{};
};

struct ContextReleaser { static void release(cl_context h) noexcept { clReleaseContext(h); } };
struct QueueReleaser   { static void release(cl_command_queue h) noexcept { clReleaseCommandQueue(h); } };
struct MemReleaser     { static void release(cl_mem h) noexcept { clReleaseMemObject(h); } };
struct ProgramReleaser { static void release(cl_program h) noexcept { clReleaseProgram(h); } };
struct KernelReleaser  { static void release(cl_kernel h) noexcept { clReleaseKernel(h); } };

using ClContextH = ClHandle<cl_context, ContextReleaser>;
using ClQueueH = ClHandle<cl_command_queue, QueueReleaser>;
using ClMemH = ClHandle<cl_mem, MemReleaser>;
using ClProgramH = ClHandle<cl_program, ProgramReleaser>;
using ClKernelH = ClHandle<cl_kernel, KernelReleaser>;

}  // namespace gpu::detail