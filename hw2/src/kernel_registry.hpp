#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "cl_common.hpp"
#include "gpu/detail/kernels.hpp"

namespace gpu::detail {

class CompiledKernel {
public:
    CompiledKernel(ClProgramH program, ClKernelH kernel) noexcept
        : program_(std::move(program)), kernel_(std::move(kernel)) {}

    cl_kernel get() const noexcept { return kernel_.get(); }
    std::mutex& launch_mutex() noexcept { return mutex_; }

private:
    ClProgramH program_;
    ClKernelH kernel_;
    std::mutex mutex_;
};

class KernelRegistry {
public:
    KernelRegistry(cl_context context, cl_device_id device) noexcept
        : context_(context), device_(device) {}

    std::shared_ptr<CompiledKernel> get(const KernelSource& source, const std::string& defines,
                                        bool needs_fp64);

private:
    std::shared_ptr<CompiledKernel> build(const KernelSource& source, const std::string& defines,
                                          bool needs_fp64) const;

    cl_context context_;
    cl_device_id device_;
    std::mutex mutex_;
    std::unordered_map<std::string, std::shared_ptr<CompiledKernel>> cache_;
};

}  // namespace gpu::detail
