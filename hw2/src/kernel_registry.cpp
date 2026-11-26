#include "kernel_registry.hpp"

#include <vector>

namespace gpu::detail {

namespace {

std::string build_log(cl_program program, cl_device_id device) {
    std::size_t size = 0;
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size) !=
            CL_SUCCESS ||
        size == 0) {
        return {};
    }
    std::string log(size, '\0');
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr) !=
        CL_SUCCESS) {
        return {};
    }
    while (!log.empty() && log.back() == '\0') {
        log.pop_back();
    }
    return log;
}

}  // namespace

std::shared_ptr<CompiledKernel> KernelRegistry::get(const KernelSource& source,
                                                    const std::string& defines, bool needs_fp64) {
    std::string key = source.name;
    key += '\n';
    key += needs_fp64 ? "fp64\n" : "";
    key += defines;

    std::lock_guard<std::mutex> lock(mutex_);
    if (auto it = cache_.find(key); it != cache_.end()) {
        return it->second;
    }
    auto kernel = build(source, defines, needs_fp64);
    cache_.emplace(std::move(key), kernel);
    return kernel;
}

std::shared_ptr<CompiledKernel> KernelRegistry::build(const KernelSource& source,
                                                      const std::string& defines,
                                                      bool needs_fp64) const {
    std::string text;
    if (needs_fp64) {
        text += "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n";
    }
    text += defines;
    text += source.code;

    const char* text_ptr = text.c_str();
    const std::size_t text_len = text.size();

    cl_int err = CL_SUCCESS;
    ClProgramH program(clCreateProgramWithSource(context_, 1, &text_ptr, &text_len, &err));
    cl_check(err, "clCreateProgramWithSource");

    err = clBuildProgram(program.get(), 1, &device_, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw GpuError(std::string("Build of kernel '") + source.name + "' failed: " +
                       cl_error_name(err) + "\n--- defines ---\n" + defines +
                       "--- build log ---\n" + build_log(program.get(), device_));
    }

    ClKernelH kernel(clCreateKernel(program.get(), source.name, &err));
    cl_check(err, "clCreateKernel");
    return std::make_shared<CompiledKernel>(std::move(program), std::move(kernel));
}

}  // namespace gpu::detail
