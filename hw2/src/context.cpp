#include "gpu/detail/context.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

#include "context_impl.hpp"
#include "device_memory_impl.hpp"

namespace gpu::detail {

namespace {

struct DeviceEntry {
    cl_platform_id platform;
    cl_device_id device;
    std::string platform_name;
    std::string vendor;
    std::string name;
};

void trim_nul(std::string& s) {
    while (!s.empty() && s.back() == '\0') {
        s.pop_back();
    }
}

std::string platform_string(cl_platform_id platform, cl_platform_info what) {
    std::size_t size = 0;
    cl_check(clGetPlatformInfo(platform, what, 0, nullptr, &size), "clGetPlatformInfo");
    std::string s(size, '\0');
    cl_check(clGetPlatformInfo(platform, what, size, s.data(), nullptr), "clGetPlatformInfo");
    trim_nul(s);
    return s;
}

std::string device_string(cl_device_id device, cl_device_info what) {
    std::size_t size = 0;
    cl_check(clGetDeviceInfo(device, what, 0, nullptr, &size), "clGetDeviceInfo");
    std::string s(size, '\0');
    cl_check(clGetDeviceInfo(device, what, size, s.data(), nullptr), "clGetDeviceInfo");
    trim_nul(s);
    return s;
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::vector<DeviceEntry> enumerate_gpus() {
    std::vector<DeviceEntry> result;

    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0) {
        return result;
    }
    std::vector<cl_platform_id> platforms(platform_count);
    cl_check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");

    for (cl_platform_id platform : platforms) {
        cl_uint device_count = 0;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count) != CL_SUCCESS ||
            device_count == 0) {
            continue;
        }
        std::vector<cl_device_id> devices(device_count);
        cl_check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, device_count, devices.data(), nullptr),
                 "clGetDeviceIDs");
        const std::string platform_name = platform_string(platform, CL_PLATFORM_NAME);
        const std::string vendor = platform_string(platform, CL_PLATFORM_VENDOR);
        for (cl_device_id device : devices) {
            result.push_back({platform, device, platform_name, vendor,
                              device_string(device, CL_DEVICE_NAME)});
        }
    }
    return result;
}

std::string describe(const DeviceEntry& e) { return e.platform_name + " / " + e.name; }

ClContextH make_context(cl_platform_id platform, cl_device_id device) {
    const cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0};
    cl_int err = CL_SUCCESS;
    ClContextH ctx(clCreateContext(props, 1, &device, nullptr, nullptr, &err));
    cl_check(err, "clCreateContext");
    return ctx;
}

ClQueueH make_queue(cl_context context, cl_device_id device) {
    cl_int err = CL_SUCCESS;
    ClQueueH queue(clCreateCommandQueue(context, device, 0, &err));
    cl_check(err, "clCreateCommandQueue");
    return queue;
}

}  // namespace

Context::Impl::Impl(cl_platform_id platform, cl_device_id dev, std::string name)
    : device(dev),
      device_name(std::move(name)),
      context(make_context(platform, dev)),
      queue(make_queue(context.get(), dev)),
      registry(context.get(), dev) {
    cl_check(clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_work_group_size),
                             &max_work_group_size, nullptr),
             "clGetDeviceInfo(CL_DEVICE_MAX_WORK_GROUP_SIZE)");
    cl_device_fp_config fp_config = 0;
    fp64 = clGetDeviceInfo(dev, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp_config), &fp_config,
                           nullptr) == CL_SUCCESS &&
           fp_config != 0;
}

Context::Context(const std::string& vendor, unsigned device_index) {
    const std::vector<DeviceEntry> all = enumerate_gpus();
    const std::string needle = to_lower(vendor);

    std::vector<const DeviceEntry*> matches;
    for (const DeviceEntry& e : all) {
        const std::string haystack = to_lower(e.platform_name + ' ' + e.vendor + ' ' + e.name);
        if (needle.empty() || haystack.find(needle) != std::string::npos) {
            matches.push_back(&e);
        }
    }

    if (device_index >= matches.size()) {
        std::ostringstream msg;
        msg << "No OpenCL GPU found for vendor '" << vendor << "', index " << device_index << ".";
        if (all.empty()) {
            msg << " No OpenCL GPU devices are available at all (check drivers / ICD).";
        } else {
            msg << " Available devices:";
            for (const DeviceEntry& e : all) {
                msg << "\n  " << describe(e);
            }
        }
        throw GpuError(msg.str());
    }

    const DeviceEntry& chosen = *matches[device_index];
    impl_ = std::make_unique<Impl>(chosen.platform, chosen.device, chosen.name);
}

Context::~Context() = default;

void Context::launch(const KernelSource& kernel, const std::string& defines, bool needs_fp64,
                     const NDRange& global, const NDRange& local,
                     const std::vector<KernelArg>& args) {
    if (needs_fp64 && !impl_->fp64) {
        throw GpuError("Device '" + impl_->device_name +
                       "' does not support double precision (cl_khr_fp64)");
    }
    if (global.dims != local.dims) {
        throw std::invalid_argument("Context::launch: global/local dimensions differ");
    }

    const std::shared_ptr<CompiledKernel> compiled =
        impl_->registry.get(kernel, defines, needs_fp64);

    std::lock_guard<std::mutex> lock(compiled->launch_mutex());
    cl_uint index = 0;
    for (const KernelArg& arg : args) {
        switch (arg.kind()) {
            case KernelArg::Kind::Buffer: {
                const cl_mem mem = arg.memory()->impl()->mem.get();
                cl_check(clSetKernelArg(compiled->get(), index, sizeof(cl_mem), &mem),
                         "clSetKernelArg(buffer)");
                break;
            }
            case KernelArg::Kind::Scalar:
                cl_check(clSetKernelArg(compiled->get(), index, arg.size(), arg.data()),
                         "clSetKernelArg(scalar)");
                break;
            case KernelArg::Kind::Local:
                cl_check(clSetKernelArg(compiled->get(), index, arg.size(), nullptr),
                         "clSetKernelArg(local)");
                break;
        }
        ++index;
    }

    cl_check(clEnqueueNDRangeKernel(impl_->queue.get(), compiled->get(),
                                    static_cast<cl_uint>(global.dims), nullptr, global.size,
                                    local.size, 0, nullptr, nullptr),
             (std::string("clEnqueueNDRangeKernel(") + kernel.name + ")").c_str());
}

void Context::finish() { cl_check(clFinish(impl_->queue.get()), "clFinish"); }

const std::string& Context::device_name() const noexcept { return impl_->device_name; }
std::size_t Context::max_work_group_size() const noexcept { return impl_->max_work_group_size; }
bool Context::supports_fp64() const noexcept { return impl_->fp64; }

std::vector<std::string> Context::list_devices() {
    std::vector<std::string> names;
    for (const DeviceEntry& e : enumerate_gpus()) {
        names.push_back(describe(e) + " (" + e.vendor + ")");
    }
    return names;
}

}  // namespace gpu::detail
