#pragma once

#include <cstddef>
#include <string>

#include "cl_common.hpp"
#include "gpu/detail/context.hpp"
#include "kernel_registry.hpp"

namespace gpu::detail {

struct Context::Impl {
    Impl(cl_platform_id platform, cl_device_id device, std::string name);

    cl_device_id device;
    std::string device_name;
    std::size_t max_work_group_size = 0;
    bool fp64 = false;
    ClContextH context;
    ClQueueH queue;
    KernelRegistry registry;
};

}  // namespace gpu::detail
