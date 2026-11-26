#pragma once

#include "cl_common.hpp"
#include "gpu/detail/device_memory.hpp"

namespace gpu::detail {

struct DeviceMemory::Impl {
    ClMemH mem;
};

}  // namespace gpu::detail
