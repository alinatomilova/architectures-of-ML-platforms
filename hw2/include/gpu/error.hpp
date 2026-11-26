#pragma once
#include <stdexcept>

namespace gpu {

class GpuError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

}  // namespace gpu
