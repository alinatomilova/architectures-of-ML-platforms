#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "gpu/detail/kernel_arg.hpp"
#include "gpu/detail/kernels.hpp"

namespace gpu::detail {

class Context {
public:
    Context(const std::string& vendor, unsigned device_index);
    ~Context();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    void launch(const KernelSource& kernel, const std::string& defines, bool needs_fp64,
                const NDRange& global, const NDRange& local,
                const std::vector<KernelArg>& args);

    void finish();

    const std::string& device_name() const noexcept;
    std::size_t max_work_group_size() const noexcept;
    bool supports_fp64() const noexcept;

    static std::vector<std::string> list_devices();

    struct Impl;
    Impl& impl() noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpu::detail
