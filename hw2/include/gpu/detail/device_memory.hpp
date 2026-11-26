#pragma once

#include <cstddef>
#include <memory>

namespace gpu::detail {

class Context;

class DeviceMemory {
public:
    DeviceMemory() noexcept;
    DeviceMemory(std::shared_ptr<Context> ctx, std::size_t bytes);
    ~DeviceMemory();

    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;
    DeviceMemory(DeviceMemory&&) noexcept;
    DeviceMemory& operator=(DeviceMemory&&) noexcept;

    std::size_t bytes() const noexcept { return bytes_; }
    bool valid() const noexcept { return impl_ != nullptr; }
    const std::shared_ptr<Context>& context() const noexcept { return ctx_; }

    void write(const void* src, std::size_t bytes);
    void read(void* dst, std::size_t bytes) const;

    struct Impl;
    const Impl* impl() const noexcept { return impl_.get(); }

private:
    std::shared_ptr<Context> ctx_;
    std::unique_ptr<Impl> impl_;
    std::size_t bytes_ = 0;
};

}  // namespace gpu::detail
