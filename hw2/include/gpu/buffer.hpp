#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpu/detail/context.hpp"
#include "gpu/detail/device_memory.hpp"
#include "gpu/types.hpp"

namespace gpu {

template <class T>
class GPUBuffer {
    static_assert(is_supported_v<T>, "GPUBuffer supports only int32_t, float and double");

public:
    using value_type = T;

    GPUBuffer() = default;

    GPUBuffer(std::shared_ptr<detail::Context> ctx, std::size_t count)
        : memory_(std::move(ctx), count * sizeof(T)), size_(count) {}

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    void load(const T* host, std::size_t count) {
        if (count != size_) {
            throw std::invalid_argument("GPUBuffer::load: size mismatch");
        }
        memory_.write(host, count * sizeof(T));
    }
    void load(const std::vector<T>& host) { load(host.data(), host.size()); }

    void store(T* host, std::size_t count) const {
        if (count != size_) {
            throw std::invalid_argument("GPUBuffer::store: size mismatch");
        }
        memory_.read(host, count * sizeof(T));
    }
    std::vector<T> store() const {
        std::vector<T> result(size_);
        if (size_ != 0) {
            memory_.read(result.data(), size_ * sizeof(T));
        }
        return result;
    }

    const detail::DeviceMemory& memory() const noexcept { return memory_; }
    const std::shared_ptr<detail::Context>& context() const noexcept { return memory_.context(); }

private:
    detail::DeviceMemory memory_;
    std::size_t size_ = 0;
};

}  // namespace gpu
