#pragma once

#include <array>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace gpu::detail {

class DeviceMemory;

struct NDRange {
    std::size_t dims;
    std::size_t size[2];
    explicit NDRange(std::size_t x) : dims(1), size{x, 1} {}
    NDRange(std::size_t x, std::size_t y) : dims(2), size{x, y} {}
};

class KernelArg {
public:
    enum class Kind { Buffer, Scalar, Local };

    static KernelArg buffer(const DeviceMemory& memory) {
        KernelArg a;
        a.kind_ = Kind::Buffer;
        a.memory_ = &memory;
        return a;
    }

    template <class T>
    static KernelArg scalar(T value) {
        static_assert(std::is_arithmetic_v<T>, "scalar kernel argument must be arithmetic");
        static_assert(sizeof(T) <= kMaxScalarBytes, "scalar kernel argument is too large");
        KernelArg a;
        a.kind_ = Kind::Scalar;
        a.size_ = sizeof(T);
        std::memcpy(a.data_.data(), &value, sizeof(T));
        return a;
    }

    static KernelArg local(std::size_t bytes) {
        KernelArg a;
        a.kind_ = Kind::Local;
        a.size_ = bytes;
        return a;
    }

    Kind kind() const noexcept { return kind_; }
    const DeviceMemory* memory() const noexcept { return memory_; }
    std::size_t size() const noexcept { return size_; }
    const void* data() const noexcept { return data_.data(); }

private:
    static constexpr std::size_t kMaxScalarBytes = 16;
    KernelArg() = default;

    Kind kind_ = Kind::Scalar;
    const DeviceMemory* memory_ = nullptr;
    std::size_t size_ = 0;
    std::array<unsigned char, kMaxScalarBytes> data_{};
};

}  // namespace gpu::detail
