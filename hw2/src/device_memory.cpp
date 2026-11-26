#include "gpu/detail/device_memory.hpp"

#include <stdexcept>

#include "context_impl.hpp"
#include "device_memory_impl.hpp"

namespace gpu::detail {

DeviceMemory::DeviceMemory() noexcept = default;
DeviceMemory::~DeviceMemory() = default;
DeviceMemory::DeviceMemory(DeviceMemory&&) noexcept = default;
DeviceMemory& DeviceMemory::operator=(DeviceMemory&&) noexcept = default;

DeviceMemory::DeviceMemory(std::shared_ptr<Context> ctx, std::size_t bytes)
    : ctx_(std::move(ctx)), bytes_(bytes) {
    if (!ctx_) {
        throw std::invalid_argument("DeviceMemory: null context");
    }
    if (bytes == 0) {
        throw std::invalid_argument("GPU buffer size must be at least 1 element");
    }
    auto impl = std::make_unique<Impl>();
    cl_int err = CL_SUCCESS;
    impl->mem = ClMemH(clCreateBuffer(ctx_->impl().context.get(), CL_MEM_READ_WRITE, bytes,
                                      nullptr, &err));
    cl_check(err, "clCreateBuffer");
    impl_ = std::move(impl);
}

void DeviceMemory::write(const void* src, std::size_t bytes) {
    if (!impl_ || bytes > bytes_) {
        throw std::invalid_argument("DeviceMemory::write: invalid size");
    }
    cl_check(clEnqueueWriteBuffer(ctx_->impl().queue.get(), impl_->mem.get(), CL_TRUE, 0, bytes,
                                  src, 0, nullptr, nullptr),
             "clEnqueueWriteBuffer");
}

void DeviceMemory::read(void* dst, std::size_t bytes) const {
    if (!impl_ || bytes > bytes_) {
        throw std::invalid_argument("DeviceMemory::read: invalid size");
    }
    cl_check(clEnqueueReadBuffer(ctx_->impl().queue.get(), impl_->mem.get(), CL_TRUE, 0, bytes,
                                 dst, 0, nullptr, nullptr),
             "clEnqueueReadBuffer");
}

}  // namespace gpu::detail
