#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "gpu/buffer.hpp"
#include "gpu/detail/context.hpp"

namespace gpu {

class GPUManager {
public:
    explicit GPUManager(const std::string& vendor = "", unsigned device_index = 0)
        : ctx_(std::make_shared<detail::Context>(vendor, device_index)) {}

    template <class T>
    GPUBuffer<T> create_1d(std::size_t count) const {
        return GPUBuffer<T>(ctx_, count);
    }

    template <class T>
    GPUBuffer<T> load_1d(const std::vector<T>& data) const {
        GPUBuffer<T> buffer(ctx_, data.size());
        buffer.load(data);
        return buffer;
    }

    void sync() const { ctx_->finish(); }

    const std::string& device_name() const { return ctx_->device_name(); }
    bool supports_double() const { return ctx_->supports_fp64(); }
    std::size_t max_work_group_size() const { return ctx_->max_work_group_size(); }

    static std::vector<std::string> list_devices() { return detail::Context::list_devices(); }

private:
    std::shared_ptr<detail::Context> ctx_;
};

}  // namespace gpu
