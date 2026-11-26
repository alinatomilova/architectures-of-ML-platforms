// ./demo [vendor [device_index]]
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "gpu/gpu.hpp"

namespace {

template <class T>
void print(const char* title, const std::vector<T>& v, std::size_t limit = 8) {
    std::cout << title << ":";
    for (std::size_t i = 0; i < v.size() && i < limit; ++i) {
        std::cout << ' ' << v[i];
    }
    std::cout << (v.size() > limit ? " ..." : "") << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        for (const auto& d : gpu::GPUManager::list_devices()) {
            std::cout << "found: " << d << '\n';
        }

        const std::string vendor = argc > 1 ? argv[1] : "";
        const unsigned index = argc > 2 ? static_cast<unsigned>(std::stoul(argv[2])) : 0;
        gpu::GPUManager gpu_mgr(vendor, index);
        std::cout << "using: " << gpu_mgr.device_name() << "\n\n";

        // float32
        std::vector<gpu::float32_t> x_data(1000), y_data(1000);
        std::iota(x_data.begin(), x_data.end(), 0.0f); // x = [0, 1, 2, ..., 999]
        std::fill(y_data.begin(), y_data.end(), 2.0f); // y = [2, 2, 2, ..., 2]

        auto x = gpu_mgr.load_1d(x_data);
        auto y = gpu_mgr.load_1d(y_data);

        auto z = gpu::gpu_add(x, y);
        auto silu = gpu::gpu_silu(gpu::gpu_sub(z, y));
        auto sum = gpu::gpu_sum(x);
        auto mean = gpu::gpu_mean(x);
        gpu_mgr.sync();

        print("x + y   ", z.store());
        print("silu(x) ", silu.store());
        std::cout << "sum(x) = " << sum.store()[0] << ", mean(x) = " << mean.store()[0] << "\n\n";

        // int32
        std::vector<std::int32_t> i_data{-4, -2, -1, 0, 1, 2, 4};
        auto xi = gpu_mgr.load_1d(i_data);
        print("int32 x*x   ", gpu::gpu_mul(xi, xi).store());
        print("gelu(int32) ", gpu::gpu_gelu(xi).store());
        std::cout << "mean(int32) = " << gpu::gpu_mean(xi).store()[0] << "\n\n";

        // (2x3) * (3x2)
        auto a = gpu_mgr.load_1d(std::vector<gpu::float32_t>{1, 2, 3, 4, 5, 6});
        auto b = gpu_mgr.load_1d(std::vector<gpu::float32_t>{7, 8, 9, 10, 11, 12});
        auto c = gpu::gpu_matmul(2, 2, 3, a, b);
        print("matmul (expect 58 64 139 154) ", c.store());

        // float64
        if (gpu_mgr.supports_double()) {
            auto xd = gpu_mgr.load_1d(std::vector<gpu::float64_t>{1.0, 2.0, 3.0, 4.0});
            std::cout << "\nsum(double) = " << gpu::gpu_sum(xd).store()[0] << '\n';
        } else {
            std::cout << "\nfloat64 is not supported by this device\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
