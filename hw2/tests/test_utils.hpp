#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "gpu/gpu.hpp"
#include "gpu_env.hpp"


class GpuTest : public ::testing::Test {
protected:
    void SetUp() override {
        mgr_ = gpu_env::manager();
        if (mgr_ == nullptr) {
            GTEST_SKIP() << "No OpenCL GPU: " << gpu_env::error();
        }
    }
    gpu::GPUManager& mgr() { return *mgr_; }

private:
    gpu::GPUManager* mgr_ = nullptr;
};

template <class T>
class GpuTypedTest : public GpuTest {
protected:
    void SetUp() override {
        GpuTest::SetUp();
        if (IsSkipped()) {
            return;
        }
        if (std::is_same_v<T, double> && !this->mgr().supports_double()) {
            GTEST_SKIP() << "Device does not support float64 (cl_khr_fp64)";
        }
    }
};

namespace gpu_test {

using TestedTypes = ::testing::Types<std::int32_t, float, double>;

struct TypeNames {
    template <class T>
    static std::string GetName(int) {
        if (std::is_same_v<T, std::int32_t>) return "int32";
        if (std::is_same_v<T, float>) return "float32";
        return "float64";
    }
};


template <class T>
std::vector<T> random_vector(std::size_t n, double lo, double hi, unsigned seed) {
    std::mt19937 gen(seed);
    std::vector<T> v(n);
    if constexpr (std::is_integral_v<T>) {
        std::uniform_int_distribution<std::int64_t> dist(static_cast<std::int64_t>(lo),
                                                         static_cast<std::int64_t>(hi));
        for (auto& x : v) x = static_cast<T>(dist(gen));
    } else {
        std::uniform_real_distribution<T> dist(static_cast<T>(lo), static_cast<T>(hi));
        for (auto& x : v) x = dist(gen);
    }
    return v;
}

inline std::vector<std::size_t> allowed_blocks(const gpu::GPUManager& mgr,
                                               std::vector<std::size_t> candidates) {
    const std::size_t limit = mgr.max_work_group_size();
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [limit](std::size_t b) { return b > limit; }),
                     candidates.end());
    return candidates;
}

inline std::vector<std::size_t> allowed_tiles(const gpu::GPUManager& mgr,
                                              std::vector<std::size_t> candidates) {
    const std::size_t limit = mgr.max_work_group_size();
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [limit](std::size_t t) { return t * t > limit; }),
                     candidates.end());
    return candidates;
}

inline std::size_t default_block(const gpu::GPUManager& mgr) {
    std::size_t block = 256;
    while (block > mgr.max_work_group_size() && block > 1) block /= 2;
    return block;
}


template <class Op, class T>
std::vector<T> reference_binary(const std::vector<T>& a, const std::vector<T>& b) {
    std::vector<T> out(a.size());
    std::transform(a.begin(), a.end(), b.begin(), out.begin(), Op{});
    return out;
}

template <class Op, class T>
std::vector<typename Op::template result_t<T>> reference_unary(const std::vector<T>& x) {
    std::vector<typename Op::template result_t<T>> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(), Op{});
    return out;
}

template <class T>
using Accumulator = std::conditional_t<std::is_integral_v<T>, std::int64_t, long double>;

template <class T>
Accumulator<T> reference_sum(const std::vector<T>& x) {
    return std::accumulate(x.begin(), x.end(), Accumulator<T>{0});
}

template <class T>
long double reference_abs_sum(const std::vector<T>& x) {
    long double s = 0;
    for (T v : x) s += std::abs(static_cast<long double>(v));
    return s;
}

template <class T>
std::vector<T> reference_matmul(std::size_t m, std::size_t n, std::size_t k,
                                const std::vector<T>& a, const std::vector<T>& b) {
    using Acc = std::conditional_t<std::is_integral_v<T>, std::int64_t, double>;
    std::vector<T> c(m * n);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            Acc acc = 0;
            for (std::size_t p = 0; p < k; ++p) {
                acc += static_cast<Acc>(a[i * k + p]) * static_cast<Acc>(b[p * n + j]);
            }
            c[i * n + j] = static_cast<T>(acc);
        }
    }
    return c;
}


struct Tolerance {
    double rel;
    double abs;
};


template <class T>
constexpr Tolerance arithmetic_tolerance() {
    if constexpr (std::is_integral_v<T>) return {0.0, 0.0};
    else if constexpr (std::is_same_v<T, float>) return {1e-6, 1e-6};
    else return {1e-12, 1e-12};
}

template <class Out> 
constexpr Tolerance activation_tolerance() {
    if constexpr (std::is_same_v<Out, float>) return {1e-5, 1e-5};
    else return {1e-12, 1e-12};
}

template <class T>
constexpr double reduction_rel() {
    if constexpr (std::is_integral_v<T>) return 0.0;
    else if constexpr (std::is_same_v<T, float>) return 1e-5;
    else return 1e-12;
}

template <class T>
constexpr double mean_rel() {
    return std::is_same_v<T, double> ? 1e-12 : 1e-5;
}

template <class T>
constexpr Tolerance matmul_tolerance(std::size_t k) {
    if constexpr (std::is_integral_v<T>) return {0.0, 0.0};
    else if constexpr (std::is_same_v<T, float>) return {1e-5, 2e-6 * static_cast<double>(k)};
    else return {1e-12, 1e-12 * static_cast<double>(k)};
}


template <class T>
void expect_near_vectors(const std::vector<T>& expected, const std::vector<T>& actual,
                         Tolerance tol) {
    ASSERT_EQ(expected.size(), actual.size());
    int failures = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        bool ok = false;
        if constexpr (std::is_integral_v<T>) {
            (void)tol;
            ok = expected[i] == actual[i];
        } else {
            const double e = static_cast<double>(expected[i]);
            const double a = static_cast<double>(actual[i]);
            ok = std::abs(e - a) <= tol.abs + tol.rel * std::abs(e);
        }
        if (!ok) {
            ADD_FAILURE() << "mismatch at index " << i << ": expected " << expected[i]
                          << ", got " << actual[i];
            if (++failures >= 5) {
                return;
            }
        }
    }
}

template <class T>
void expect_near_value(long double expected, T actual, long double tolerance) {
    EXPECT_LE(std::abs(expected - static_cast<long double>(actual)), tolerance)
        << "expected " << static_cast<double>(expected) << ", got " << actual;
}

}  // namespace gpu_test
