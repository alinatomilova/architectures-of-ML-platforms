#include <utility>

#include "test_utils.hpp"

using namespace gpu_test;

TYPED_TEST_SUITE(GpuTypedTest, gpu_test::TestedTypes, gpu_test::TypeNames);

template <class T>
using Buf = gpu::GPUBuffer<T>;
template <class T>
using SiluResult = decltype(gpu::gpu_silu(std::declval<const Buf<T>&>()));
template <class T>
using GeluResult = decltype(gpu::gpu_gelu(std::declval<const Buf<T>&>()));
template <class T>
using MeanResult = decltype(gpu::gpu_mean(std::declval<const Buf<T>&>()));
static_assert(std::is_same_v<SiluResult<std::int32_t>, Buf<float>>, "silu(int32) -> float32");
static_assert(std::is_same_v<GeluResult<std::int32_t>, Buf<float>>, "gelu(int32) -> float32");
static_assert(std::is_same_v<MeanResult<std::int32_t>, Buf<float>>, "mean(int32) -> float32");
static_assert(std::is_same_v<SiluResult<float>, Buf<float>>, "silu(float32) -> float32");
static_assert(std::is_same_v<MeanResult<double>, Buf<double>>, "mean(float64) -> float64");

namespace {

struct Range {
    double lo;
    double hi;
};

struct Shape {
    std::size_t m, n, k;
};

const std::vector<std::size_t> kElementwiseSizes = {1,   2,   7,    31,    32,   33,   255,
                                                    256, 257, 1000, 4097, 65537, 1 << 20};
const std::vector<std::size_t> kReduceSizes = {1, 2, 3, 255, 256, 257, 1000, 65536, 1000003};
const std::vector<Shape> kShapes = {{1, 1, 1},    {3, 5, 7},    {16, 16, 16}, {17, 33, 19},
                                    {64, 64, 64}, {100, 1, 50}, {1, 100, 50}, {128, 96, 200}};

struct Max {
    static constexpr const char* cl_expr = "max((a), (b))";
    template <class T>
    T operator()(const T& a, const T& b) const {
        return a > b ? a : b;
    }
};

template <class T, class Op, class GpuFn>
void check_binary(gpu::GPUManager& mgr, std::size_t n, std::size_t block, Range ra, Range rb,
                  GpuFn gpu_fn) {
    SCOPED_TRACE("n=" + std::to_string(n) + ", block=" + std::to_string(block));
    const auto a = random_vector<T>(n, ra.lo, ra.hi, 1);
    const auto b = random_vector<T>(n, rb.lo, rb.hi, 2);
    auto ga = mgr.load_1d(a);
    auto gb = mgr.load_1d(b);
    auto gc = gpu_fn(ga, gb, block);
    mgr.sync();
    expect_near_vectors(reference_binary<Op>(a, b), gc.store(), arithmetic_tolerance<T>());
}

template <class T, class Op, class GpuFn>
void check_binary_all_sizes(gpu::GPUManager& mgr, Range ra, Range rb, GpuFn gpu_fn) {
    for (std::size_t n : kElementwiseSizes) {
        check_binary<T, Op>(mgr, n, default_block(mgr), ra, rb, gpu_fn);
    }
}

template <class T, class Op, class GpuFn>
void check_unary(gpu::GPUManager& mgr, std::size_t n, std::size_t block, Range r, GpuFn gpu_fn) {
    using Out = gpu::float_result_t<T>;
    SCOPED_TRACE("n=" + std::to_string(n) + ", block=" + std::to_string(block));
    const auto x = random_vector<T>(n, r.lo, r.hi, 3);
    auto gx = mgr.load_1d(x);
    auto gy = gpu_fn(gx, block);
    static_assert(std::is_same_v<decltype(gy), gpu::GPUBuffer<Out>>, "unexpected result type");
    mgr.sync();
    expect_near_vectors(reference_unary<Op>(x), gy.store(), activation_tolerance<Out>());
}

constexpr Range kSmall{-100, 100};
constexpr Range kActivationRange{-20, 20};

}  // namespace


TYPED_TEST(GpuTypedTest, Add) {
    check_binary_all_sizes<TypeParam, gpu::ops::Add>(
        this->mgr(), kSmall, kSmall,
        [](const auto& a, const auto& b, std::size_t blk) { return gpu::gpu_add(a, b, blk); });
}

TYPED_TEST(GpuTypedTest, Sub) {
    check_binary_all_sizes<TypeParam, gpu::ops::Sub>(
        this->mgr(), kSmall, kSmall,
        [](const auto& a, const auto& b, std::size_t blk) { return gpu::gpu_sub(a, b, blk); });
}

TYPED_TEST(GpuTypedTest, Mul) {
    check_binary_all_sizes<TypeParam, gpu::ops::Mul>(
        this->mgr(), kSmall, kSmall,
        [](const auto& a, const auto& b, std::size_t blk) { return gpu::gpu_mul(a, b, blk); });
}

TYPED_TEST(GpuTypedTest, Div) {
    check_binary_all_sizes<TypeParam, gpu::ops::Div>(
        this->mgr(), Range{-1000, 1000}, Range{1, 10},
        [](const auto& a, const auto& b, std::size_t blk) { return gpu::gpu_div(a, b, blk); });
}

TYPED_TEST(GpuTypedTest, CustomFunctorWorksWithGenericApi) {
    check_binary_all_sizes<TypeParam, Max>(
        this->mgr(), kSmall, kSmall,
        [](const auto& a, const auto& b, std::size_t blk) { return gpu::gpu_binary<Max>(a, b, blk); });
}

TYPED_TEST(GpuTypedTest, ElementwiseWorksForDifferentBlockSizes) {
    auto& mgr = this->mgr();
    for (std::size_t block : allowed_blocks(mgr, {1, 32, 100, 128, 256, 512, 1024})) {
        check_binary<TypeParam, gpu::ops::Add>(
            mgr, 10007, block, kSmall, kSmall,
            [](const auto& a, const auto& b, std::size_t blk) { return gpu::gpu_add(a, b, blk); });
        check_unary<TypeParam, gpu::ops::Silu>(
            mgr, 10007, block, kActivationRange,
            [](const auto& x, std::size_t blk) { return gpu::gpu_silu(x, blk); });
    }
}

TYPED_TEST(GpuTypedTest, ChainedOperationsWithoutIntermediateSync) {
    using T = TypeParam;
    auto& mgr = this->mgr();
    const auto x = random_vector<T>(10000, -10, 10, 7);
    const auto y = random_vector<T>(10000, -10, 10, 8);
    auto gx = mgr.load_1d(x);
    auto gy = mgr.load_1d(y);

    auto sum = gpu::gpu_add(gx, gy);
    auto gz = gpu::gpu_sub(gpu::gpu_mul(sum, sum), gx);
    mgr.sync();

    const auto ref_sum = reference_binary<gpu::ops::Add>(x, y);
    const auto expected = reference_binary<gpu::ops::Sub>(
        reference_binary<gpu::ops::Mul>(ref_sum, ref_sum), x);
    expect_near_vectors(expected, gz.store(), arithmetic_tolerance<T>());
}


TYPED_TEST(GpuTypedTest, Silu) {
    auto& mgr = this->mgr();
    for (std::size_t n : kElementwiseSizes) {
        check_unary<TypeParam, gpu::ops::Silu>(
            mgr, n, default_block(mgr), kActivationRange,
            [](const auto& x, std::size_t blk) { return gpu::gpu_silu(x, blk); });
    }
}

TYPED_TEST(GpuTypedTest, Gelu) {
    auto& mgr = this->mgr();
    for (std::size_t n : kElementwiseSizes) {
        check_unary<TypeParam, gpu::ops::Gelu>(
            mgr, n, default_block(mgr), kActivationRange,
            [](const auto& x, std::size_t blk) { return gpu::gpu_gelu(x, blk); });
    }
}


TYPED_TEST(GpuTypedTest, Sum) {
    using T = TypeParam;
    auto& mgr = this->mgr();
    for (std::size_t block : allowed_blocks(mgr, {32, 64, 128, 256})) {
        for (std::size_t n : kReduceSizes) {
            SCOPED_TRACE("n=" + std::to_string(n) + ", block=" + std::to_string(block));
            const auto x = random_vector<T>(n, -100, 100, 4);
            auto gx = mgr.load_1d(x);
            const std::vector<T> result = gpu::gpu_sum(gx, block).store();
            ASSERT_EQ(result.size(), 1u);
            const long double tolerance = reduction_rel<T>() * reference_abs_sum(x);
            expect_near_value(static_cast<long double>(reference_sum(x)), result[0], tolerance);
        }
    }
}

TYPED_TEST(GpuTypedTest, Mean) {
    using T = TypeParam;
    using Out = gpu::float_result_t<T>;
    auto& mgr = this->mgr();
    for (std::size_t block : allowed_blocks(mgr, {32, 64, 128, 256})) {
        for (std::size_t n : kReduceSizes) {
            SCOPED_TRACE("n=" + std::to_string(n) + ", block=" + std::to_string(block));
            const auto x = random_vector<T>(n, -100, 100, 4);
            auto gx = mgr.load_1d(x);
            auto gm = gpu::gpu_mean(gx, block);
            static_assert(std::is_same_v<decltype(gm), gpu::GPUBuffer<Out>>, "unexpected type");
            const std::vector<Out> result = gm.store();
            ASSERT_EQ(result.size(), 1u);
            const auto count = static_cast<long double>(n);
            const long double expected = static_cast<long double>(reference_sum(x)) / count;
            const long double tolerance = mean_rel<T>() * reference_abs_sum(x) / count;
            expect_near_value(expected, result[0], tolerance);
        }
    }
}

TYPED_TEST(GpuTypedTest, SumOfOnesUsesAllReductionPasses) {
    using T = TypeParam;
    auto& mgr = this->mgr();
    const std::size_t n = 1000003;
    const std::vector<T> ones(n, T{1});
    auto gx = mgr.load_1d(ones);
    const std::vector<T> result = gpu::gpu_sum(gx, default_block(mgr)).store();
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], static_cast<T>(n));
}

TYPED_TEST(GpuTypedTest, GenericReduceWithMultiplication) {
    using T = TypeParam;
    auto& mgr = this->mgr();
    std::vector<T> x(1000, T{1});
    x.front() = T{2};
    x.back() = T{3};
    auto gx = mgr.load_1d(x);
    const std::vector<T> result = gpu::gpu_reduce<gpu::ops::Mul>(gx, default_block(mgr)).store();
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], T{6});
}


TYPED_TEST(GpuTypedTest, Matmul) {
    using T = TypeParam;
    auto& mgr = this->mgr();
    const double bound = std::is_integral_v<T> ? 5.0 : 1.0;
    for (std::size_t tile : allowed_tiles(mgr, {1, 4, 8, 16, 32})) {
        for (const Shape& s : kShapes) {
            SCOPED_TRACE("m=" + std::to_string(s.m) + ", n=" + std::to_string(s.n) +
                         ", k=" + std::to_string(s.k) + ", tile=" + std::to_string(tile));
            const auto a = random_vector<T>(s.m * s.k, -bound, bound, 5);
            const auto b = random_vector<T>(s.k * s.n, -bound, bound, 6);
            auto ga = mgr.load_1d(a);
            auto gb = mgr.load_1d(b);
            auto gc = gpu::gpu_matmul(s.m, s.n, s.k, ga, gb, tile);
            ASSERT_EQ(gc.size(), s.m * s.n);
            expect_near_vectors(reference_matmul(s.m, s.n, s.k, a, b), gc.store(),
                                matmul_tolerance<T>(s.k));
        }
    }
}
