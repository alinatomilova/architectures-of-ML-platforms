#include <stdexcept>

#include "test_utils.hpp"

using namespace gpu_test;

namespace {

template <class T>
void check_round_trip(gpu::GPUManager& mgr) {
    const auto data = random_vector<T>(1000, -100, 100, 11);
    auto buf = mgr.load_1d(data);
    EXPECT_EQ(buf.size(), data.size());
    EXPECT_EQ(buf.store(), data);

    std::vector<T> out(data.size());
    buf.store(out.data(), out.size());
    EXPECT_EQ(out, data);
}

}  // namespace


TEST_F(GpuTest, BufferRoundTripForAllTypes) {
    check_round_trip<std::int32_t>(mgr());
    check_round_trip<float>(mgr());
    if (mgr().supports_double()) {
        check_round_trip<double>(mgr());
    }
}

TEST_F(GpuTest, BufferLoadAndStoreRequireMatchingSize) {
    auto buf = mgr().create_1d<float>(10);
    const std::vector<float> wrong(5, 1.0f);
    EXPECT_THROW(buf.load(wrong), std::invalid_argument);
    std::vector<float> out(5);
    EXPECT_THROW(buf.store(out.data(), out.size()), std::invalid_argument);
}

TEST_F(GpuTest, ZeroSizedBufferIsRejected) {
    EXPECT_THROW(mgr().create_1d<float>(0), std::invalid_argument);
    EXPECT_THROW(mgr().load_1d(std::vector<float>{}), std::invalid_argument);
}

TEST_F(GpuTest, BufferIsMovable) {
    const std::vector<float> data = {1.0f, 2.0f, 3.0f};
    auto a = mgr().load_1d(data);
    gpu::GPUBuffer<float> b = std::move(a);
    EXPECT_EQ(b.store(), data);
    gpu::GPUBuffer<float> c;
    c = std::move(b);
    EXPECT_EQ(c.store(), data);
}

TEST_F(GpuTest, BufferOutlivesItsManager) {
    const std::vector<float> data = {4.0f, 5.0f, 6.0f};
    gpu::GPUBuffer<float> buf;
    {
        const char* vendor = std::getenv("GPU_VENDOR");
        gpu::GPUManager local(vendor != nullptr ? vendor : "", 0);
        buf = local.load_1d(data);
    }
    EXPECT_EQ(buf.store(), data);
}


TEST(GpuManager, UnknownVendorThrows) {
    EXPECT_THROW(gpu::GPUManager("no-such-vendor-xyz", 0), gpu::GpuError);
}

TEST_F(GpuTest, SelectedDeviceIsListed) {
    EXPECT_FALSE(gpu::GPUManager::list_devices().empty());
    EXPECT_FALSE(mgr().device_name().empty());
    EXPECT_GE(mgr().max_work_group_size(), 1u);
}

TEST_F(GpuTest, Float64WithoutDeviceSupportReportsError) {
    if (mgr().supports_double()) {
        GTEST_SKIP() << "Device supports float64, nothing to check";
    }
    auto a = mgr().load_1d(std::vector<double>(4, 1.0));
    auto b = mgr().load_1d(std::vector<double>(4, 2.0));
    EXPECT_THROW(gpu::gpu_add(a, b), gpu::GpuError);
}


TEST_F(GpuTest, BinaryRejectsInvalidArguments) {
    auto a = mgr().load_1d(std::vector<float>(8, 1.0f));
    auto b = mgr().load_1d(std::vector<float>(9, 1.0f));
    EXPECT_THROW(gpu::gpu_add(a, b), std::invalid_argument);

    const gpu::GPUBuffer<float> empty;
    EXPECT_THROW(gpu::gpu_add(empty, empty), std::invalid_argument);

    auto c = mgr().load_1d(std::vector<float>(8, 1.0f));
    EXPECT_THROW(gpu::gpu_add(a, c, 0), std::invalid_argument);
    EXPECT_THROW(gpu::gpu_add(a, c, mgr().max_work_group_size() + 1),
                 std::invalid_argument);
}

TEST_F(GpuTest, BuffersFromDifferentManagersAreRejected) {
    const char* vendor = std::getenv("GPU_VENDOR");
    gpu::GPUManager other(vendor != nullptr ? vendor : "", 0);
    auto a = mgr().load_1d(std::vector<float>(8, 1.0f));
    auto b = other.load_1d(std::vector<float>(8, 1.0f));
    EXPECT_THROW(gpu::gpu_add(a, b), std::invalid_argument);
}

TEST_F(GpuTest, UnaryRejectsInvalidArguments) {
    const gpu::GPUBuffer<float> empty;
    EXPECT_THROW(gpu::gpu_silu(empty), std::invalid_argument);
    auto x = mgr().load_1d(std::vector<float>(8, 1.0f));
    EXPECT_THROW(gpu::gpu_gelu(x, 0), std::invalid_argument);
}

TEST_F(GpuTest, ReduceRejectsInvalidArguments) {
    const gpu::GPUBuffer<float> empty;
    EXPECT_THROW(gpu::gpu_sum(empty), std::invalid_argument);
    EXPECT_THROW(gpu::gpu_mean(empty), std::invalid_argument);

    auto x = mgr().load_1d(std::vector<float>(100, 1.0f));
    EXPECT_THROW(gpu::gpu_sum(x, 0), std::invalid_argument);
    EXPECT_THROW(gpu::gpu_sum(x, 100), std::invalid_argument);
}

TEST_F(GpuTest, MatmulRejectsInvalidArguments) {
    auto a = mgr().load_1d(std::vector<float>(6, 1.0f));
    auto b = mgr().load_1d(std::vector<float>(6, 1.0f));
    EXPECT_THROW(gpu::gpu_matmul(0, 2, 3, a, b), std::invalid_argument);
    EXPECT_THROW(gpu::gpu_matmul(2, 2, 4, a, b), std::invalid_argument);
    EXPECT_THROW(gpu::gpu_matmul(2, 2, 3, a, b, 0), std::invalid_argument);
    const std::size_t too_big = 1 + static_cast<std::size_t>(std::sqrt(
                                        static_cast<double>(mgr().max_work_group_size())));
    EXPECT_THROW(gpu::gpu_matmul(2, 2, 3, a, b, too_big * 2), std::invalid_argument);
}
