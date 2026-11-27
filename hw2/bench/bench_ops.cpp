// ./gpu_bench
// ./gpu_bench --benchmark_filter='add/float32'
// ./gpu_bench --benchmark_out=bench.json --benchmark_out_format=json
#include <benchmark/benchmark.h>

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "gpu/gpu.hpp"
#include "gpu_env.hpp"

namespace {

const std::vector<std::int64_t> kSizes = {1 << 10, 1 << 14, 1 << 18, 1 << 22, 1 << 24};
const std::vector<std::int64_t> kBlocks = {32, 64, 128, 256, 512, 1024};
const std::vector<std::int64_t> kMatrixSides = {64, 128, 256, 512, 1024};
const std::vector<std::int64_t> kTiles = {4, 8, 16, 32};

template <class T>
const char* type_name() {
    if constexpr (std::is_same_v<T, std::int32_t>) return "int32";
    else if constexpr (std::is_same_v<T, float>) return "float32";
    else return "float64";
}

template <class T>
std::vector<T> make_data(std::size_t n) {
    std::vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<T>(i % 97 + 1);
    }
    return v;
}


template <class T>
gpu::GPUManager* acquire(benchmark::State& state, std::size_t limit_threads = 1) {
    gpu::GPUManager* mgr = gpu_env::manager();
    if (mgr == nullptr) {
        state.SkipWithError("no OpenCL GPU available");
        return nullptr;
    }
    if (std::is_same_v<T, double> && !mgr->supports_double()) {
        state.SkipWithMessage("float64 is not supported by this device");
        return nullptr;
    }
    if (limit_threads > mgr->max_work_group_size()) {
        state.SkipWithMessage("work-group size exceeds device limit");
        return nullptr;
    }
    return mgr;
}


template <class T, class Op>
void BM_Binary(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto block = static_cast<std::size_t>(state.range(1));
    gpu::GPUManager* mgr = acquire<T>(state, block);
    if (mgr == nullptr) return;

    auto a = mgr->load_1d(make_data<T>(n));
    auto b = mgr->load_1d(make_data<T>(n));
    gpu::gpu_binary<Op>(a, b, block);
    mgr->sync();

    for (auto _ : state) {
        auto c = gpu::gpu_binary<Op>(a, b, block);
        mgr->sync();
        benchmark::DoNotOptimize(c.size());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(3 * n * sizeof(T)));
}

template <class T, class Op>
void BM_Unary(benchmark::State& state) {
    using Out = typename Op::template result_t<T>;
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto block = static_cast<std::size_t>(state.range(1));
    gpu::GPUManager* mgr = acquire<T>(state, block);
    if (mgr == nullptr) return;

    auto x = mgr->load_1d(make_data<T>(n));
    gpu::gpu_unary<Op>(x, block);
    mgr->sync();

    for (auto _ : state) {
        auto y = gpu::gpu_unary<Op>(x, block);
        mgr->sync();
        benchmark::DoNotOptimize(y.size());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
    state.SetBytesProcessed(state.iterations() *
                            static_cast<std::int64_t>(n * (sizeof(T) + sizeof(Out))));
}


template <class T>
void BM_Sum(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto block = static_cast<std::size_t>(state.range(1));
    gpu::GPUManager* mgr = acquire<T>(state, block);
    if (mgr == nullptr) return;

    auto x = mgr->load_1d(make_data<T>(n));
    gpu::gpu_sum(x, block);
    mgr->sync();

    for (auto _ : state) {
        auto s = gpu::gpu_sum(x, block);
        mgr->sync();
        benchmark::DoNotOptimize(s.size());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n * sizeof(T)));
}

template <class T>
void BM_Mean(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto block = static_cast<std::size_t>(state.range(1));
    gpu::GPUManager* mgr = acquire<T>(state, block);
    if (mgr == nullptr) return;

    auto x = mgr->load_1d(make_data<T>(n));
    gpu::gpu_mean(x, block);
    mgr->sync();

    for (auto _ : state) {
        auto m = gpu::gpu_mean(x, block);
        mgr->sync();
        benchmark::DoNotOptimize(m.size());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n * sizeof(T)));
}


template <class T>
void BM_Matmul(benchmark::State& state) {
    const auto side = static_cast<std::size_t>(state.range(0));
    const auto tile = static_cast<std::size_t>(state.range(1));
    gpu::GPUManager* mgr = acquire<T>(state, tile * tile);
    if (mgr == nullptr) return;

    auto a = mgr->load_1d(make_data<T>(side * side));
    auto b = mgr->load_1d(make_data<T>(side * side));
    gpu::gpu_matmul(side, side, side, a, b, tile);
    mgr->sync();

    for (auto _ : state) {
        auto c = gpu::gpu_matmul(side, side, side, a, b, tile);
        mgr->sync();
        benchmark::DoNotOptimize(c.size());
    }
    const double ops = 2.0 * static_cast<double>(side) * static_cast<double>(side) *
                       static_cast<double>(side);
    state.counters[std::is_integral_v<T> ? "GOPS" : "GFLOPS"] = benchmark::Counter(
        ops / 1e9, benchmark::Counter::kIsIterationInvariantRate);
}


template <class T>
void BM_HostToDevice(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    gpu::GPUManager* mgr = acquire<T>(state);
    if (mgr == nullptr) return;

    const std::vector<T> host = make_data<T>(n);
    auto buffer = mgr->create_1d<T>(n);
    buffer.load(host);

    for (auto _ : state) {
        buffer.load(host);
    }
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n * sizeof(T)));
}

template <class T>
void BM_DeviceToHost(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    gpu::GPUManager* mgr = acquire<T>(state);
    if (mgr == nullptr) return;

    auto buffer = mgr->load_1d(make_data<T>(n));
    std::vector<T> host(n);
    buffer.store(host.data(), n);

    for (auto _ : state) {
        buffer.store(host.data(), n);
        benchmark::DoNotOptimize(host.data());
    }
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(n * sizeof(T)));
}


using Fn = void (*)(benchmark::State&);

void add_block_benchmark(const std::string& name, Fn fn) {
    benchmark::RegisterBenchmark(name.c_str(), fn)
        ->ArgNames({"n", "block"})
        ->ArgsProduct({kSizes, kBlocks})
        ->MinTime(0.1)
        ->UseRealTime()
        ->Unit(benchmark::kMicrosecond);
}

void add_matmul_benchmark(const std::string& name, Fn fn) {
    benchmark::RegisterBenchmark(name.c_str(), fn)
        ->ArgNames({"side", "tile"})
        ->ArgsProduct({kMatrixSides, kTiles})
        ->MinTime(0.1)
        ->UseRealTime()
        ->Unit(benchmark::kMicrosecond);
}

void add_transfer_benchmark(const std::string& name, Fn fn) {
    benchmark::RegisterBenchmark(name.c_str(), fn)
        ->ArgNames({"n"})
        ->ArgsProduct({kSizes})
        ->MinTime(0.1)
        ->UseRealTime()
        ->Unit(benchmark::kMicrosecond);
}

template <class T>
void register_for_type() {
    const std::string t = std::string("/") + type_name<T>();
    add_block_benchmark("add" + t, BM_Binary<T, gpu::ops::Add>);
    add_block_benchmark("div" + t, BM_Binary<T, gpu::ops::Div>);
    add_block_benchmark("silu" + t, BM_Unary<T, gpu::ops::Silu>);
    add_block_benchmark("gelu" + t, BM_Unary<T, gpu::ops::Gelu>);
    add_block_benchmark("sum" + t, BM_Sum<T>);
    add_block_benchmark("mean" + t, BM_Mean<T>);
    add_matmul_benchmark("matmul" + t, BM_Matmul<T>);
    add_transfer_benchmark("transfer_h2d" + t, BM_HostToDevice<T>);
    add_transfer_benchmark("transfer_d2h" + t, BM_DeviceToHost<T>);
}

}  // namespace

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);

    if (gpu::GPUManager* mgr = gpu_env::manager()) {
        benchmark::AddCustomContext("gpu_device", mgr->device_name());
        benchmark::AddCustomContext("gpu_max_work_group_size",
                                    std::to_string(mgr->max_work_group_size()));
        benchmark::AddCustomContext("gpu_supports_float64", mgr->supports_double() ? "yes" : "no");
    } else {
        benchmark::AddCustomContext("gpu_error", gpu_env::error());
    }

    register_for_type<std::int32_t>();
    register_for_type<float>();
    register_for_type<double>();

    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
