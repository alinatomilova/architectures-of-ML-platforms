#pragma once

namespace gpu::detail {

struct KernelSource {
    const char* name;
    const char* code;
};

namespace kernels {

// out[i] = OP(a[i], b[i])
inline constexpr KernelSource binary{"binary_kernel", R"CLC(
__kernel void binary_kernel(__global const T* a, __global const T* b,
                            __global T* out, const ulong n)
{
    const size_t i = get_global_id(0);
    if (i < n) {
        out[i] = OP(a[i], b[i]);
    }
}
)CLC"};

// dst[i] = OP((OUT_T)src[i])
inline constexpr KernelSource unary{"unary_kernel", R"CLC(
__kernel void unary_kernel(__global const T* src, __global OUT_T* dst, const ulong n)
{
    const size_t i = get_global_id(0);
    if (i < n) {
        const OUT_T x = (OUT_T)src[i];
        dst[i] = OP(x);
    }
}
)CLC"};


inline constexpr KernelSource reduce{"reduce_kernel", R"CLC(
__kernel void reduce_kernel(__global const T* src, __global T* dst,
                            const ulong n, __local T* scratch)
{
    const size_t gid = get_global_id(0);
    const size_t lid = get_local_id(0);
    const size_t stride = get_global_size(0);

    T acc = IDENTITY;
    for (size_t i = gid; i < n; i += stride) {
        acc = OP(acc, src[i]);
    }
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (size_t s = get_local_size(0) / 2; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] = OP(scratch[lid], scratch[lid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        dst[get_group_id(0)] = scratch[0];
    }
}
)CLC"};


inline constexpr KernelSource finalize_mean{"finalize_mean_kernel", R"CLC(
__kernel void finalize_mean_kernel(__global const T* sum, __global OUT_T* mean, const ulong n)
{
    if (get_global_id(0) == 0) {
        mean[0] = (OUT_T)sum[0] / (OUT_T)n;
    }
}
)CLC"};


inline constexpr KernelSource matmul{"matmul_kernel", R"CLC(
__kernel void matmul_kernel(__global const T* A, __global const T* B, __global T* C,
                            const uint M, const uint N, const uint K)
{
    const uint col = (uint)get_global_id(0);
    const uint row = (uint)get_global_id(1);
    const uint lx = (uint)get_local_id(0);
    const uint ly = (uint)get_local_id(1);

    __local T As[TS][TS];
    __local T Bs[TS][TS];

    T acc = (T)0;
    const uint tiles = (K + TS - 1) / TS;
    for (uint t = 0; t < tiles; ++t) {
        const uint a_col = t * TS + lx;
        const uint b_row = t * TS + ly;
        As[ly][lx] = (row < M && a_col < K) ? A[(size_t)row * K + a_col] : (T)0;
        Bs[ly][lx] = (b_row < K && col < N) ? B[(size_t)b_row * N + col] : (T)0;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint e = 0; e < TS; ++e) {
            acc += As[ly][e] * Bs[e][lx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) {
        C[(size_t)row * N + col] = acc;
    }
}
)CLC"};

}  // namespace kernels
}  // namespace gpu::detail
