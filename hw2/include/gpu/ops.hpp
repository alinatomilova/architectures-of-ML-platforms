#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "gpu/buffer.hpp"
#include "gpu/detail/context.hpp"
#include "gpu/detail/kernels.hpp"
#include "gpu/functors.hpp"
#include "gpu/types.hpp"

namespace gpu {

namespace detail {

inline constexpr std::size_t kDefaultBlockSize = 256;
inline constexpr std::size_t kDefaultTileSize = 16;
inline constexpr std::size_t kMaxReduceGroups = 1024;

constexpr std::size_t ceil_div(std::size_t a, std::size_t b) { return (a + b - 1) / b; }
constexpr std::size_t round_up(std::size_t a, std::size_t b) { return ceil_div(a, b) * b; }
constexpr bool is_pow2(std::size_t v) { return v != 0 && (v & (v - 1)) == 0; }

inline std::string define(const std::string& name, const std::string& value) {
    return "#define " + name + " " + value + "\n";
}

inline void check_block_size(const Context& ctx, std::size_t block, const char* who) {
    if (block == 0 || block > ctx.max_work_group_size()) {
        throw std::invalid_argument(std::string(who) + ": invalid block size");
    }
}

inline void require_same_context(const std::shared_ptr<Context>& a,
                                 const std::shared_ptr<Context>& b, const char* who) {
    if (a != b) {
        throw std::invalid_argument(std::string(who) + ": buffers belong to different devices");
    }
}

template <class T>
void require_non_empty(const GPUBuffer<T>& buf, const char* who) {
    if (buf.empty()) {
        throw std::invalid_argument(std::string(who) + ": empty buffer");
    }
}

}  // namespace detail


// out[i] = Op(a[i], b[i])
template <class Op, class T>
GPUBuffer<T> gpu_binary(const GPUBuffer<T>& a, const GPUBuffer<T>& b,
                        std::size_t block_size = detail::kDefaultBlockSize) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("gpu_binary: size mismatch");
    }
    detail::require_non_empty(a, "gpu_binary");
    detail::require_same_context(a.context(), b.context(), "gpu_binary");
    auto& ctx = *a.context();
    detail::check_block_size(ctx, block_size, "gpu_binary");

    const std::size_t n = a.size();
    GPUBuffer<T> out(a.context(), n);

    const std::string defines = detail::define("T", TypeTraits<T>::cl_name) +
                                detail::define("OP(a,b)", Op::cl_expr);
    ctx.launch(detail::kernels::binary, defines, TypeTraits<T>::is_fp64,
               detail::NDRange(detail::round_up(n, block_size)), detail::NDRange(block_size),
               {detail::KernelArg::buffer(a.memory()), detail::KernelArg::buffer(b.memory()),
                detail::KernelArg::buffer(out.memory()),
                detail::KernelArg::scalar<std::uint64_t>(n)});
    return out;
}

// out[i] = Op(a[i])
template <class Op, class T>
GPUBuffer<typename Op::template result_t<T>> gpu_unary(
    const GPUBuffer<T>& in, std::size_t block_size = detail::kDefaultBlockSize) {
    using Out = typename Op::template result_t<T>;
    detail::require_non_empty(in, "gpu_unary");
    auto& ctx = *in.context();
    detail::check_block_size(ctx, block_size, "gpu_unary");

    const std::size_t n = in.size();
    GPUBuffer<Out> out(in.context(), n);

    const std::string defines = detail::define("T", TypeTraits<T>::cl_name) +
                                detail::define("OUT_T", TypeTraits<Out>::cl_name) +
                                detail::define("OP(x)", Op::cl_expr);
    ctx.launch(detail::kernels::unary, defines,
               TypeTraits<T>::is_fp64 || TypeTraits<Out>::is_fp64,
               detail::NDRange(detail::round_up(n, block_size)), detail::NDRange(block_size),
               {detail::KernelArg::buffer(in.memory()), detail::KernelArg::buffer(out.memory()),
                detail::KernelArg::scalar<std::uint64_t>(n)});
    return out;
}


template <class Op = ops::Add, class T>
GPUBuffer<T> gpu_reduce(const GPUBuffer<T>& in, std::size_t block_size = detail::kDefaultBlockSize) {
    detail::require_non_empty(in, "gpu_reduce");
    auto& ctx = *in.context();
    detail::check_block_size(ctx, block_size, "gpu_reduce");
    if (!detail::is_pow2(block_size)) {
        throw std::invalid_argument("gpu_reduce: block size must be a power of two");
    }

    const std::string defines =
        detail::define("T", TypeTraits<T>::cl_name) +
        detail::define("IDENTITY", std::string("((T)(") + Op::cl_identity + "))") +
        detail::define("OP(a,b)", Op::cl_expr);

    const GPUBuffer<T>* src = &in;
    GPUBuffer<T> partial;
    std::size_t n = in.size();
    do {
        const std::size_t groups = std::min(detail::ceil_div(n, block_size), detail::kMaxReduceGroups);
        GPUBuffer<T> out(in.context(), groups);
        ctx.launch(detail::kernels::reduce, defines, TypeTraits<T>::is_fp64,
                   detail::NDRange(groups * block_size), detail::NDRange(block_size),
                   {detail::KernelArg::buffer(src->memory()),
                    detail::KernelArg::buffer(out.memory()),
                    detail::KernelArg::scalar<std::uint64_t>(n),
                    detail::KernelArg::local(block_size * sizeof(T))});
        partial = std::move(out);
        src = &partial;
        n = groups;
    } while (n > 1);
    return partial;
}

template <class T>
GPUBuffer<T> gpu_sum(const GPUBuffer<T>& in, std::size_t block_size = detail::kDefaultBlockSize) {
    return gpu_reduce<ops::Add>(in, block_size);
}

template <class T>
GPUBuffer<float_result_t<T>> gpu_mean(const GPUBuffer<T>& in,
                                      std::size_t block_size = detail::kDefaultBlockSize) {
    using Out = float_result_t<T>;
    GPUBuffer<T> sum = gpu_sum(in, block_size);
    auto& ctx = *in.context();

    GPUBuffer<Out> mean(in.context(), 1);
    const std::string defines = detail::define("T", TypeTraits<T>::cl_name) +
                                detail::define("OUT_T", TypeTraits<Out>::cl_name);
    ctx.launch(detail::kernels::finalize_mean, defines,
               TypeTraits<T>::is_fp64 || TypeTraits<Out>::is_fp64,
               detail::NDRange(1), detail::NDRange(1),
               {detail::KernelArg::buffer(sum.memory()), detail::KernelArg::buffer(mean.memory()),
                detail::KernelArg::scalar<std::uint64_t>(in.size())});
    return mean;
}

template <class T>
GPUBuffer<T> gpu_matmul(std::size_t m, std::size_t n, std::size_t k, const GPUBuffer<T>& a,
                        const GPUBuffer<T>& b, std::size_t tile = detail::kDefaultTileSize) {
    constexpr std::size_t kMaxDim = std::numeric_limits<std::uint32_t>::max();
    if (m == 0 || n == 0 || k == 0 || m > kMaxDim || n > kMaxDim || k > kMaxDim) {
        throw std::invalid_argument("gpu_matmul: m, n, k must be in [1, 2^32 - 1]");
    }
    if (a.size() != m * k || b.size() != k * n) {
        throw std::invalid_argument("gpu_matmul: buffer sizes do not match m, n, k");
    }
    detail::require_same_context(a.context(), b.context(), "gpu_matmul");
    auto& ctx = *a.context();
    if (tile == 0 || tile * tile > ctx.max_work_group_size()) {
        throw std::invalid_argument("gpu_matmul: invalid tile size");
    }

    GPUBuffer<T> c(a.context(), m * n);
    const std::string defines = detail::define("T", TypeTraits<T>::cl_name) +
                                detail::define("TS", std::to_string(tile));
    ctx.launch(detail::kernels::matmul, defines, TypeTraits<T>::is_fp64,
               detail::NDRange(detail::round_up(n, tile), detail::round_up(m, tile)),
               detail::NDRange(tile, tile),
               {detail::KernelArg::buffer(a.memory()), detail::KernelArg::buffer(b.memory()),
                detail::KernelArg::buffer(c.memory()),
                detail::KernelArg::scalar<std::uint32_t>(static_cast<std::uint32_t>(m)),
                detail::KernelArg::scalar<std::uint32_t>(static_cast<std::uint32_t>(n)),
                detail::KernelArg::scalar<std::uint32_t>(static_cast<std::uint32_t>(k))});
    return c;
}


template <class T>
GPUBuffer<T> gpu_add(const GPUBuffer<T>& a, const GPUBuffer<T>& b,
                     std::size_t block_size = detail::kDefaultBlockSize) {
    return gpu_binary<ops::Add>(a, b, block_size);
}
template <class T>
GPUBuffer<T> gpu_sub(const GPUBuffer<T>& a, const GPUBuffer<T>& b,
                     std::size_t block_size = detail::kDefaultBlockSize) {
    return gpu_binary<ops::Sub>(a, b, block_size);
}
template <class T>
GPUBuffer<T> gpu_mul(const GPUBuffer<T>& a, const GPUBuffer<T>& b,
                     std::size_t block_size = detail::kDefaultBlockSize) {
    return gpu_binary<ops::Mul>(a, b, block_size);
}
template <class T>
GPUBuffer<T> gpu_div(const GPUBuffer<T>& a, const GPUBuffer<T>& b,
                     std::size_t block_size = detail::kDefaultBlockSize) {
    return gpu_binary<ops::Div>(a, b, block_size);
}
template <class T>
GPUBuffer<float_result_t<T>> gpu_silu(const GPUBuffer<T>& x,
                                      std::size_t block_size = detail::kDefaultBlockSize) {
    return gpu_unary<ops::Silu>(x, block_size);
}
template <class T>
GPUBuffer<float_result_t<T>> gpu_gelu(const GPUBuffer<T>& x,
                                      std::size_t block_size = detail::kDefaultBlockSize) {
    return gpu_unary<ops::Gelu>(x, block_size);
}

}  // namespace gpu
