#pragma once

#include <cmath>
#include "gpu/types.hpp"

namespace gpu::ops {

struct Add {
    static constexpr const char* cl_expr = "((a) + (b))";
    static constexpr const char* cl_identity = "0";
    template <class T>
    T operator()(const T& a, const T& b) const { return a + b; }
};

struct Sub {
    static constexpr const char* cl_expr = "((a) - (b))";
    template <class T>
    T operator()(const T& a, const T& b) const { return a - b; }
};

struct Mul {
    static constexpr const char* cl_expr = "((a) * (b))";
    static constexpr const char* cl_identity = "1";
    template <class T>
    T operator()(const T& a, const T& b) const { return a * b; }
};

struct Div {
    static constexpr const char* cl_expr = "((a) / (b))";
    template <class T>
    T operator()(const T& a, const T& b) const { return a / b; }
};


struct Silu {
    template <class T>
    using result_t = float_result_t<T>;

    static constexpr const char* cl_expr = "((x) / ((OUT_T)1 + exp(-(x))))";

    template <class T>
    result_t<T> operator()(T value) const {
        using R = result_t<T>;
        const R x = static_cast<R>(value);
        return x / (R(1) + std::exp(-x));
    }
};

struct Gelu {
    template <class T>
    using result_t = float_result_t<T>;

    static constexpr const char* cl_expr =
        "((OUT_T)0.5 * (x) * ((OUT_T)1 + tanh((OUT_T)0.7978845608028654 * "
        "((x) + (OUT_T)0.044715 * (x) * (x) * (x)))))";

    template <class T>
    result_t<T> operator()(T value) const {
        using R = result_t<T>;
        const R x = static_cast<R>(value);
        const R k = static_cast<R>(0.7978845608028654);
        const R c = static_cast<R>(0.044715);
        return R(0.5) * x * (R(1) + std::tanh(k * (x + c * x * x * x)));
    }
};

}  // namespace gpu::ops
