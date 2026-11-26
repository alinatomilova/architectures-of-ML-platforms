#pragma once

#include <cstdint>
#include <type_traits>

namespace gpu {

using float32_t = float;
using float64_t = double;

// Поддерживаемые типы данных
template <class T>
inline constexpr bool is_supported_v =
    std::is_same_v<T, std::int32_t> || std::is_same_v<T, float> || std::is_same_v<T, double>;


template <class T>
struct TypeTraits;

template <>
struct TypeTraits<std::int32_t> {
    static constexpr const char* cl_name = "int";
    static constexpr bool is_fp64 = false;
};
template <>
struct TypeTraits<float> {
    static constexpr const char* cl_name = "float";
    static constexpr bool is_fp64 = false;
};
template <>
struct TypeTraits<double> {
    static constexpr const char* cl_name = "double";
    static constexpr bool is_fp64 = true;
};

// Тип результата для операций (SiLU, GELU, mean)
template <class T>
using float_result_t = std::conditional_t<std::is_integral_v<T>, float, T>;

}  // namespace gpu
