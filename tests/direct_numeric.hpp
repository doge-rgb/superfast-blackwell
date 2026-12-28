#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

// Independent CPU references for the two Direct test programs. Keep each
// rounding point in the same place as the original reference implementation.
namespace direct_numeric {
inline uint16_t bf16_bits(float x) {
    const auto bits = std::bit_cast<uint32_t>(x);
    if (std::isnan(x)) return 0x7fff;
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline float round_e4m3(float x) {
    if (std::isnan(x) || x == 0) return x;
    if (std::abs(x) >= 448.f) return std::copysign(448.f,x);
    const int unit = std::max(-9, std::ilogb(x)-3);
    return std::ldexp(std::nearbyint(std::ldexp(x, -unit)), unit);
}
} // namespace direct_numeric
