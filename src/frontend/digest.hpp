#pragma once
#include <arm_neon.h>
#include <array>
#include <cstring>
#include <string_view>

namespace sf {
// ARMv8 SHA2, for streaming large contiguous mapped sections on GB10.
[[gnu::target("+crypto")]]
inline std::array<unsigned char,32> sha256(std::string_view bytes) {
    static constexpr uint32_t init[] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                                         0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    static constexpr uint32_t k[] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    auto a = vld1q_u32(init), b = vld1q_u32(init+4);
    const auto* data = reinterpret_cast<const uint8_t*>(bytes.data());
    uint8_t tail[128]{};
    const size_t n = bytes.size(), rem = n % 64, padded = rem < 56 ? 64 : 128;
    if (rem) std::memcpy(tail, data + n - rem, rem);
    tail[rem] = 128;
    const uint64_t bits = __builtin_bswap64(n * 8);
    std::memcpy(tail+padded-8, &bits, 8);
    for (size_t off=0; off<n-rem+padded; off+=64) {
        auto* p = off < n-rem ? data+off : tail+(off-(n-rem));
        auto x = a, y = b;
        uint32x4_t w[4];
        for (int i=0;i<4;++i) w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p+16*i)));
        #pragma GCC unroll 16
        for (int i=0;i<16;++i) {
            const auto wk = vaddq_u32(w[i%4], vld1q_u32(k+4*i));
            const auto prev = x;
            x = vsha256hq_u32(x,y,wk);
            y = vsha256h2q_u32(y,prev,wk);
            if (i<12) w[i%4] = vsha256su1q_u32(vsha256su0q_u32(w[i%4],w[(i+1)%4]),w[(i+2)%4],w[(i+3)%4]);
        }
        a = vaddq_u32(a,x);
        b = vaddq_u32(b,y);
    }
    std::array<unsigned char,32> result;
    vst1q_u8(result.data(),vrev32q_u8(vreinterpretq_u8_u32(a)));
    vst1q_u8(result.data()+16,vrev32q_u8(vreinterpretq_u8_u32(b)));
    return result;
}
}
