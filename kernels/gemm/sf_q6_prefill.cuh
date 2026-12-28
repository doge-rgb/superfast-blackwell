#pragma once
#include <cuda_runtime.h>
#include "sf_pdl.cuh"

namespace sf::kernels::gemm_internal {

// Packed activation slabs expose one contiguous uint2 per MMA lane
// and one contiguous float2 per output-token pair. Q6_K never uses
// the Q8_1 sums. The same workspace has space for the padded tail.
template<int Tokens>
struct alignas(16) Q6ActSlab {
    uint2 q[8][Tokens / 8][32];
    float d[8][Tokens];
};

template<int Tokens>
__device__ __forceinline__ void pack_q6_slab(const float* x, Q6ActSlab<Tokens>* dst,
                                             int cols, int M, int kb, int tile, int tid) {
    const int m = tile * Tokens + tid / 4;
    const int p = kb & 7;
    const int t = tid & 3;
    const float* row = x + min(m, M - 1) * cols + kb * 32 + t * 4;
    const auto a = *reinterpret_cast<const float4*>(row);
    const auto b = *reinterpret_cast<const float4*>(row + 16);
    auto mag = [](float4 v) { return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w))); };
    float mx = fmaxf(mag(a), mag(b));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 4));
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    auto pack4 = [&](float4 v) {
        auto q = [&](float value) {return unsigned(max(-127,min(127,__float2int_rn(value * inv)))) & 255u;};
        return q(v.x) | (q(v.y) << 8) | (q(v.z) << 16) | (q(v.w) << 24);
    };
    auto& slab = dst[tile * (cols / 256) + (kb >> 3)];
    slab.q[p][tid / 32][tid & 31] = make_uint2(pack4(a), pack4(b));
    if (t == 0) slab.d[p][tid / 4] = mx * (1.0f / 127.0f);
}

template<int Tokens>
__global__ void quantize_q6_prefill_kernel(const float* __restrict__ x,
                                            Q6ActSlab<Tokens>* __restrict__ dst,
                                            int cols, int M) {
    pdl_wait();
    pdl_launch_dependents();
    pack_q6_slab(x, dst, cols, M, blockIdx.x, blockIdx.y, threadIdx.x);
}

} // namespace sf::kernels::gemm_internal
