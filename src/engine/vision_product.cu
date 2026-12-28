// Qwen3-VL BF16 projections. Each warp owns a 16x8 output tile.
#include "sf_gpu.hpp"
#include <cstdint>
namespace sf::vision {
__global__ void vision_mm(const float* x, const uint16_t* w, float* y, int m, int n, int k) {
#if defined(__CUDA_ARCH__)
    int lane = threadIdx.x & 31;
    int group = lane >> 2, pair = 2*(lane&3);
    int row = blockIdx.y*16, col = blockIdx.x*32 + 8*(threadIdx.x/32);
    if (col>=n) return;
    float v0=0, v1=0, v2=0, v3=0;
    for (int i=0; i<k; i+=16) {
        uint32_t a[4];
        #pragma unroll
        for (int t=0; t<4; ++t) {
            const int r=row+group+8*(t&1);
            float2 f = r<m ? *reinterpret_cast<const float2*>(x+r*k+i+pair+8*(t>>1)) : make_float2(0,0);
            asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(a[t]) : "f"(f.y), "f"(f.x));
        }
        auto* b = reinterpret_cast<const uint32_t*>(w+(col+group)*k+i+pair);
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(v0),"+f"(v1),"+f"(v2),"+f"(v3)
            : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[4]));
    }
    if(row+group<m) *reinterpret_cast<float2*>(y+(row+group)*n+col+pair)=make_float2(v0,v1);
    if(row+group+8<m) *reinterpret_cast<float2*>(y+(row+group+8)*n+col+pair)=make_float2(v2,v3);
#endif
}
void project(const float* x, const uint16_t* w, float* y, int m, int n, int k, cudaStream_t stream) {
    vision_mm<<<dim3((n+31)/32,(m+15)/16),128,0,stream>>>(x,w,y,m,n,k);
}
}
