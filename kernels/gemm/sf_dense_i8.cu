// Attention projections with a cached INT8 weight image. Each 128-value
// group contributes one exact int32 dot and one scaled FP32 term. The
// split-K decoder and the tiled prefill path sum those terms in K order.
#include "sf_gemm_common.cuh"
#include "sf_pdl.cuh"

namespace sf::kernels::gemm_internal {
namespace {

struct Output {
    const uint4* q;
    const float2* scales;
    float* y;
    int rows;
};

struct Targets {
    Output a, b, c;

    __device__ __forceinline__ Output select(int& row) const {
        if (row < a.rows) return a;
        row -= a.rows;
        if (row < b.rows) return b;
        row -= b.rows;
        return c;
    }
};

// Pack eight rows into the four B fragments of each INT8 K group.
// For a partial tile, duplicate the last input row and mask stores.
__global__ void dense_i8_pack(const float* __restrict__ x, uint2* __restrict__ dst,
                              float* __restrict__ scales, int M) {
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.y * 8 + lane / 4;
    const int k = (threadIdx.x / 32) * 32 + (lane & 3) * 4;
    const int group = blockIdx.y * gridDim.x + blockIdx.x;
    const float* src = x + (min(m, M - 1) * gridDim.x + blockIdx.x) * 128 + k;
    pdl_wait();
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 16);
    auto mag = [](float4 v) {
        return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    };
    float mx = fmaxf(mag(a), mag(b));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 4));
    __shared__ float partial[4][8];
    if (!(lane & 3)) partial[threadIdx.x >> 5][lane / 4] = mx;
    __syncthreads();
    pdl_launch_dependents();
    mx = fmaxf(fmaxf(partial[0][lane / 4], partial[1][lane / 4]),
               fmaxf(partial[2][lane / 4], partial[3][lane / 4]));
    const float inv = mx > 0 ? 127.0f / mx : 0.0f;
    auto pack = [&](float4 f) {
        auto q = [&](float v) {
            return unsigned(max(-127, min(127, __float2int_rn(v * inv)))) & 255u;
        };
        return q(f.x) | (q(f.y) << 8) | (q(f.z) << 16) | (q(f.w) << 24);
    };
    dst[group * 128 + threadIdx.x] = make_uint2(pack(a), pack(b));
    if (threadIdx.x < 32 && !(lane & 3)) scales[group * 8 + lane / 4] = mx * (1.0f / 127.0f);
}

__device__ __forceinline__ void dot32(int (&d)[4], uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ float4 scaled(const int (&d)[4], float2 w, float2 x) {
    return make_float4(__fmul_rn(float(d[0]), w.x * x.x), __fmul_rn(float(d[1]), w.x * x.y),
                       __fmul_rn(float(d[2]), w.y * x.x), __fmul_rn(float(d[3]), w.y * x.y));
}

__device__ __forceinline__ void add(float4& a, float4 b) {
    a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
}

__device__ __forceinline__ void store(Output out, int m, int r, int M, float4 v) {
    if (m < M) {
        out.y[m * out.rows + r] = v.x;
        out.y[m * out.rows + r + 8] = v.z;
    }
    if (m + 1 < M) {
        out.y[(m + 1) * out.rows + r] = v.y;
        out.y[(m + 1) * out.rows + r + 8] = v.w;
    }
}

// Groups of eight warps read independent K sections. Each output warp
// reduces one 8-token tile, always in the same order as the wide kernel.
template<int MT>
__global__ __launch_bounds__(256)
void dense_i8_decode(Targets target, const uint2* __restrict__ x,
                     const float2* __restrict__ scales, int groups, int M) {
    __shared__ float4 partial[8][MT][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int r = blockIdx.x * 16;
    const Output out = target.select(r);
    const int wt = r / 16 * groups + warp;
    // Keep the acquire outside the loop. A conditional acquire permits
    // speculative input loads on the first iteration.
    uint4 w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = out.q[wt * 128 + i * 32 + lane];
    float2 dw = out.scales[wt * 8 + lane / 4];
    pdl_wait();
    pdl_launch_dependents();
    float4 acc{};
    for (int base = 0; base < groups; base += 8) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int xt = min(m, (M - 1) / 8) * groups + base + warp;
            int dot[4] = {};
            #pragma unroll
            for (int i = 0; i < 4; ++i) dot32(dot, w[i], x[xt * 128 + i * 32 + lane]);
            partial[warp][m][lane] = scaled(dot, dw, scales[xt * 4 + (lane & 3)]);
        }
        if (base + 8 < groups) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = out.q[(wt + base + 8) * 128 + i * 32 + lane];
            dw = out.scales[(wt + base + 8) * 8 + lane / 4];
        }
        __syncthreads();
        if (warp < MT) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) add(acc, partial[i][warp][lane]);
        }
        __syncthreads();
    }
    if (warp < MT) store(out, warp * 8 + (lane & 3) * 2, r + lane / 4, M, acc);
}

// A warp owns a 32-token by 32-channel tile. Stage one complete K
// group at a time, overlapping the next asynchronous copy with IMMA.
// Rows are pre-swizzled, so all shared vector reads are contiguous.
template<int BM>
__global__ __launch_bounds__(BM * 2)
void dense_i8_prefill(Targets target, const uint2* __restrict__ x,
                      const float2* __restrict__ scales, int groups, int M) {
    constexpr int Threads = BM * 2;
    struct alignas(128) Stage {
        uint4 w[4][128];
        uint2 x[BM / 8][128];
    };
    __shared__ Stage smem[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n0 = (warp & 1) * 2, t0 = (warp >> 1) * 4;
    // A complete QKV projection exceeds L2. Visit a strip of prompt
    // tiles per weight tile before moving to the next 64 output channels.
    // K=4096 output projections already fit and benefit from reusing X.
    int row0 = blockIdx.y * BM;
    int r = blockIdx.x * 64;
    if (BM == 128 && groups == 16 && gridDim.y > 1) {
        constexpr int strip = 16;
        const int first = blockIdx.y / strip * strip;
        const int count = min(int(gridDim.y) - first, strip);
        const int linear = (blockIdx.y - first) * gridDim.x + blockIdx.x;
        row0 = (first + linear % count) * BM;
        r = linear / count * 64;
    }
    const Output out = target.select(r);
    const int wt = r / 16 * groups;
    const int tail = (M - 1) / 8;

    auto stage = [&](int k) {
        Stage& dst = smem[k & 1];
        #pragma unroll
        for (int j = tid; j < 4 * 128; j += Threads) {
            const int n = j / 128;
            cp_async16_cg(&dst.w[n][j & 127], out.q + (wt + n * groups + k) * 128 + (j & 127));
        }
        if (!k) pdl_wait();
        #pragma unroll
        for (int j = tid; j < BM * 8; j += Threads) {
            const int m = j / 64;
            const int idx = min(row0 / 8 + m, tail) * groups + k;
            cp_async16_cg(&dst.x[m][(j & 63) * 2], x + idx * 128 + (j & 63) * 2);
        }
        cp_async_commit();
    };
    float4 acc[2][4] = {};
    stage(0);
    for (int k = 0; k < groups; ++k) {
        float2 dw[2], dx[4];
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            dw[n] = out.scales[(wt + (n0 + n) * groups + k) * 8 + lane / 4];
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            dx[m] = scales[(min(row0 / 8 + t0 + m, tail) * groups + k) * 4 + (lane & 3)];
        cp_async_wait<0>();
        __syncthreads();
        if (k + 1 < groups) stage(k + 1);
        int dot[2][4][4] = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int off = i * 32 + lane;
            uint2 b[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) b[m] = smem[k & 1].x[t0 + m][off];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint4 a = smem[k & 1].w[n0 + n][off];
                #pragma unroll
                for (int m = 0; m < 4; ++m) dot32(dot[n][m], a, b[m]);
            }
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) add(acc[n][m], scaled(dot[n][m], dw[n], dx[m]));
        }
    }
    pdl_launch_dependents();
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            store(out, row0 + (t0 + m) * 8 + (lane & 3) * 2,
                  r + (n0 + n) * 16 + lane / 4, M, acc[n][m]);
    }
}
} // namespace

static void launch_dense_tiles(Targets target, const uint2* q, const float2* scales,
                               int rows, int groups, int m, cudaStream_t stream) {
    if (m <= 32) {
        const auto kernel = m <= 8 ? dense_i8_decode<1> : m <= 16 ? dense_i8_decode<2> : dense_i8_decode<4>;
        launch_pdl(rows / 16, 256, stream, kernel, target, q, scales, groups, m);
    } else if (m <= 64) {
        launch_pdl(dim3(rows / 64, 1), 128, stream, dense_i8_prefill<64>, target, q, scales, groups, m);
    } else {
        launch_pdl(dim3(rows / 64, (m + 127) / 128), 256, stream,
                   dense_i8_prefill<128>, target, q, scales, groups, m);
    }
}

void launch_gdn_i8_projection(GdnQ6Projection input, float* y, int M, cudaStream_t stream) {
    Targets target{};
    target.a = {input.fragments, input.scales, y, kHiddenSize};
    launch_dense_tiles(target, input.i8.codes, reinterpret_cast<const float2*>(input.i8.scales),
                       kHiddenSize, kGdnValueDim / 128, M, stream);
}

bool launch_dense_i8(const float* x, int M, const GemmWeightCache* cache, void* workspace,
                     cudaStream_t stream, const LinearWeight& a, float* ya,
                     const LinearWeight* b, float* yb, const LinearWeight* c, float* yc) {
    if (!cache || !workspace || a.dtype != TensorDType::Q6_K) return false;
    Targets target{};
    auto bind = [&](const LinearWeight& w, float* y, Output& out) {
        const auto* p = cache->find_projection(w);
        if (!p || !p->scales || w.cols != a.cols) return false;
        out = {p->fragments, reinterpret_cast<const float2*>(p->scales), y, w.rows};
        return true;
    };
    if (!bind(a, ya, target.a) || (b && !bind(*b, yb, target.b)) ||
        (c && !bind(*c, yc, target.c))) return false;
    const int groups = a.cols / 128;
    const int rows = target.a.rows + target.b.rows + target.c.rows;
    const auto ws = make_workspace_view(workspace);
    auto* q = reinterpret_cast<uint2*>(ws.f16_act);
    auto* scales = reinterpret_cast<float2*>(ws.q8_act);
    for (int start = 0; start < M; start += kWorkspaceChunkM) {
        const int m = min(kWorkspaceChunkM, M - start);
        const int tiles = (m + 7) / 8;
        launch_pdl(dim3(groups, tiles), 128, stream, dense_i8_pack,
                   x + size_t(start) * a.cols, q, reinterpret_cast<float*>(scales), m);
        launch_dense_tiles(target, q, scales, rows, groups, m, stream);
        target.a.y += size_t(m) * target.a.rows;
        if (b) target.b.y += size_t(m) * target.b.rows;
        if (c) target.c.y += size_t(m) * target.c.rows;
    }
    return true;
}
} // namespace sf::kernels::gemm_internal
