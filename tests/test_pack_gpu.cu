// tests/test_pack_gpu.cu — Real sm_121a GPU kernel reads across zero-copy ATS & 253 GB/s WC UMA device pointers

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace sf::test {

namespace {

__global__ void verify_gpu_ptrs_kernel(const uint8_t* const* __restrict__ ptrs,
                                       const uint32_t* __restrict__ lens,
                                       int n_ptrs,
                                       uint64_t* __restrict__ out_fnv1a,
                                       float* __restrict__ out_first_f32,
                                       const float* const* __restrict__ scale_ptrs,
                                       float* __restrict__ out_scales) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_ptrs) return;

    const uint8_t* p = ptrs[idx];
    const uint32_t n = lens[idx];
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    out_fnv1a[idx] = h;

    if (n >= 4) {
        uint32_t u = static_cast<uint32_t>(p[0]) |
                     (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) |
                     (static_cast<uint32_t>(p[3]) << 24);
        out_first_f32[idx] = __uint_as_float(u);
    } else {
        out_first_f32[idx] = 0.0f;
    }

    if (scale_ptrs && scale_ptrs[idx]) {
        out_scales[idx] = *(scale_ptrs[idx]);
    } else {
        out_scales[idx] = 0.0f;
    }
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__global__ void bw_probe_kernel(const uint4* __restrict__ src, size_t n4, uint32_t* __restrict__ sink) {
    uint32_t acc = 0;
    constexpr size_t kBlockVecs = 256 * 8; // 32 KiB contiguous DRAM page tile per CTA step
    const size_t grid_vecs = (size_t)gridDim.x * kBlockVecs;
    for (size_t tile = (size_t)blockIdx.x * kBlockVecs; tile < n4; tile += grid_vecs) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const size_t idx = tile + (size_t)u * 256 + threadIdx.x;
            if (idx < n4) {
                uint4 v = ld_cs_u4(src + idx);
                acc ^= (v.x ^ v.y) ^ (v.z ^ v.w);
            }
        }
    }
    if (acc == 0xdeadbeefu) *sink = acc;
}

} // namespace

bool run_gpu_pointer_audit(const uint8_t* const* h_dev_ptrs,
                           const uint32_t* h_lens,
                           const float* const* h_scale_dev_ptrs,
                           int n_ptrs,
                           uint64_t* h_out_fnv1a,
                           float* h_out_first_f32,
                           float* h_out_scales) {
    if (n_ptrs <= 0) return false;
    const uint8_t** d_ptrs = nullptr;
    uint32_t* d_lens = nullptr;
    const float** d_scales_in = nullptr;
    uint64_t* d_fnv = nullptr;
    float* d_f32 = nullptr;
    float* d_sc_out = nullptr;

    bool ok = cudaMalloc((void**)&d_ptrs, n_ptrs * sizeof(uint8_t*)) == cudaSuccess &&
              cudaMalloc((void**)&d_lens, n_ptrs * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc((void**)&d_scales_in, n_ptrs * sizeof(float*)) == cudaSuccess &&
              cudaMalloc((void**)&d_fnv, n_ptrs * sizeof(uint64_t)) == cudaSuccess &&
              cudaMalloc((void**)&d_f32, n_ptrs * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**)&d_sc_out, n_ptrs * sizeof(float)) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(d_ptrs, h_dev_ptrs, n_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_lens, h_lens, n_ptrs * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_scales_in, h_scale_dev_ptrs, n_ptrs * sizeof(float*), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        verify_gpu_ptrs_kernel<<<(n_ptrs + 63) / 64, 64>>>(d_ptrs, d_lens, n_ptrs, d_fnv, d_f32, d_scales_in, d_sc_out);
        ok = cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) {
        ok = cudaMemcpy(h_out_fnv1a, d_fnv, n_ptrs * sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(h_out_first_f32, d_f32, n_ptrs * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(h_out_scales, d_sc_out, n_ptrs * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    if (d_ptrs) cudaFree(d_ptrs);
    if (d_lens) cudaFree(d_lens);
    if (d_scales_in) cudaFree(d_scales_in);
    if (d_fnv) cudaFree(d_fnv);
    if (d_f32) cudaFree(d_f32);
    if (d_sc_out) cudaFree(d_sc_out);
    return ok;
}

double measure_gpu_slab_bandwidth_gbps(const void* dev_ptr, size_t bytes) {
    if (!dev_ptr || bytes < 1024) return 0.0;
    uint32_t* d_sink = nullptr;
    if (cudaMalloc(&d_sink, 16) != cudaSuccess) return 0.0;
    const size_t n4 = bytes / 16;
    bw_probe_kernel<<<192, 256>>>((const uint4*)dev_ptr, n4, d_sink);
    cudaDeviceSynchronize();

    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int iters = 6;
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) {
        bw_probe_kernel<<<192, 256>>>((const uint4*)dev_ptr, n4, d_sink);
    }
    cudaEventRecord(b);
    cudaDeviceSynchronize();
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(d_sink);
    return ms > 0.0f ? ((double)bytes * iters / 1e9) / (ms / 1e3) : 0.0;
}

} // namespace sf::test
