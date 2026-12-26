// superfast-blackwell/bench/roofline_probe.cu
// Lightweight (<256 MiB GPU RAM) Blackwell sm_121a Hardware Roofline Microbenchmark
// Measures:
//   (a) Sustained GPU unified-memory read bandwidth (cudaMalloc & zero-copy cudaHostRegisterMapped)
//   (b) L2 cache size (API + empirical working-set sweep via L1-bypassed ld.global.cg) & L2 bandwidth
//   (c) sm_121a Tensor Core TFLOPS: NVFP4 (e2m1/ue4m3), MXFP4 (e2m1/ue8m0), MXFP8xMXFP4, MXFP8, BF16
//   (d) Minimal CUDA Graph launch latency (1-node, 64-node, 320-node full-model proxy, vs raw launch)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                                      \
    do {                                                                                      \
        cudaError_t err__ = (call);                                                           \
        if (err__ != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(err__), static_cast<int>(err__));                 \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

// -----------------------------------------------------------------------------
// (a) Unified Memory Streaming Read & Copy Kernels
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint4 load_streaming(const uint4* src) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src));
    return v;
}

__global__ void stream_read_evict_first_kernel(const uint4* __restrict__ src, size_t n_vec,
                                               uint32_t* __restrict__ sink) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (; i + 3 * stride < n_vec; i += 4 * stride) {
        const uint4 v0 = load_streaming(src + i);
        const uint4 v1 = load_streaming(src + i + stride);
        const uint4 v2 = load_streaming(src + i + 2 * stride);
        const uint4 v3 = load_streaming(src + i + 3 * stride);
        acc ^= (v0.x ^ v0.y ^ v0.z ^ v0.w) ^ (v1.x ^ v1.y ^ v1.z ^ v1.w) ^
               (v2.x ^ v2.y ^ v2.z ^ v2.w) ^ (v3.x ^ v3.y ^ v3.z ^ v3.w);
    }
    // Include every remaining vector if the grid or working set changes.
    for (; i < n_vec; i += stride) {
        const uint4 v = load_streaming(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) {
        *sink = acc;
    }
}

__global__ void stream_copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                   size_t n_vec) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        const uint4 v = load_streaming(src + i);
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                     :
                     : "l"(dst + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
}

// -----------------------------------------------------------------------------
// (b) L2 Cache Bandwidth & Capacity Sweep Kernel (L1-bypassed ld.global.cg)
// -----------------------------------------------------------------------------
__global__ void l2_working_set_read_kernel(const uint4* __restrict__ buf, size_t n_vec,
                                           int repeats, uint32_t* __restrict__ sink) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;

    for (int r = 0; r < repeats; ++r) {
        for (size_t i = tid; i < n_vec; i += stride) {
            uint4 v;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(buf + i));
            acc ^= (v.x + v.z) ^ (v.y + v.w);
        }
    }
    if (acc == 0xCAFEBABEu) {
        *sink = acc;
    }
}

// -----------------------------------------------------------------------------
// (c) Blackwell sm_121a Tensor Core MMA wrappers & Roofline Kernels
// -----------------------------------------------------------------------------

// 1. NVFP4: e2m1 x e2m1, block-16 ue4m3 scale (m16n8k64 -> 16384 FLOPs/inst)
__device__ __forceinline__ void mma_nvfp4_k64_ue4m3(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1,
                                                    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#endif
}

// 2. MXFP4: e2m1 x e2m1, block-32 ue8m0 scale (m16n8k64 -> 16384 FLOPs/inst)
__device__ __forceinline__ void mma_mxfp4_k64_ue8m0(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1,
                                                    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#endif
}

// 3. MXFP8 x MXFP4: e4m3 x e2m1, block-32 ue8m0 scale (m16n8k32 -> 8192 FLOPs/inst)
__device__ __forceinline__ void mma_mxfp8x4_k32_ue8m0(float (&d)[4], const uint32_t (&a)[4],
                                                      uint32_t b0, uint32_t b1,
                                                      uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#endif
}

// 4. MXFP8: e4m3 x e4m3, block-32 ue8m0 scale (m16n8k32 -> 8192 FLOPs/inst)
__device__ __forceinline__ void mma_mxfp8_k32_ue8m0(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1,
                                                    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#endif
}

// 5. BF16: bf16 x bf16 -> f32 (m16n8k16 -> 4096 FLOPs/inst)
__device__ __forceinline__ void mma_bf16_k16(float (&d)[4], const uint32_t (&a)[4],
                                             uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// 6. INT8: s8 x s8 -> s32 (m16n8k32 -> 8192 OPs/inst)
__device__ __forceinline__ void mma_int8_k32(int32_t (&d)[4], const uint32_t (&a)[4],
                                             uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

constexpr int kMmasPerWarpIteration = 8;

__global__ __launch_bounds__(256, 4) void tensor_core_int8_roofline_kernel(
    uint32_t a_val, uint32_t b_val, int iters, float* __restrict__ out) {
    uint32_t a[4] = {a_val, a_val, a_val, a_val};
    uint32_t b0 = b_val, b1 = b_val;
    int32_t c[kMmasPerWarpIteration][4];
    #pragma unroll
    for (int u = 0; u < kMmasPerWarpIteration; ++u) c[u][0] = c[u][1] = c[u][2] = c[u][3] = 0;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmasPerWarpIteration; ++u) {
            mma_int8_k32(c[u], a, b0, b1);
        }
    }
    int32_t sum = 0;
    #pragma unroll
    for (int u = 0; u < kMmasPerWarpIteration; ++u) sum += c[u][0] + c[u][1] + c[u][2] + c[u][3];
    if (blockIdx.x == 0 && threadIdx.x == 0 && out != nullptr) {
        out[0] = static_cast<float>(c[0][0]);
        out[1] = static_cast<float>(sum);
    } else if (sum == -1234567) {
        out[threadIdx.x & 1] = static_cast<float>(sum);
    }
}

enum class MmaMode : int {
    NVFP4_UE4M3 = 0,
    MXFP4_UE8M0 = 1,
    MXFP8X4_UE8M0 = 2,
    MXFP8_UE8M0 = 3,
    BF16_F32 = 4
};

template <MmaMode Mode>
__global__ __launch_bounds__(256, 4) void tensor_core_roofline_kernel(
    uint32_t a_val, uint32_t b_val, uint32_t sf_val, int iters, float* __restrict__ out) {
    uint32_t a[4] = {a_val, a_val, a_val, a_val};
    uint32_t b0 = b_val;
    uint32_t b1 = b_val;
    uint32_t sfa = sf_val;
    uint32_t sfb = sf_val;

    float c[kMmasPerWarpIteration][4];
    #pragma unroll
    for (int u = 0; u < kMmasPerWarpIteration; ++u) {
        c[u][0] = 0.0f;
        c[u][1] = 0.0f;
        c[u][2] = 0.0f;
        c[u][3] = 0.0f;
    }

    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < kMmasPerWarpIteration; ++u) {
            if constexpr (Mode == MmaMode::NVFP4_UE4M3) {
                mma_nvfp4_k64_ue4m3(c[u], a, b0, b1, sfa, sfb);
            } else if constexpr (Mode == MmaMode::MXFP4_UE8M0) {
                mma_mxfp4_k64_ue8m0(c[u], a, b0, b1, sfa, sfb);
            } else if constexpr (Mode == MmaMode::MXFP8X4_UE8M0) {
                mma_mxfp8x4_k32_ue8m0(c[u], a, b0, b1, sfa, sfb);
            } else if constexpr (Mode == MmaMode::MXFP8_UE8M0) {
                mma_mxfp8_k32_ue8m0(c[u], a, b0, b1, sfa, sfb);
            } else {
                mma_bf16_k16(c[u], a, b0, b1);
            }
        }
    }

    float sum = 0.0f;
    #pragma unroll
    for (int u = 0; u < kMmasPerWarpIteration; ++u) {
        sum += c[u][0] + c[u][1] + c[u][2] + c[u][3];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && out != nullptr) {
        out[0] = c[0][0];
        out[1] = sum;
    } else if (sum == -1234567.0f) {
        out[threadIdx.x & 1] = sum;
    }
}

// -----------------------------------------------------------------------------
// (d) Minimal CUDA Graph Kernel
// -----------------------------------------------------------------------------
__global__ void graph_noop_kernel(uint32_t* __restrict__ counter) {
    if (threadIdx.x == 0 && counter == nullptr) {
        asm volatile("" ::: "memory");
    }
}

}  // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));

    int clock_khz = 0, mem_clock_khz = 0, bus_width = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev);

    int runtime_ver = 0, driver_ver = 0;
    cudaRuntimeGetVersion(&runtime_ver);
    cudaDriverGetVersion(&driver_ver);

    std::printf("=== BLACKWELL sm_121a HARDWARE & COMPILER ROOFLINE PROBE ===\n");
    std::printf("Device            : %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::printf("CUDA Driver / RT  : %d.%d / %d.%d\n",
                driver_ver / 1000, (driver_ver % 100) / 10,
                runtime_ver / 1000, (runtime_ver % 100) / 10);
    std::printf("SM Count          : %d SMs (max clock %.1f MHz)\n",
                prop.multiProcessorCount, clock_khz / 1000.0);
    std::printf("Unified / Managed : unifiedAddressing=%d managedMem=%d hostNativeAtomic=%d directManagedFromHost=%d\n",
                prop.unifiedAddressing, prop.managedMemory,
                prop.hostNativeAtomicSupported, prop.directManagedMemAccessFromHost);
    std::printf("Total Global Mem  : %.2f GiB (bus width %d-bit, mem clock %.1f MHz)\n",
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), bus_width, mem_clock_khz / 1000.0);
    std::printf("Reported L2 Cache : %.2f MiB (%d bytes), Persisting L2 Max: %.2f MiB\n",
                prop.l2CacheSize / (1024.0 * 1024.0), prop.l2CacheSize,
                prop.persistingL2CacheMaxSize / (1024.0 * 1024.0));
    std::printf("Shared Mem / SM   : %.1f KiB (opt-in per CTA: %.1f KiB), Regs/SM: %d\n\n",
                prop.sharedMemPerMultiprocessor / 1024.0,
                prop.sharedMemPerBlockOptin / 1024.0,
                prop.regsPerMultiprocessor);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t ev_start, ev_stop;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    uint32_t* d_sink = nullptr;
    float* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sink, 64));
    CHECK_CUDA(cudaMalloc(&d_out, 64));

    // -------------------------------------------------------------------------
    // (a) Sustained Unified-Memory Read & Copy Bandwidth (<256 MiB footprint)
    // -------------------------------------------------------------------------
    {
        constexpr size_t kBufBytes = 128ULL * 1024ULL * 1024ULL; // 128 MiB (>5x 24 MiB L2, <256 MiB cap)
        constexpr size_t kVecs = kBufBytes / sizeof(uint4);
        static_assert(kBufBytes % sizeof(uint4) == 0);
        // Each thread reads 16 groups of four vectors with this launch shape.
        constexpr int blocks = 512;
        constexpr int threads = 256;
        const int iters = 32; // 4 GiB total traffic

        // 1. cudaMalloc 128 MiB streaming read
        uint4* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, kBufBytes));
        CHECK_CUDA(cudaMemsetAsync(d_buf, 0x5A, kBufBytes, stream));
        for (int w = 0; w < 4; ++w) {
            stream_read_evict_first_kernel<<<blocks, threads, 0, stream>>>(d_buf, kVecs, d_sink);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            stream_read_evict_first_kernel<<<blocks, threads, 0, stream>>>(d_buf, kVecs, d_sink);
        }
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float ms_dev_read = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_dev_read, ev_start, ev_stop));
        double gbps_dev_read = (static_cast<double>(kBufBytes) * iters) / (ms_dev_read * 1e6);
        CHECK_CUDA(cudaFree(d_buf));

        // 2. Probe Zero-copy / Unified Memory variants (critical for .basalt mmap loader!)
        auto bench_uma_variant = [&](const char* name, uint4* dev_ptr) {
            for (int w = 0; w < 4; ++w) {
                stream_read_evict_first_kernel<<<blocks, threads, 0, stream>>>(dev_ptr, kVecs, d_sink);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaEventRecord(ev_start, stream));
            for (int i = 0; i < iters; ++i) {
                stream_read_evict_first_kernel<<<blocks, threads, 0, stream>>>(dev_ptr, kVecs, d_sink);
            }
            CHECK_CUDA(cudaEventRecord(ev_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(ev_stop));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            return (static_cast<double>(kBufBytes) * iters) / (ms * 1e6);
        };

        void* h_raw = nullptr;
        if (posix_memalign(&h_raw, 4096, kBufBytes) != 0 || h_raw == nullptr) {
            std::fprintf(stderr, "posix_memalign failed\n");
            return 1;
        }
        std::memset(h_raw, 0xA5, kBufBytes);

        cudaError_t err_ro = cudaHostRegister(h_raw, kBufBytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        double gbps_map_ro = 0.0;
        if (err_ro == cudaSuccess) {
            uint4* d_mapped = nullptr;
            CHECK_CUDA(cudaHostGetDevicePointer(&d_mapped, h_raw, 0));
            gbps_map_ro = bench_uma_variant("cudaHostRegisterMapped|ReadOnly", d_mapped);
            CHECK_CUDA(cudaHostUnregister(h_raw));
        } else {
            cudaGetLastError();
        }

        double gbps_map_read = 0.0;
        cudaError_t err_rw = cudaHostRegister(h_raw, kBufBytes, cudaHostRegisterMapped);
        if (err_rw == cudaSuccess) {
            uint4* d_mapped = nullptr;
            CHECK_CUDA(cudaHostGetDevicePointer(&d_mapped, h_raw, 0));
            gbps_map_read = bench_uma_variant("cudaHostRegisterMapped", d_mapped);
            CHECK_CUDA(cudaHostUnregister(h_raw));
        } else {
            cudaGetLastError();
        }
        std::free(h_raw);

        // Also test cudaHostAlloc(cudaHostAllocMapped), WriteCombined, and cudaMallocManaged (+Prefetch)
        double gbps_hostalloc = 0.0;
        void* h_pinned = nullptr;
        if (cudaHostAlloc(&h_pinned, kBufBytes, cudaHostAllocMapped) == cudaSuccess) {
            std::memset(h_pinned, 0x5A, kBufBytes);
            uint4* d_pinned = nullptr;
            CHECK_CUDA(cudaHostGetDevicePointer(&d_pinned, h_pinned, 0));
            gbps_hostalloc = bench_uma_variant("cudaHostAllocMapped", d_pinned);
            CHECK_CUDA(cudaFreeHost(h_pinned));
        } else {
            cudaGetLastError();
        }

        double gbps_hostalloc_wc = 0.0;
        void* h_wc = nullptr;
        if (cudaHostAlloc(&h_wc, kBufBytes, cudaHostAllocMapped | cudaHostAllocWriteCombined) == cudaSuccess) {
            std::memset(h_wc, 0x5A, kBufBytes);
            uint4* d_wc = nullptr;
            CHECK_CUDA(cudaHostGetDevicePointer(&d_wc, h_wc, 0));
            gbps_hostalloc_wc = bench_uma_variant("cudaHostAllocMapped|WC", d_wc);
            CHECK_CUDA(cudaFreeHost(h_wc));
        } else {
            cudaGetLastError();
        }

        double gbps_managed = 0.0, gbps_managed_pref = 0.0;
        uint4* d_managed = nullptr;
        if (cudaMallocManaged(&d_managed, kBufBytes) == cudaSuccess) {
            std::memset(d_managed, 0x5A, kBufBytes);
            gbps_managed = bench_uma_variant("cudaMallocManaged (host-touched)", d_managed);
            cudaMemLocation loc{};
            loc.type = cudaMemLocationTypeDevice;
            loc.id = dev;
            if (cudaMemPrefetchAsync(d_managed, kBufBytes, loc, 0, stream) == cudaSuccess) {
                CHECK_CUDA(cudaStreamSynchronize(stream));
                gbps_managed_pref = bench_uma_variant("cudaMallocManaged (prefetched->GPU)", d_managed);
            } else {
                cudaGetLastError();
            }
            CHECK_CUDA(cudaFree(d_managed));
        } else {
            cudaGetLastError();
        }

        // 3. cudaMalloc 64 MiB -> 64 MiB copy (128 MiB total footprint)
        constexpr size_t kHalfBytes = 64ULL * 1024ULL * 1024ULL;
        uint4 *d_src = nullptr, *d_dst = nullptr;
        CHECK_CUDA(cudaMalloc(&d_src, kHalfBytes));
        CHECK_CUDA(cudaMalloc(&d_dst, kHalfBytes));
        CHECK_CUDA(cudaMemsetAsync(d_src, 0x33, kHalfBytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_dst, 0x00, kHalfBytes, stream));
        for (int w = 0; w < 4; ++w) {
            stream_copy_kernel<<<blocks, threads, 0, stream>>>(d_src, d_dst, kHalfBytes / sizeof(uint4));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            stream_copy_kernel<<<blocks, threads, 0, stream>>>(d_src, d_dst, kHalfBytes / sizeof(uint4));
        }
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float ms_copy = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_copy, ev_start, ev_stop));
        double gbps_copy = (2.0 * static_cast<double>(kHalfBytes) * iters) / (ms_copy * 1e6);
        CHECK_CUDA(cudaFree(d_src));
        CHECK_CUDA(cudaFree(d_dst));

        std::printf("--- (a) Sustained Unified-Memory Bandwidth (128 MiB buffer, <256 MiB cap) ---\n");
        std::printf("  cudaMalloc Read-Only               : %7.2f GB/s (%.2f ms for 4.0 GiB)\n", gbps_dev_read, ms_dev_read);
        if (err_ro == cudaSuccess)
            std::printf("  cudaHostRegister(Mapped|ReadOnly)  : %7.2f GB/s\n", gbps_map_ro);
        else
            std::printf("  cudaHostRegister(Mapped|ReadOnly)  : %s (%d)\n", cudaGetErrorString(err_ro), static_cast<int>(err_ro));
        if (err_rw == cudaSuccess)
            std::printf("  cudaHostRegister(Mapped) Read-Only : %7.2f GB/s\n", gbps_map_read);
        else
            std::printf("  cudaHostRegister(Mapped)           : %s (%d)\n", cudaGetErrorString(err_rw), static_cast<int>(err_rw));
        std::printf("  cudaHostAlloc(Mapped) Read-Only    : %7.2f GB/s\n", gbps_hostalloc);
        std::printf("  cudaHostAlloc(Mapped|WC) Read-Only : %7.2f GB/s\n", gbps_hostalloc_wc);
        std::printf("  cudaMallocManaged (host-touched)   : %7.2f GB/s\n", gbps_managed);
        std::printf("  cudaMallocManaged (GPU-prefetched) : %7.2f GB/s\n", gbps_managed_pref);
        std::printf("  cudaMalloc Read+Write Copy         : %7.2f GB/s (%.2f ms for 4.0 GiB)\n\n", gbps_copy, ms_copy);
    }

    // -------------------------------------------------------------------------
    // (b) L2 Cache Bandwidth & Capacity Sweep (ld.global.cg bypasses L1)
    // -------------------------------------------------------------------------
    {
        std::printf("--- (b) L2 Cache Working-Set Sweep (ld.global.cg, L1 bypassed) ---\n");
        constexpr size_t kMaxBytes = 128ULL * 1024ULL * 1024ULL;
        uint4* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, kMaxBytes));
        CHECK_CUDA(cudaMemsetAsync(d_buf, 0x77, kMaxBytes, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        const std::vector<size_t> sizes_mib = {2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 128};
        const int blocks = prop.multiProcessorCount * 8;
        const int threads = 256;
        double peak_l2_gbps = 0.0;

        for (size_t mib : sizes_mib) {
            size_t bytes = mib * 1024ULL * 1024ULL;
            size_t n_vec = bytes / sizeof(uint4);
            // Target ~4 GiB read per point
            int repeats = static_cast<int>(std::max<size_t>(8, 4096 / mib));
            // Warmup L2 with working set
            l2_working_set_read_kernel<<<blocks, threads, 0, stream>>>(d_buf, n_vec, 4, d_sink);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            CHECK_CUDA(cudaEventRecord(ev_start, stream));
            l2_working_set_read_kernel<<<blocks, threads, 0, stream>>>(d_buf, n_vec, repeats, d_sink);
            CHECK_CUDA(cudaEventRecord(ev_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(ev_stop));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            double gbps = (static_cast<double>(bytes) * repeats) / (ms * 1e6);
            if (mib <= 24 && gbps > peak_l2_gbps) peak_l2_gbps = gbps;
            std::printf("  Working set %3zu MiB : %7.2f GB/s\n", mib, gbps);
        }
        std::printf("  Peak Sustained L2 Read BW   : %7.2f GB/s (reported L2 size: %.2f MiB)\n\n",
                    peak_l2_gbps, prop.l2CacheSize / (1024.0 * 1024.0));
        CHECK_CUDA(cudaFree(d_buf));
    }

    // -------------------------------------------------------------------------
    // (c) Blackwell sm_121a Tensor Core TFLOPS
    // -------------------------------------------------------------------------
    {
        std::printf("--- (c) Blackwell sm_121a Tensor Core Compute Roofline ---\n");
        const int blocks = prop.multiProcessorCount * 8; // 8 CTAs/SM * 8 warps/CTA -> saturates all warp schedulers
        const int threads = 256; // 8 warps per CTA
        const double total_warps = static_cast<double>(blocks) * (threads / 32);
        const int iters = 8192;

        auto bench_mma = [&](const char* label, auto launch_fn, int k, const char* units = "TFLOPS") {
            // All-ones inputs give exact integer dots. Check the first lane's
            // dot and sum across all independent accumulators outside timing.
            auto check_output = [&](int steps) {
                float h_out[2];
                CHECK_CUDA(cudaMemcpyAsync(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                const float dot = static_cast<float>(k * steps);
                const float sum = dot * 4 * kMmasPerWarpIteration;
                if (h_out[0] != dot || h_out[1] != sum) {
                    std::fprintf(stderr, "%s (%d steps) dot/sum %.1f/%.1f, expected %.1f/%.1f\n",
                                 label, steps, h_out[0], h_out[1], dot, sum);
                    std::exit(1);
                }
                return h_out[0];
            };
            launch_fn(1);
            const float dot = check_output(1);

            // Warmup
            for (int w = 0; w < 3; ++w) launch_fn(1024);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            CHECK_CUDA(cudaEventRecord(ev_start, stream));
            launch_fn(iters);
            CHECK_CUDA(cudaEventRecord(ev_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(ev_stop));

            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            check_output(iters);
            // Each m16n8k MMA performs 16*8*k multiply-adds per warp.
            const double ops = total_warps * iters * kMmasPerWarpIteration * (2 * 16 * 8 * k);
            std::printf("  %-34s : %7.2f %-6s  (%.2f ms, 1-step dot=%.1f [exp %d])\n",
                        label, ops / (ms * 1e9), units, ms, dot, k);
        };

        // NVFP4: e2m1=1.0 (0x2 -> 0x22222222), ue4m3=1.0 (0x38 -> 0x38383838), k=64 -> dot=64.0
        bench_mma("NVFP4 (e2m1 x e2m1, ue4m3 blk16)",
                  [&](int it) {
                      tensor_core_roofline_kernel<MmaMode::NVFP4_UE4M3><<<blocks, threads, 0, stream>>>(
                          0x22222222u, 0x22222222u, 0x38383838u, it, d_out);
                  },
                  64);

        // MXFP4: e2m1=1.0 (0x22222222), ue8m0=1.0 (0x7F -> 0x7F7F7F7F), k=64 -> dot=64.0
        bench_mma("MXFP4 (e2m1 x e2m1, ue8m0 blk32)",
                  [&](int it) {
                      tensor_core_roofline_kernel<MmaMode::MXFP4_UE8M0><<<blocks, threads, 0, stream>>>(
                          0x22222222u, 0x22222222u, 0x7F7F7F7Fu, it, d_out);
                  },
                  64);

        // MXFP8 x MXFP4: A=e4m3 1.0 (0x38383838), B_expanded for mxf8f6f4 e2m1=1.0 (0x02 << 2 = 0x08 -> 0x08080808), ue8m0=1.0 (0x7F7F7F7F), k=32 -> dot=32.0
        bench_mma("MXFP8xMXFP4 (e4m3 x e2m1, ue8m0)",
                  [&](int it) {
                      tensor_core_roofline_kernel<MmaMode::MXFP8X4_UE8M0><<<blocks, threads, 0, stream>>>(
                          0x38383838u, 0x08080808u, 0x7F7F7F7Fu, it, d_out);
                  },
                  32);

        // MXFP8: e4m3=1.0 (0x38383838), ue8m0=1.0 (0x7F7F7F7F), k=32 -> dot=32.0
        bench_mma("MXFP8 (e4m3 x e4m3, ue8m0 blk32)",
                  [&](int it) {
                      tensor_core_roofline_kernel<MmaMode::MXFP8_UE8M0><<<blocks, threads, 0, stream>>>(
                          0x38383838u, 0x38383838u, 0x7F7F7F7Fu, it, d_out);
                  },
                  32);

        // BF16: bf16=1.0 (0x3F803F80), k=16 -> dot=16.0
        bench_mma("BF16 (bf16 x bf16 -> f32)",
                  [&](int it) {
                      tensor_core_roofline_kernel<MmaMode::BF16_F32><<<blocks, threads, 0, stream>>>(
                          0x3F803F80u, 0x3F803F80u, 0u, it, d_out);
                  },
                  16);

        // INT8: s8=1 (0x01010101), k=32 -> dot=32.0
        bench_mma("INT8 (s8 x s8 -> s32)",
                  [&](int it) {
                      tensor_core_int8_roofline_kernel<<<blocks, threads, 0, stream>>>(
                          0x01010101u, 0x01010101u, it, d_out);
                  },
                  32, "TOPS");
        std::printf("\n");
    }

    // -------------------------------------------------------------------------
    // (d) Minimal CUDA Graph Launch Latency (us)
    // -------------------------------------------------------------------------
    {
        std::printf("--- (d) Kernel & CUDA Graph Launch Latency ---\n");
        constexpr int kLaunches = 10000;

        // 1. Raw kernel launch without CUDA Graph (pipelined)
        for (int w = 0; w < 500; ++w) graph_noop_kernel<<<1, 32, 0, stream>>>(d_sink);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kLaunches; ++i) {
            graph_noop_kernel<<<1, 32, 0, stream>>>(d_sink);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::steady_clock::now();
        double raw_pipelined_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / kLaunches;

        auto bench_graph_nodes = [&](int n_nodes, int launches) {
            cudaGraph_t graph;
            cudaGraphExec_t graph_exec;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int n = 0; n < n_nodes; ++n) {
                graph_noop_kernel<<<1, 32, 0, stream>>>(d_sink);
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

            for (int w = 0; w < 200; ++w) {
                CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // Pipelined graph launch + execution throughput
            auto gs0 = std::chrono::steady_clock::now();
            for (int i = 0; i < launches; ++i) {
                CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto gs1 = std::chrono::steady_clock::now();
            double pipelined_us =
                std::chrono::duration<double, std::micro>(gs1 - gs0).count() / launches;

            // Single-shot launch + sync round-trip latency
            int sync_iters = std::min(launches, 2000);
            auto ss0 = std::chrono::steady_clock::now();
            for (int i = 0; i < sync_iters; ++i) {
                CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
            }
            auto ss1 = std::chrono::steady_clock::now();
            double sync_us =
                std::chrono::duration<double, std::micro>(ss1 - ss0).count() / sync_iters;

            std::printf("  CUDA Graph (%3d-node)       : %6.2f us/launch pipelined (%.3f us/node), %6.2f us launch+sync\n",
                        n_nodes, pipelined_us, pipelined_us / n_nodes, sync_us);

            CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        };

        std::printf("  Raw Kernel Launch (no graph): %6.2f us/launch pipelined\n", raw_pipelined_us);
        bench_graph_nodes(1, 10000);
        bench_graph_nodes(64, 4000);
        bench_graph_nodes(320, 1000);
    }

    CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return 0;
}
