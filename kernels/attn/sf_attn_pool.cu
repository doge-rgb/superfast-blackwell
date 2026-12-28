// ============================================================================
// kernels/attn/sf_attn_pool.cu
// Multi-Slot Copy-On-Write (COW) Paged Quantized KV + GDN State Pool &
// O(1) Speculative Tree Rollback / Accepted-Path Commit Kernels (sm_121a)
// ============================================================================

#include "sf_pdl.cuh"
#include "sf_attn_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace sf::kernels {

namespace {

void* pool_alloc(AttnStatePool* pool, size_t bytes, std::string& err, const char* label) {
    const size_t aligned = std::max<size_t>((bytes + 255) & ~size_t(255), 256);
    void* ptr = nullptr;
    const cudaError_t rc = cudaMalloc(&ptr, aligned);
    if (rc != cudaSuccess || ptr == nullptr) {
        (void)cudaGetLastError();
        err = std::string("attn_pool_create: cudaMalloc failed for ") + label + " (" +
              std::to_string(aligned >> 20) + " MiB): " + cudaGetErrorString(rc);
        return nullptr;
    }
    cudaMemset(ptr, 0, aligned);
    pool->allocs.push_back(ptr);
    pool->allocated_bytes += aligned;
    return ptr;
}

// Device copy of one physical KV + Indexer page `src_phys` -> `dst_phys` across all 10 QSA layers
__global__ void copy_phys_page_kernel(AttnPoolDeviceView pv, int dst_phys, int src_phys) {
    const size_t total_idx_floats = static_cast<size_t>(kNumQsaLayers) * kQsaIdxBlocksPerPage * kQsaIdxKeyDim;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    // All per-page sizes are multiples of 16 bytes. Each vector belongs
    // to one lane, including the much smaller scale and indexer planes.
    auto copy_plane = [&](void* plane, size_t bytes) {
        const size_t n = bytes / sizeof(uint4);
        auto* dst = static_cast<uint4*>(plane) + static_cast<size_t>(dst_phys) * n;
        const auto* src = static_cast<const uint4*>(plane) + static_cast<size_t>(src_phys) * n;
        for (size_t i = tid; i < n; i += stride) dst[i] = src[i];
    };
    copy_plane(pv.d_page_idx_pooled, total_idx_floats * sizeof(float));
    constexpr size_t rows = kNumQsaLayers * kQsaKvHeads * kKvPageSize;
    constexpr size_t elements = rows * kQsaHeadDim;
    if (pv.kv_precision == KvPrecision::BF16) {
        copy_plane(pv.d_kv_k_bf16, elements * sizeof(uint16_t));
        copy_plane(pv.d_kv_v_bf16, elements * sizeof(uint16_t));
    } else {
        copy_plane(pv.d_kv_k_codes, rows * kv_codes(pv.kv_precision));
        copy_plane(pv.d_kv_v_codes, rows * kv_codes(pv.kv_precision));
        copy_plane(pv.d_kv_k_scales, rows * kv_scales(pv.kv_precision) * sizeof(uint16_t));
        copy_plane(pv.d_kv_v_scales, rows * kv_scales(pv.kv_precision) * sizeof(uint16_t));
    }
}

__global__ void set_slot_seq_len_kernel(int32_t* d_slot_seq_len, int slot, int val) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_slot_seq_len[slot] = val;
    }
}

// ============================================================================
// O(1) Speculative Tree Commit Kernels (GDN + QSA KV + QSA Block-4 Indexer)
// ============================================================================

__device__ __forceinline__ bool valid_commit_slice(const CommitSlice& s, int slots, int rows) {
    return s.n_rows > 0 && s.slot >= 0 && s.slot < slots &&
           s.row_off >= 0 && s.row_off <= rows - s.n_rows;
}

// 1. GDN Recurrent State Commit across all 30 layers x 32 value heads x 4 col-blocks (3,840 CTAs!)
//    Each CTA (128 threads = 4 row-groups x 32 cols) updates 32 columns of one (layer, v_head)
//    strictly along `d_accepted_indices[0 .. n_acc - 1]` in registers and writes `S` once!
__device__ __forceinline__ void commit_gdn_state_one(
    AttnPoolDeviceView pv,
    int slot,
    const int32_t* __restrict__ d_accepted_indices,
    const int32_t* __restrict__ d_n_accepted,
    int n_accepted_host,
    int start
) {
    const int n_acc = (n_accepted_host >= 0) ? n_accepted_host : (d_n_accepted ? *d_n_accepted : 0);
    const int clamp_n = min(n_acc, pv.max_tree_nodes);
    if (clamp_n <= start) return;

    // Grid.x = 30 * 32 * 4 = 3840
    const int item    = blockIdx.x;
    const int gdn_l   = item / (kGdnVHeads * 4);
    const int rem     = item % (kGdnVHeads * 4);
    const int vh      = rem >> 2;
    const int cblk    = rem & 3;
    const int qh      = vh % kGdnKHeads; // CRITICAL: modulo-16 head map!

    const int tid     = threadIdx.x;     // 0..127
    const int rg      = tid >> 5;        // 0..3 (row group of 32 rows)
    const int lane    = tid & 31;        // 0..31 (column within 32-col stripe)
    const int col     = cblk * 32 + lane;

    __shared__ float4 keys[4][8];
    __shared__ float4 values[8];
    __shared__ float red_kv[4][32];

    // A warp reads one contiguous 128-byte state row per instruction.
    // Each lane retains one column for the ordered 32-term dot product.
    float* state = pv.d_gdn_state + (((static_cast<size_t>(slot) * kNumGdnLayers + gdn_l)
        * kGdnVHeads + vh) * kGdnStateSize + rg * 32) * kGdnStateSize + col;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = state[r * kGdnStateSize];
    }

    for (int step = start; step < clamp_n; ++step) {
        const int node = d_accepted_indices ? d_accepted_indices[step] : step;
        if (node < 0 || node >= pv.max_tree_nodes) continue;

        const int row = gdn_l * pv.max_tree_nodes + node;
        const int gb_idx = row * kGdnVHeads + vh;
        const float* kn_ptr = pv.d_spec_gdn_kn + (row * kGdnKHeads + qh) * kGdnStateSize;
        const float* v_ptr = pv.d_spec_gdn_v + gb_idx * kGdnStateSize;

        // Each warp stages its own 32 keys. All four share one V stripe
        // after the CTA barrier that publishes the partial dot products.
        if (lane < 8) keys[rg][lane] = reinterpret_cast<const float4*>(kn_ptr)[rg * 8 + lane];
        if (tid < 8) values[tid] = reinterpret_cast<const float4*>(v_ptr)[cblk * 8 + tid];
        __syncwarp();

        const float g_val = expf(pv.d_spec_gdn_gate[gb_idx]);
        const float b_val = pv.d_spec_gdn_beta[gb_idx];
        const float* sk = reinterpret_cast<const float*>(keys[rg]);

        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            kv_part = fmaf(s_reg[r], sk[r], kv_part);
        }
        red_kv[rg][lane] = kv_part;
        __syncthreads();

        const float kv_col = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float delta  = (reinterpret_cast<const float*>(values)[lane] - g_val * kv_col) * b_val;

        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] = fmaf(g_val, s_reg[r], sk[r] * delta);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        state[r * kGdnStateSize] = s_reg[r];
    }
}

__global__ void __launch_bounds__(128, 8) commit_gdn_state_kernel(
    AttnPoolDeviceView pv,
    int slot,
    const int32_t* __restrict__ d_accepted_indices,
    const int32_t* __restrict__ d_n_accepted,
    int n_accepted_host,
    int start
) {
    pdl_wait();
    pdl_launch_dependents();
    commit_gdn_state_one(pv, slot, d_accepted_indices, d_n_accepted, n_accepted_host, start);
}

__global__ void __launch_bounds__(128, 8) commit_gdn_state_batch_kernel(
    AttnPoolDeviceView pv, const int32_t* __restrict__ d_accepted, const CommitSlice* __restrict__ d_slices,
    int start
) {
    pdl_wait();
    pdl_launch_dependents();
    const CommitSlice s = d_slices[blockIdx.y];
    if (!valid_commit_slice(s, pv.max_slots, pv.max_tree_nodes)) return;
    commit_gdn_state_one(pv, s.slot, d_accepted + s.row_off, nullptr, s.n_rows, start);
}

// 2. GDN Conv1D 3-Tap Ring Commit across all 30 layers x 8192 channels
__device__ __forceinline__ void commit_gdn_conv_one(
    AttnPoolDeviceView pv,
    int slot,
    const int32_t* __restrict__ d_accepted_indices,
    const int32_t* __restrict__ d_n_accepted,
    int n_accepted_host
) {
    const int n_acc = (n_accepted_host >= 0) ? n_accepted_host : (d_n_accepted ? *d_n_accepted : 0);
    if (n_acc <= 0) return;
    const int clamp_n = min(n_acc, pv.max_tree_nodes);

    const int gdn_l = blockIdx.y;
    const int ch    = blockIdx.x * blockDim.x + threadIdx.x;
    if (gdn_l >= kNumGdnLayers || ch >= kGdnConvChannels) return;

    float* hist = pv.d_gdn_conv +
        (static_cast<size_t>(slot) * kNumGdnLayers + gdn_l) * (3 * kGdnConvChannels);
    const float* spec_qkv_l = pv.d_spec_gdn_qkv +
        static_cast<size_t>(gdn_l) * pv.max_tree_nodes * kGdnConvChannels;

    // Last 3 values of [hist[0], hist[1], hist[2], qkv[idx[0]], ..., qkv[idx[clamp_n - 1]]]
    float next_h[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = clamp_n + j; // in [0 .. clamp_n + 2]
        if (src < 3) {
            next_h[j] = hist[src * kGdnConvChannels + ch];
        } else {
            const int step = src - 3;
            const int node = d_accepted_indices ? d_accepted_indices[step] : step;
            next_h[j] = (node >= 0 && node < pv.max_tree_nodes)
                            ? spec_qkv_l[static_cast<size_t>(node) * kGdnConvChannels + ch]
                            : 0.0f;
        }
    }
    hist[0 * kGdnConvChannels + ch] = next_h[0];
    hist[1 * kGdnConvChannels + ch] = next_h[1];
    hist[2 * kGdnConvChannels + ch] = next_h[2];
}

__global__ void __launch_bounds__(256) commit_gdn_conv_kernel(
    AttnPoolDeviceView pv,
    int slot,
    const int32_t* __restrict__ d_accepted_indices,
    const int32_t* __restrict__ d_n_accepted,
    int n_accepted_host
) {
    pdl_wait();
    pdl_launch_dependents();
    commit_gdn_conv_one(pv, slot, d_accepted_indices, d_n_accepted, n_accepted_host);
}

__global__ void __launch_bounds__(256) commit_gdn_conv_batch_kernel(
    AttnPoolDeviceView pv, const int32_t* __restrict__ d_accepted, const CommitSlice* __restrict__ d_slices
) {
    pdl_wait();
    pdl_launch_dependents();
    const CommitSlice s = d_slices[blockIdx.z];
    if (!valid_commit_slice(s, pv.max_slots, pv.max_tree_nodes)) return;
    commit_gdn_conv_one(pv, s.slot, d_accepted + s.row_off, nullptr, s.n_rows);
}

// 3. QSA Paged KV + Block-4 Indexer Commit + Sequence Length Update across all 10 QSA layers
//    Grid = (10 QSA layers), Block = 256 threads:
//      - Copies `n_acc` staged quantized KV rows `spec_k/v` -> `paged_kv[slot, past_len + step]`
//      - Advances `idx_tail`, `idx_dead`, and finalized `page_idx_pooled` along the accepted path!
//      - Layer 0 thread 0 updates `d_slot_seq_len[slot] = past_len + clamp_n`!
__device__ __forceinline__ void commit_qsa_kv_and_indexer_one(
    AttnPoolDeviceView pv,
    int slot,
    int past_len_arg,
    const int32_t* __restrict__ d_accepted_indices,
    const int32_t* __restrict__ d_n_accepted,
    int n_accepted_host
) {
    const int n_acc = (n_accepted_host >= 0) ? n_accepted_host : (d_n_accepted ? *d_n_accepted : 0);
    const int past_len = (past_len_arg >= 0) ? past_len_arg : pv.d_slot_seq_len[slot];
    if (n_acc <= 0) return;
    const int clamp_n = min(n_acc, pv.max_tree_nodes);

    const int qsa_l = blockIdx.x;
    const int tid   = threadIdx.x; // 0..255

    const int32_t* slot_pt = pv.d_page_table + static_cast<size_t>(slot) * pv.max_pages_per_slot;
    float* tail = pv.d_idx_tail +
        ((static_cast<size_t>(slot) * kNumQsaLayers + qsa_l) * 3) * kQsaIdxKeyDim;
    float* dead = pv.d_idx_dead +
        (static_cast<size_t>(slot) * kNumQsaLayers + qsa_l) * kQsaIdxKeyDim;
    const float* gamma = pv.d_qsa_idx_k_norm_ptrs ? pv.d_qsa_idx_k_norm_ptrs[qsa_l] : nullptr;

    __shared__ float sm_mean[kQsaIdxKeyDim];
    __shared__ float sm_part[8];

    for (int step = 0; step < clamp_n; ++step) {
        const int node = d_accepted_indices ? d_accepted_indices[step] : step;
        const int pos  = past_len + step;
        if (node < 0 || node >= pv.max_tree_nodes || pos < 0 || pos >= pv.max_context) continue;

        const int lpage = pos / kKvPageSize;
        const int cpage = pos % kKvPageSize;
        const int phys  = (lpage < pv.max_pages_per_slot) ? slot_pt[lpage] : -1;

        // (a) Copy already-quantized KV of both KV heads (0 and 1) into paged KV pool
        if (phys >= 0) {
            #pragma unroll
            for (int kvh = 0; kvh < kQsaKvHeads; ++kvh) {
                const size_t dst_row = paged_kv_row_idx(phys, qsa_l, kvh, cpage);
                const size_t src_row = spec_kv_row_idx(pv.max_tree_nodes, qsa_l, node, kvh);
                if (pv.kv_precision == KvPrecision::BF16) {
                    pv.d_kv_k_bf16[dst_row * kQsaHeadDim + tid] = pv.d_spec_qsa_k_bf16[src_row * kQsaHeadDim + tid];
                    pv.d_kv_v_bf16[dst_row * kQsaHeadDim + tid] = pv.d_spec_qsa_v_bf16[src_row * kQsaHeadDim + tid];
                } else {
                    const int bytes = kv_codes(pv.kv_precision);
                    const int words = kv_scales(pv.kv_precision);
                    if (tid < bytes) {
                        pv.d_kv_k_codes[dst_row * bytes + tid] = pv.d_spec_qsa_k_codes[src_row * bytes + tid];
                        pv.d_kv_v_codes[dst_row * bytes + tid] = pv.d_spec_qsa_v_codes[src_row * bytes + tid];
                    }
                    if (tid < words) {
                        pv.d_kv_k_scales[dst_row * words + tid] = pv.d_spec_qsa_k_scales[src_row * words + tid];
                        pv.d_kv_v_scales[dst_row * words + tid] = pv.d_spec_qsa_v_scales[src_row * words + tid];
                    }
                }
            }
        }

        // (b) Advance Block-4 Indexer (`d_spec_qsa_idx_raw` already FP16-rounded during verify!)
        const float incoming = (tid < kQsaIdxKeyDim)
            ? pv.d_spec_qsa_idx_raw[(static_cast<size_t>(qsa_l) * pv.max_tree_nodes + node) * kQsaIdxKeyDim + tid]
            : 0.0f;
        const int slot4 = pos % kQsaIdxBlock;
        if (tid < kQsaIdxKeyDim && slot4 < kQsaIdxBlock - 1) {
            tail[slot4 * kQsaIdxKeyDim + tid] = incoming;
        }

        if (pos == 0 || slot4 == kQsaIdxBlock - 1) {
            float mean = 0.0f;
            if (tid < kQsaIdxKeyDim) {
                float sum = (pos == 0) ? incoming : tail[0 * kQsaIdxKeyDim + tid];
                #pragma unroll
                for (int j = 1; j < kQsaIdxBlock; ++j) {
                    sum = __fadd_rn(sum, (pos == 0 || j == kQsaIdxBlock - 1) ? incoming : tail[j * kQsaIdxKeyDim + tid]);
                }
                mean = 0.25f * sum;
            }
            float sq = (tid < kQsaIdxKeyDim) ? (mean * mean) : 0.0f;
            sq = warp_sum_f32(sq);
            if ((tid & 31) == 0) sm_part[tid >> 5] = sq;
            __syncthreads();
            const float ss = sm_part[0] + sm_part[1] + sm_part[2] + sm_part[3];
            const float rscale = rsqrtf(ss / static_cast<float>(kQsaIdxKeyDim) + kRmsEps);
            if (tid < kQsaIdxKeyDim) {
                const float g = gamma ? gamma[tid] : 1.0f;
                sm_mean[tid] = mean * rscale * g;
            }
            __syncthreads();

            if (tid < kQsaIdxKeyDim) {
                const int b = pos / kQsaIdxBlock;
                const int rope_pos = (pos == 0) ? 0 : (b * kQsaIdxBlock);
                float y = sm_mean[tid];
                if (tid < kQsaRopeDim) {
                    const int half = kQsaRopeDim / 2; // 32
                    const int pair = (tid < half) ? tid : (tid - half);
                    float cs = 1.0f, sn = 0.0f;
                    if (rope_pos != 0) {
                        rope_sincos_exact(image_pos(pv,slot,rope_pos,pair), pv.d_inv_freq64[pair], cs, sn);
                    }
                    const float a = sm_mean[pair];
                    const float z = sm_mean[pair + half];
                    y = (tid < half) ? (a * cs - z * sn) : (a * sn + z * cs);
                }
                if (pos == 0) {
                    dead[tid] = y;
                }
                if (slot4 == kQsaIdxBlock - 1 && phys >= 0) {
                    const int sub_b = b % kQsaIdxBlocksPerPage;
                    pv.d_page_idx_pooled[paged_idx_pooled_offset(phys, qsa_l, sub_b) + tid] = y;
                }
            }
            __syncthreads();
        }
    }

    if (qsa_l == 0 && tid == 0) {
        pv.d_slot_seq_len[slot] = past_len + clamp_n;
    }
}

__global__ void __launch_bounds__(256) commit_qsa_kv_and_indexer_kernel(
    AttnPoolDeviceView pv,
    int slot,
    int past_len_arg,
    const int32_t* __restrict__ d_accepted_indices,
    const int32_t* __restrict__ d_n_accepted,
    int n_accepted_host
) {
    pdl_wait();
    pdl_launch_dependents();
    commit_qsa_kv_and_indexer_one(pv, slot, past_len_arg, d_accepted_indices, d_n_accepted, n_accepted_host);
}

__global__ void __launch_bounds__(256) commit_qsa_kv_and_indexer_batch_kernel(
    AttnPoolDeviceView pv, const int32_t* __restrict__ d_accepted, const CommitSlice* __restrict__ d_slices
) {
    pdl_wait();
    pdl_launch_dependents();
    const CommitSlice s = d_slices[blockIdx.y];
    if (!valid_commit_slice(s, pv.max_slots, pv.max_tree_nodes)) return;
    commit_qsa_kv_and_indexer_one(pv, s.slot, s.pos0, d_accepted + s.row_off, nullptr, s.n_rows);
}

// Preserve the channel-major [slot, 8192, 9] layout used by PLE. The block
// stages its contiguous range using 16-byte transactions. The odd row stride
// lets neighboring lanes update separate banks while rotating history.
__global__ void __launch_bounds__(256) commit_ple_batch_kernel(
    float* __restrict__ d_hist, const float* __restrict__ d_norm,
    const int32_t* __restrict__ d_accepted, const CommitSlice* __restrict__ d_slices,
    int slots, int rows
) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int channels = 256;
    constexpr int vectors = channels * kPleHistoryRows / 4;
    static_assert(kHcDim % channels == 0 && kPleHistoryRows == 9);
    const CommitSlice s = d_slices[blockIdx.y];
    if (!valid_commit_slice(s, slots, rows)) return;
    const int tid = threadIdx.x;
    const int c0 = blockIdx.x * channels;
    auto* global = reinterpret_cast<float4*>(
        d_hist + (static_cast<size_t>(s.slot) * kHcDim + c0) * kPleHistoryRows);
    __shared__ float4 history[vectors];
    if (s.n_rows < kPleHistoryRows) {
        #pragma unroll
        for (int i = tid; i < vectors; i += channels) history[i] = global[i];
        __syncthreads();
    }
    float* row = reinterpret_cast<float*>(history) + tid * kPleHistoryRows;
    #pragma unroll
    for (int i = 0; i < kPleHistoryRows; ++i) {
        const int src = i + s.n_rows;
        if (src < kPleHistoryRows) {
            row[i] = row[src];
        } else {
            const int node = d_accepted[s.row_off + src - kPleHistoryRows];
            row[i] = (node >= 0 && node < rows)
                ? d_norm[static_cast<size_t>(node) * kHcDim + c0 + tid] : 0.0f;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = tid; i < vectors; i += channels) global[i] = history[i];
}

} // namespace

// ============================================================================
// Host COW Page Allocator Implementation
// ============================================================================
size_t attn_pool_allocated_bytes(const AttnStatePool* pool) noexcept {
    return pool ? pool->allocated_bytes : 0;
}

int64_t attn_pool_capacity_tokens(const AttnStatePool* pool) noexcept {
    return pool ? static_cast<int64_t>(pool->view.num_phys_pages) * kKvPageSize : 0;
}

bool attn_ensure_writable_pages(AttnStatePool* pool, int slot, int tok_begin, int tok_end, cudaStream_t stream) {
    if (!pool || slot < 0 || slot >= pool->cfg.max_slots || tok_begin < 0 ||
        tok_begin > pool->cfg.max_context || tok_end < tok_begin) return false;
    // Callers may request speculative headroom beyond the logical context.
    tok_end = std::min(tok_end, pool->cfg.max_context);
    if (tok_end == tok_begin) return true;

    const int max_p = pool->view.max_pages_per_slot;
    const int p0 = tok_begin / kKvPageSize;
    const int p1 = (tok_end - 1) / kKvPageSize + 1;
    const size_t base = static_cast<size_t>(slot) * max_p;
    PageLockGuard lk(pool->page_mu);
    auto* table = pool->h_page_table.data() + base;

    // Reserve the entire range under one lock. A COW split consumes a page
    // just like a hole. Exhaustion must leave both page tables unchanged.
    int first = p1, last = p0;
    size_t needed = 0;
    for (int p = p0; p < p1; ++p) {
        const int phys = table[p];
        if (phys >= 0 && pool->h_page_refcount[phys] == 1) continue;
        if (++needed > pool->free_pages.size()) return false;
        first = std::min(first, p);
        last = p;
    }
    if (needed == 0) return true;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) return false;

    // Keep the free list and reference counts intact until the device table
    // upload is queued. The common already-mapped path needs no allocation.
    const std::vector<int32_t> before(table + first, table + last + 1);
    size_t remaining = pool->free_pages.size();
    for (int p = first; p <= last; ++p) {
        const int old = table[p];
        if (old >= 0 && pool->h_page_refcount[old] == 1) continue;
        const int fresh = pool->free_pages[--remaining];
        if (old >= 0) {
            copy_phys_page_kernel<<<64, 256, 0, stream>>>(pool->view, fresh, old);
            if (cudaPeekAtLastError() != cudaSuccess) {
                std::copy(before.begin(), before.end(), table + first);
                return false;
            }
        }
        table[p] = fresh;
    }
    if (cudaMemcpyAsync(pool->view.d_page_table + base + first, table + first,
                        before.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        std::copy(before.begin(), before.end(), table + first);
        return false;
    }
    for (int p = first; p <= last; ++p) {
        const int old = before[p - first];
        if (old == table[p]) continue;
        if (old >= 0) --pool->h_page_refcount[old];
        pool->h_page_refcount[table[p]] = 1;
    }
    pool->free_pages.resize(remaining);
    return true;
}

// ============================================================================
// Public Lifecycle & Prefix Cache Functions
// ============================================================================

bool attn_pool_create(const AttnPoolConfig& cfg, AttnStatePool** out_pool, std::string& err) {
    if (!out_pool) {
        err = "attn_pool_create: out_pool is null";
        return false;
    }
    *out_pool = nullptr;
    if (cfg.max_slots <= 0 || cfg.max_context <= 0 || cfg.max_tree_nodes <= 0 || cfg.max_tree_nodes > 64) {
        err = "attn_pool_create: invalid max_slots, max_context, or max_tree_nodes (must be 1..64)";
        return false;
    }

    auto* pool = new AttnStatePool();
    pool->cfg = cfg;
    AttnPoolDeviceView& pv = pool->view;
    pv.max_slots          = cfg.max_slots;
    pv.max_context        = cfg.max_context;
    pv.max_pages_per_slot = (cfg.max_context + kKvPageSize - 1) / kKvPageSize;
    pv.max_tree_nodes     = cfg.max_tree_nodes;
    pv.kv_precision       = cfg.kv_precision;
    pv.max_blocks_per_slot = (cfg.max_context + kQsaIdxBlock - 1) / kQsaIdxBlock + 2;

    // Share one token budget across active slots and prefix snapshots. Two
    // pages per idle slot and extra COW tails must not reduce that budget.
    const size_t page_rows = static_cast<size_t>(kNumQsaLayers) * kQsaKvHeads * kKvPageSize;
    const int64_t tokens = cfg.kv_pool_tokens > 0 ? cfg.kv_pool_tokens : std::min(cfg.max_context, 1048576);
    const int64_t target_pages = (std::max<int64_t>(tokens, 65536) + kKvPageSize - 1) /
                                 kKvPageSize + 2LL * cfg.max_slots + 256;
    const int64_t want_all_pages = static_cast<int64_t>(cfg.max_slots) * pv.max_pages_per_slot;
    // Allocation failure is a startup error. Never silently truncate the advertised pool.
    pv.num_phys_pages = static_cast<int>(std::min(want_all_pages, target_pages));

    // Allocate core per-slot & paged buffers
    if(cfg.vision) {
        const size_t n = size_t(cfg.max_slots)*kMaxImages*4*sizeof(int32_t);
        pv.image_grids = static_cast<int32_t*>(pool_alloc(pool,n,err,"image_grids"));
        if(pv.image_grids) cudaMemset(pv.image_grids,0,n);
    }
    pv.d_slot_seq_len = static_cast<int32_t*>(
        pool_alloc(pool, static_cast<size_t>(cfg.max_slots) * sizeof(int32_t), err, "d_slot_seq_len"));
    pv.d_page_table = static_cast<int32_t*>(
        pool_alloc(pool, static_cast<size_t>(cfg.max_slots) * pv.max_pages_per_slot * sizeof(int32_t), err, "d_page_table"));

    const bool packed4 = cfg.kv_precision == KvPrecision::NVFP4;
    const int code_bytes = packed4 ? kQsaHeadDim / 2 : kQsaHeadDim;
    const int scale_words = packed4 ? kQsaHeadDim / 32 : kKvScaleGroups;
    const size_t total_kv_elems = static_cast<size_t>(pv.num_phys_pages) * page_rows * code_bytes;
    const size_t total_sc_elems = static_cast<size_t>(pv.num_phys_pages) * page_rows * scale_words;
    if (cfg.kv_precision == KvPrecision::BF16) {
        pv.d_kv_k_bf16 = static_cast<uint16_t*>(
            pool_alloc(pool, total_kv_elems * sizeof(uint16_t), err, "d_kv_k_bf16"));
        pv.d_kv_v_bf16 = static_cast<uint16_t*>(
            pool_alloc(pool, total_kv_elems * sizeof(uint16_t), err, "d_kv_v_bf16"));
    } else {
        pv.d_kv_k_codes = static_cast<uint8_t*>(
            pool_alloc(pool, total_kv_elems * sizeof(uint8_t), err, "d_kv_k_codes"));
        pv.d_kv_v_codes = static_cast<uint8_t*>(
            pool_alloc(pool, total_kv_elems * sizeof(uint8_t), err, "d_kv_v_codes"));
        pv.d_kv_k_scales = static_cast<uint16_t*>(
            pool_alloc(pool, total_sc_elems * sizeof(uint16_t), err, "d_kv_k_scales"));
        pv.d_kv_v_scales = static_cast<uint16_t*>(
            pool_alloc(pool, total_sc_elems * sizeof(uint16_t), err, "d_kv_v_scales"));
    }

    pv.d_page_idx_pooled = static_cast<float*>(pool_alloc(
        pool,
        static_cast<size_t>(pv.num_phys_pages) * kNumQsaLayers * kQsaIdxBlocksPerPage * kQsaIdxKeyDim * sizeof(float),
        err,
        "d_page_idx_pooled"));
    pv.d_idx_tail = static_cast<float*>(pool_alloc(
        pool,
        static_cast<size_t>(cfg.max_slots) * kNumQsaLayers * 3 * kQsaIdxKeyDim * sizeof(float),
        err,
        "d_idx_tail"));
    pv.d_idx_dead = static_cast<float*>(pool_alloc(
        pool,
        static_cast<size_t>(cfg.max_slots) * kNumQsaLayers * kQsaIdxKeyDim * sizeof(float),
        err,
        "d_idx_dead"));
    pv.d_qsa_idx_k_norm_ptrs = static_cast<const float**>(
        pool_alloc(pool, kNumQsaLayers * sizeof(const float*), err, "d_qsa_idx_k_norm_ptrs"));

    // 30-Layer GDN states & conv rings
    pv.d_gdn_state = static_cast<float*>(pool_alloc(
        pool,
        static_cast<size_t>(cfg.max_slots) * kNumGdnLayers * kGdnVHeads * kGdnStateSize * kGdnStateSize * sizeof(float),
        err,
        "d_gdn_state"));
    pv.d_gdn_conv = static_cast<float*>(pool_alloc(
        pool,
        static_cast<size_t>(cfg.max_slots) * kNumGdnLayers * 3 * kGdnConvChannels * sizeof(float),
        err,
        "d_gdn_conv"));

    // 5-Layer DFlash2 2112-cell KV rings
    const size_t df_ring_elems =
        static_cast<size_t>(cfg.max_slots) * kDfLayers * kDfRingCap * kDfKvHeads * kDfHeadDim;
    pv.d_df_k_ring = static_cast<uint16_t*>(
        pool_alloc(pool, df_ring_elems * sizeof(uint16_t), err, "d_df_k_ring"));
    pv.d_df_v_ring = static_cast<uint16_t*>(
        pool_alloc(pool, df_ring_elems * sizeof(uint16_t), err, "d_df_v_ring"));

    // Precompute exact Cody-Waite (12+12+24 bit) RoPE turns-per-token (n_rot = 64 and n_rot = 128, zero GPU FP64!)
    auto make_cw_turns = [](double inv_freq) -> float4 {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        auto trunc12 = [](double v) -> float {
            float f = static_cast<float>(v);
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            u &= 0xfffff000u;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        const double turns = inv_freq / kTwoPi;
        const float hi  = trunc12(turns);
        const double r1 = turns - static_cast<double>(hi);
        const float mid = trunc12(r1);
        const float lo  = static_cast<float>(r1 - static_cast<double>(mid));
        return make_float4(hi, mid, lo, 0.0f);
    };
    float4 h_inv64[32], h_inv128[64];
    for (int i = 0; i < 32; ++i) {
        h_inv64[i] = make_cw_turns(std::pow(static_cast<double>(kRopeFreqBase), -2.0 * static_cast<double>(i) / 64.0));
    }
    for (int i = 0; i < 64; ++i) {
        h_inv128[i] = make_cw_turns(std::pow(static_cast<double>(kRopeFreqBase), -2.0 * static_cast<double>(i) / 128.0));
    }
    auto* d_inv64  = static_cast<float4*>(pool_alloc(pool, sizeof(h_inv64), err, "d_inv_freq64"));
    auto* d_inv128 = static_cast<float4*>(pool_alloc(pool, sizeof(h_inv128), err, "d_inv_freq128"));
    if (d_inv64)  cudaMemcpy(d_inv64,  h_inv64,  sizeof(h_inv64),  cudaMemcpyHostToDevice);
    if (d_inv128) cudaMemcpy(d_inv128, h_inv128, sizeof(h_inv128), cudaMemcpyHostToDevice);
    pv.d_inv_freq64  = d_inv64;
    pv.d_inv_freq128 = d_inv128;

    // Speculative staging buffers
    const size_t mt = static_cast<size_t>(cfg.max_tree_nodes);
    pv.d_spec_gdn_qkv  = static_cast<float*>(pool_alloc(pool, kNumGdnLayers * mt * kGdnConvChannels * sizeof(float), err, "d_spec_gdn_qkv"));
    pv.d_spec_gdn_kn   = static_cast<float*>(pool_alloc(pool, kNumGdnLayers * mt * kGdnKHeads * kGdnStateSize * sizeof(float), err, "d_spec_gdn_kn"));
    pv.d_spec_gdn_v    = static_cast<float*>(pool_alloc(pool, kNumGdnLayers * mt * kGdnVHeads * kGdnStateSize * sizeof(float), err, "d_spec_gdn_v"));
    pv.d_spec_gdn_gate = static_cast<float*>(pool_alloc(pool, kNumGdnLayers * mt * kGdnVHeads * sizeof(float), err, "d_spec_gdn_gate"));
    pv.d_spec_gdn_beta = static_cast<float*>(pool_alloc(pool, kNumGdnLayers * mt * kGdnVHeads * sizeof(float), err, "d_spec_gdn_beta"));

    if (cfg.kv_precision == KvPrecision::BF16) {
        pv.d_spec_qsa_k_bf16 = static_cast<uint16_t*>(pool_alloc(pool, kNumQsaLayers * mt * kQsaKvHeads * kQsaHeadDim * sizeof(uint16_t), err, "d_spec_qsa_k_bf16"));
        pv.d_spec_qsa_v_bf16 = static_cast<uint16_t*>(pool_alloc(pool, kNumQsaLayers * mt * kQsaKvHeads * kQsaHeadDim * sizeof(uint16_t), err, "d_spec_qsa_v_bf16"));
    } else {
        pv.d_spec_qsa_k_codes  = static_cast<uint8_t*>(pool_alloc(pool, kNumQsaLayers * mt * kQsaKvHeads * code_bytes * sizeof(uint8_t), err, "d_spec_qsa_k_codes"));
        pv.d_spec_qsa_v_codes  = static_cast<uint8_t*>(pool_alloc(pool, kNumQsaLayers * mt * kQsaKvHeads * code_bytes * sizeof(uint8_t), err, "d_spec_qsa_v_codes"));
        pv.d_spec_qsa_k_scales = static_cast<uint16_t*>(pool_alloc(pool, kNumQsaLayers * mt * kQsaKvHeads * scale_words * sizeof(uint16_t), err, "d_spec_qsa_k_scales"));
        pv.d_spec_qsa_v_scales = static_cast<uint16_t*>(pool_alloc(pool, kNumQsaLayers * mt * kQsaKvHeads * scale_words * sizeof(uint16_t), err, "d_spec_qsa_v_scales"));
    }
    pv.d_spec_qsa_idx_raw = static_cast<float*>(pool_alloc(pool, kNumQsaLayers * mt * kQsaIdxKeyDim * sizeof(float), err, "d_spec_qsa_idx_raw"));

    // Transient kernel workspaces (sized for up to kAttnMaxPrefillChunk tokens!)
    pv.max_work_rows    = std::max(kAttnMaxPrefillChunk, std::max(cfg.max_tree_nodes, cfg.max_slots * 2));
    pv.score_batch_rows = std::min(pv.max_work_rows, 256); // score 256 prefill queries per batch to keep scores in L2!
    const size_t wr     = static_cast<size_t>(pv.max_work_rows);

    pv.d_scratch_q        = static_cast<float*>(pool_alloc(pool, wr * kQsaHeads * kQsaHeadDim * sizeof(float), err, "d_scratch_q"));
    pv.d_scratch_q_idx    = static_cast<float*>(pool_alloc(pool, wr * kQsaIdxHeads * kQsaIdxKeyDim * sizeof(float), err, "d_scratch_q_idx"));
    pv.d_scratch_k_idx    = static_cast<float*>(pool_alloc(pool, wr * kQsaIdxKeyDim * sizeof(float), err, "d_scratch_k_idx"));
    pv.d_scratch_branch_p = static_cast<float*>(pool_alloc(pool, mt * kMaxSpecIdxBlocks * kQsaIdxKeyDim * sizeof(float), err, "d_scratch_branch_p"));
    pv.d_scratch_scores   = static_cast<float*>(pool_alloc(pool, static_cast<size_t>(pv.score_batch_rows) * pv.max_blocks_per_slot * sizeof(float), err, "d_scratch_scores"));
    pv.d_scratch_sel_ids  = static_cast<int32_t*>(pool_alloc(pool, wr * kQsaSelectionMaxCells * sizeof(int32_t), err, "d_scratch_sel_ids"));
    pv.d_scratch_sel_cnt  = static_cast<int32_t*>(pool_alloc(pool, wr * sizeof(int32_t), err, "d_scratch_sel_cnt"));

    const size_t split_rows = static_cast<size_t>( std::max(cfg.max_tree_nodes, kMaxBatchRunning) );
    pv.d_scratch_split_o  = static_cast<float*>(pool_alloc(pool, split_rows * kQsaDecodeSplits * kQsaHeads * kQsaHeadDim * sizeof(float), err, "d_scratch_split_o"));
    pv.d_scratch_split_m  = static_cast<float*>(pool_alloc(pool, split_rows * kQsaDecodeSplits * kQsaHeads * sizeof(float), err, "d_scratch_split_m"));
    pv.d_scratch_split_l  = static_cast<float*>(pool_alloc(pool, split_rows * kQsaDecodeSplits * kQsaHeads * sizeof(float), err, "d_scratch_split_l"));
    pv.d_scratch_gdn_ab   = static_cast<float*>(pool_alloc(pool, wr * 2 * kGdnVHeads * sizeof(float), err, "d_scratch_gdn_ab"));

    // Fixed ~50 MiB scratch budget. GDN groups slices using the actual packet sizes.
    const size_t max_gdn_chunks = (wr + 15) / 16 + 2;
    pv.gdn_chunk_bytes = max_gdn_chunks * (16ULL * 8192ULL + 32ULL * 2304ULL);
    pv.d_scratch_gdn_chunk = pool_alloc(pool, pv.gdn_chunk_bytes, err, "d_scratch_gdn_chunk");

    if (!err.empty()) {
        attn_pool_destroy(pool);
        return false;
    }

    // Initialize COW physical page freelist and pre-map an initial floor of pages for every slot
    pool->h_page_table.assign(static_cast<size_t>(cfg.max_slots) * pv.max_pages_per_slot, -1);
    pool->h_page_refcount.assign(static_cast<size_t>(pv.num_phys_pages), 0);
    pool->free_pages.reserve(static_cast<size_t>(pv.num_phys_pages));
    for (int p = pv.num_phys_pages - 1; p >= 0; --p) {
        pool->free_pages.push_back(p);
    }

    // If all slots' full logical ranges fit in physical pages, pre-map 100% of every slot right away!
    // Otherwise an idle slot holds just two pages, regardless of pool size.
    if (static_cast<int64_t>(cfg.max_slots) * pv.max_pages_per_slot <= pv.num_phys_pages) {
        pool->initial_floor_pages = pv.max_pages_per_slot;
    } else {
        pool->initial_floor_pages = std::min(pv.max_pages_per_slot, 2);
    }

    for (int s = 0; s < cfg.max_slots; ++s) {
        for (int p = 0; p < pool->initial_floor_pages; ++p) {
            const int phys = pool->free_pages.back();
            pool->free_pages.pop_back();
            pool->h_page_refcount[phys] = 1;
            pool->h_page_table[static_cast<size_t>(s) * pv.max_pages_per_slot + p] = phys;
        }
    }
    cudaMemcpy(pv.d_page_table,
               pool->h_page_table.data(),
               pool->h_page_table.size() * sizeof(int32_t),
               cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    *out_pool = pool;
    return true;
}

void attn_pool_destroy(AttnStatePool* pool) {
    if (!pool) return;
    for (void* ptr : pool->allocs) {
        if (ptr) cudaFree(ptr);
    }
    pool->allocs.clear();
    delete pool;
}

bool attn_image_grids(AttnStatePool* pool, int slot, const int32_t* grids, cudaStream_t stream) {
    if(!pool || !pool->view.image_grids || slot<0 || slot>=pool->cfg.max_slots) return false;
    return cudaMemcpyAsync(pool->view.image_grids + slot*kMaxImages*4, grids,
                           kMaxImages*4*sizeof(int32_t),cudaMemcpyHostToDevice,stream)==cudaSuccess;
}

void attn_slot_reset(AttnStatePool* pool, int slot, cudaStream_t stream) {
    if (!pool || slot < 0 || slot >= pool->cfg.max_slots) return;
    AttnPoolDeviceView& pv = pool->view;

    if(pv.image_grids) cudaMemsetAsync(pv.image_grids+slot*kMaxImages*4,0,kMaxImages*4*sizeof(int32_t),stream);
    // Zero slot's GDN recurrent state, GDN conv ring, QSA Indexer tail/dead, DFlash2 KV rings, and seq_len
    const size_t gdn_state_b = static_cast<size_t>(kNumGdnLayers) * kGdnVHeads * kGdnStateSize * kGdnStateSize * sizeof(float);
    const size_t gdn_conv_b  = static_cast<size_t>(kNumGdnLayers) * 3 * kGdnConvChannels * sizeof(float);
    const size_t idx_tail_b  = static_cast<size_t>(kNumQsaLayers) * 3 * kQsaIdxKeyDim * sizeof(float);
    const size_t idx_dead_b  = static_cast<size_t>(kNumQsaLayers) * kQsaIdxKeyDim * sizeof(float);
    const size_t df_ring_b   = static_cast<size_t>(kDfLayers) * kDfRingCap * kDfKvHeads * kDfHeadDim * sizeof(uint16_t);

    cudaMemsetAsync(reinterpret_cast<uint8_t*>(pv.d_gdn_state) + static_cast<size_t>(slot) * gdn_state_b, 0, gdn_state_b, stream);
    cudaMemsetAsync(reinterpret_cast<uint8_t*>(pv.d_gdn_conv)  + static_cast<size_t>(slot) * gdn_conv_b,  0, gdn_conv_b,  stream);
    cudaMemsetAsync(reinterpret_cast<uint8_t*>(pv.d_idx_tail)  + static_cast<size_t>(slot) * idx_tail_b,  0, idx_tail_b,  stream);
    cudaMemsetAsync(reinterpret_cast<uint8_t*>(pv.d_idx_dead)  + static_cast<size_t>(slot) * idx_dead_b,  0, idx_dead_b,  stream);
    cudaMemsetAsync(reinterpret_cast<uint8_t*>(pv.d_df_k_ring) + static_cast<size_t>(slot) * df_ring_b,   0, df_ring_b,   stream);
    cudaMemsetAsync(reinterpret_cast<uint8_t*>(pv.d_df_v_ring) + static_cast<size_t>(slot) * df_ring_b,   0, df_ring_b,   stream);
    set_slot_seq_len_kernel<<<1, 1, 0, stream>>>(pv.d_slot_seq_len, slot, 0);

    // Release any COW shared pages or pages beyond initial_floor_pages, and ensure [0 .. initial_floor_pages) are exclusive!
    {
        PageLockGuard lk(pool->page_mu);
        const int max_p = pv.max_pages_per_slot;
        bool changed = false;
        for (int p = 0; p < max_p; ++p) {
            const size_t idx = static_cast<size_t>(slot) * max_p + p;
            const int phys = pool->h_page_table[idx];
            if (p < pool->initial_floor_pages) {
                if (phys >= 0 && pool->h_page_refcount[phys] == 1) {
                    continue; // keep exclusive floor page
                }
                if (phys >= 0) {
                    if (--pool->h_page_refcount[phys] == 0) pool->free_pages.push_back(phys);
                }
                if (!pool->free_pages.empty()) {
                    const int fresh = pool->free_pages.back();
                    pool->free_pages.pop_back();
                    pool->h_page_refcount[fresh] = 1;
                    pool->h_page_table[idx] = fresh;
                } else {
                    pool->h_page_table[idx] = -1;
                }
                changed = true;
            } else if (phys >= 0) {
                if (--pool->h_page_refcount[phys] == 0) pool->free_pages.push_back(phys);
                pool->h_page_table[idx] = -1;
                changed = true;
            }
        }
        if (changed) {
            cudaMemcpyAsync(pv.d_page_table + static_cast<size_t>(slot) * max_p,
                            pool->h_page_table.data() + static_cast<size_t>(slot) * max_p,
                            static_cast<size_t>(max_p) * sizeof(int32_t),
                            cudaMemcpyHostToDevice,
                            stream);
        }
    }
}

bool attn_slot_copy_prefix(AttnStatePool* pool, int dst_slot, int src_slot, int prefix_len, cudaStream_t stream) {
    if (!pool || dst_slot < 0 || dst_slot >= pool->cfg.max_slots ||
        src_slot < 0 || src_slot >= pool->cfg.max_slots ||
        prefix_len < 0 || prefix_len > pool->cfg.max_context) {
        return false;
    }
    if (dst_slot == src_slot) {
        if (!attn_ensure_writable_pages(pool, dst_slot, prefix_len,
                                        prefix_len + pool->cfg.max_tree_nodes + kKvPageSize, stream)) return false;
        set_slot_seq_len_kernel<<<1, 1, 0, stream>>>(pool->view.d_slot_seq_len, dst_slot, prefix_len);
        return true;
    }
    if (prefix_len == 0) {
        attn_slot_reset(pool, dst_slot, stream);
        return true;
    }

    AttnPoolDeviceView& pv = pool->view;

    // Check source coverage and tail capacity before overwriting the old
    // destination state. Only exclusive destination pages can be recycled.
    PageLockGuard lk(pool->page_mu);
    const int max_p = pv.max_pages_per_slot;
    const int full_pages = prefix_len / kKvPageSize;
    const bool has_part = (prefix_len % kKvPageSize) != 0;
    const int headroom_end = (prefix_len + pool->cfg.max_tree_nodes + 2 * kKvPageSize) / kKvPageSize;
    const int alloc_until = std::min(max_p, std::max(headroom_end, full_pages + 2));
    const size_t src_base = static_cast<size_t>(src_slot) * max_p;
    const size_t dst_base = static_cast<size_t>(dst_slot) * max_p;
    for (int p = 0; p < full_pages + int(has_part); ++p) {
        if (pool->h_page_table[src_base + p] < 0) return false;
    }
    const size_t needed = static_cast<size_t>(alloc_until - full_pages);
    size_t available = pool->free_pages.size();
    for (int p = 0; available < needed && p < max_p; ++p) {
        const int old = pool->h_page_table[dst_base + p];
        if (old >= 0 && pool->h_page_refcount[old] == 1) ++available;
    }
    if (available < needed) return false;

    // 1. Copy GDN recurrent state (60 MiB), GDN conv ring (2.8 MiB), QSA Indexer tail & dead, and DFlash2 KV rings
    const size_t gdn_state_b = static_cast<size_t>(kNumGdnLayers) * kGdnVHeads * kGdnStateSize * kGdnStateSize * sizeof(float);
    const size_t gdn_conv_b  = static_cast<size_t>(kNumGdnLayers) * 3 * kGdnConvChannels * sizeof(float);
    const size_t idx_tail_b  = static_cast<size_t>(kNumQsaLayers) * 3 * kQsaIdxKeyDim * sizeof(float);
    const size_t idx_dead_b  = static_cast<size_t>(kNumQsaLayers) * kQsaIdxKeyDim * sizeof(float);
    const size_t df_ring_b   = static_cast<size_t>(kDfLayers) * kDfRingCap * kDfKvHeads * kDfHeadDim * sizeof(uint16_t);

    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(pv.d_gdn_state) + static_cast<size_t>(dst_slot) * gdn_state_b,
                    reinterpret_cast<const uint8_t*>(pv.d_gdn_state) + static_cast<size_t>(src_slot) * gdn_state_b,
                    gdn_state_b, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(pv.d_gdn_conv) + static_cast<size_t>(dst_slot) * gdn_conv_b,
                    reinterpret_cast<const uint8_t*>(pv.d_gdn_conv) + static_cast<size_t>(src_slot) * gdn_conv_b,
                    gdn_conv_b, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(pv.d_idx_tail) + static_cast<size_t>(dst_slot) * idx_tail_b,
                    reinterpret_cast<const uint8_t*>(pv.d_idx_tail) + static_cast<size_t>(src_slot) * idx_tail_b,
                    idx_tail_b, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(pv.d_idx_dead) + static_cast<size_t>(dst_slot) * idx_dead_b,
                    reinterpret_cast<const uint8_t*>(pv.d_idx_dead) + static_cast<size_t>(src_slot) * idx_dead_b,
                    idx_dead_b, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(pv.d_df_k_ring) + static_cast<size_t>(dst_slot) * df_ring_b,
                    reinterpret_cast<const uint8_t*>(pv.d_df_k_ring) + static_cast<size_t>(src_slot) * df_ring_b,
                    df_ring_b, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(pv.d_df_v_ring) + static_cast<size_t>(dst_slot) * df_ring_b,
                    reinterpret_cast<const uint8_t*>(pv.d_df_v_ring) + static_cast<size_t>(src_slot) * df_ring_b,
                    df_ring_b, cudaMemcpyDeviceToDevice, stream);

    // 2. O(1) Copy-On-Write share immutable full 64-token pages [0 .. full_pages - 1],
    //    deep-copy partial tail page `full_pages` (if prefix_len % 64 != 0),
    //    and pre-map exclusive headroom pages for future CUDA Graph decode steps!
    {
        // First release all existing pages of dst_slot
        for (int p = 0; p < max_p; ++p) {
            const size_t dst_idx = dst_base + p;
            const int old_phys = pool->h_page_table[dst_idx];
            if (old_phys >= 0) {
                if (--pool->h_page_refcount[old_phys] == 0) {
                    pool->free_pages.push_back(old_phys);
                }
                pool->h_page_table[dst_idx] = -1;
            }
        }

        // Share full pages [0 .. full_pages - 1] with zero KV copy!
        for (int p = 0; p < full_pages; ++p) {
            const int src_phys = pool->h_page_table[src_base + p];
            pool->h_page_refcount[src_phys] += 1;
            pool->h_page_table[dst_base + p] = src_phys;
        }

        // Allocate exclusive physical pages for the partial page and headroom.
        for (int p = full_pages; p < alloc_until; ++p) {
            const int fresh = pool->free_pages.back();
            pool->free_pages.pop_back();
            pool->h_page_refcount[fresh] = 1;
            pool->h_page_table[dst_base + p] = fresh;

            if (p == full_pages && has_part) {
                const int src_phys = pool->h_page_table[src_base + p];
                copy_phys_page_kernel<<<64, 256, 0, stream>>>(pv, fresh, src_phys);
            }
        }

        cudaMemcpyAsync(pv.d_page_table + dst_base,
                        pool->h_page_table.data() + dst_base,
                        static_cast<size_t>(max_p) * sizeof(int32_t),
                        cudaMemcpyHostToDevice,
                        stream);
    }

    set_slot_seq_len_kernel<<<1, 1, 0, stream>>>(pv.d_slot_seq_len, dst_slot, prefix_len);
    return true;
}

void launch_attn_commit_accepted(
    AttnStatePool* pool,
    int slot,
    int past_len_before_verify,
    const int32_t* d_accepted_indices,
    const int32_t* d_n_accepted,
    int n_accepted_host,
    cudaStream_t stream,
    bool gdn_root_committed,
    bool conv_committed
) {
    if (!pool || slot < 0 || slot >= pool->cfg.max_slots) return;
    if (n_accepted_host == 0) return;

    // Ensure writable physical pages exist for this commit AND the next speculative verify window!
    if (past_len_before_verify >= 0) {
        const int max_new = (n_accepted_host >= 0) ? n_accepted_host : pool->cfg.max_tree_nodes;
        (void)attn_ensure_writable_pages(
            pool,
            slot,
            past_len_before_verify,
            past_len_before_verify + max_new + pool->cfg.max_tree_nodes + kKvPageSize,
            stream);
    }

    AttnPoolDeviceView& pv = pool->view;

    // 1. Commit all 30 GDN recurrent states [30 * 32 * 4 = 3840 CTAs]
    const int start = gdn_root_committed ? 1 : 0;
    if (n_accepted_host < 0 || n_accepted_host > start) {
        launch_pdl(kNumGdnLayers * kGdnVHeads * 4, 128, stream, commit_gdn_state_kernel,
            pv, slot, d_accepted_indices, d_n_accepted, n_accepted_host, start);
    }

    // 2. Commit all 30 GDN 3-tap conv rings
    if (!conv_committed) {
        const dim3 conv_grid((kGdnConvChannels + 255) / 256, kNumGdnLayers);
        launch_pdl(conv_grid, 256, stream, commit_gdn_conv_kernel,
            pv, slot, d_accepted_indices, d_n_accepted, n_accepted_host);
    }

    // 3. Commit all 10 QSA paged KV cells + Block-4 Indexer + slot sequence length
    launch_pdl(kNumQsaLayers, 256, stream, commit_qsa_kv_and_indexer_kernel,
        pv, slot, past_len_before_verify, d_accepted_indices, d_n_accepted, n_accepted_host);
}

void launch_commit_batch(AttnStatePool* pool, float* d_ple_hist, const float* d_ple_norm_out,
                         const int32_t* d_accepted, const CommitSlice* d_slices, int count,
                         bool independent_roots, bool any_multirow, cudaStream_t stream, bool replay_root) {
    if (!pool || !d_ple_hist || !d_ple_norm_out || !d_accepted || !d_slices ||
        count <= 0 || count > kMaxBatchRunning) return;
    const auto& pv = pool->view;
    if (!independent_roots) {
        if (any_multirow || replay_root) {
            launch_pdl(dim3(kNumGdnLayers * kGdnVHeads * 4, count), 128, stream,
                       commit_gdn_state_batch_kernel, pv, d_accepted, d_slices, replay_root ? 0 : 1);
        }
        launch_pdl(dim3((kGdnConvChannels + 255) / 256, kNumGdnLayers, count), 256, stream,
                   commit_gdn_conv_batch_kernel, pv, d_accepted, d_slices);
    }
    launch_pdl(dim3(kNumQsaLayers, count), 256, stream, commit_qsa_kv_and_indexer_batch_kernel,
               pv, d_accepted, d_slices);
    launch_pdl(dim3(kHcDim / 256, count), 256, stream, commit_ple_batch_kernel,
               d_ple_hist, d_ple_norm_out, d_accepted, d_slices, pv.max_slots, pv.max_tree_nodes);
}

} // namespace sf::kernels
