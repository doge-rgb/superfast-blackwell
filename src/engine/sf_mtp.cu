// Single-layer Qwen MTP. All predictions are advisory. Only the target
// verifier picks tokens, and only target residuals are committed.
#include "sf_pdl.cuh"
#include "sf_mtp.cuh"
#include "../../kernels/gemm/sf_gemm_common.cuh"

#include <algorithm>
#include <cmath>

namespace sf {

struct alignas(16) MtpKvCell {
    int8_t k[2 * 256];
    int8_t v[2 * 256];
    uint16_t ks[2 * 256 / 32];
    uint16_t vs[2 * 256 / 32];
};
static_assert(sizeof(MtpKvCell) == 1088);

struct MtpRing {
    MtpKvCell* kv;
    int capacity;
    int first;
};

namespace {

constexpr int kRows = kMaxTreeNodes;
constexpr int kKvWidth = 2 * 256;
constexpr int kPromptRows = 1024;
constexpr int kCellBytes = sizeof(MtpKvCell);
constexpr int kTailBytes = kHcDim * sizeof(float);
constexpr int kSplits = 512;

constexpr int kExperts = 256;
constexpr int kChosen = 8;
constexpr int kFeed = 512;
constexpr int kHeads = 16;
constexpr int kDim = 256;
constexpr int kHidden = kHiddenSize;
static_assert(kHidden == 2048 && kHcDim == 8192 && kQsaRopeDim == 64);

constexpr int kPlaneBytes = kFeed * kHidden / 4;
constexpr int kScaleBytes = kFeed * kHidden / 64 * sizeof(uint16_t);
constexpr int kExpertBytes = 3 * (kPlaneBytes + kScaleBytes);
static_assert(kExpertBytes == 884736);

namespace gemm = kernels::gemm_internal;
using gemm::SfQ8_1;

// The target never uses PLE or routed expert storage during the MTP layer.
// Preserve r in PLE scratch across the standalone draft head, which borrows
// routed_down for logits. The temporary gather and attention parts are disjoint
// in time. This keeps a 1024-row prompt projection out of persistent storage.
static_assert(kPromptRows * kHcCount <= gemm::kWorkspaceChunkM);
static_assert(kSplits * kHeads * (kDim + 2) * sizeof(float) <= gemm::kRoutedDownBytes);

__global__ void mtp_quantize_bf16_to_hc8(const uint16_t* __restrict__ src,
                                         int8_t* __restrict__ codes,
                                         uint16_t* __restrict__ scales,
                                         int num_blks) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= num_blks) return;
    const float v = gemm::bf16_bits_to_f32(src[size_t(blk) * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const uint16_t sc_bits = __half_as_ushort(__float2half_rn(amax * (1.0f / 127.0f)));
    const float sc = gemm::fp16_bits_to_f32(sc_bits);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    codes[size_t(blk) * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))));
    if (!lane) scales[blk] = sc_bits;
}

__global__ void mtp_bind_slot(MtpRing* rings, int id, MtpKvCell* kv, int capacity) {
    rings[id] = {kv, capacity, 0};
}

__device__ __forceinline__ float4* mtp_tail(MtpRing ring) {
    return reinterpret_cast<float4*>(ring.kv + size_t(ring.capacity));
}

// Publish the cursor and materialize the target tail for the dense kernels.
// Only the address of the slot table is baked into a graph. A slot may be
// freed and rebound at a different capacity between replays.
__global__ void mtp_root_input(const MtpRing* rings, const int32_t* slot, const int32_t* past,
                               const int32_t* anchor, int pending_n,
                               MtpRing* cursor, float* prev, int32_t* tokens) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * 256 + threadIdx.x;
    const MtpRing ring = rings[*slot];
    reinterpret_cast<float4*>(prev + size_t(pending_n) * kHcDim)[i] = mtp_tail(ring)[i];
    if (!i) {
        cursor[pending_n] = {ring.kv, ring.capacity, *past - 1};
        if (tokens && anchor) tokens[pending_n] = *anchor;
    }
}

__global__ void mtp_commit_input(const MtpRing* rings, const kernels::CommitSlice* slice,
                                 const float* residuals, const int32_t* accepted,
                                 const int32_t* token_ids, bool root_appended,
                                 MtpRing* cursor, float* prev, int32_t* tokens) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * 256 + threadIdx.x;
    // Every accepted row has exactly one owner. A multi-slot draft has
    // no appended root, so its entire sequence of pairs is dense.
    const int global = blockIdx.y;
    while (slice->row_off + slice->n_rows <= global) ++slice;
    const int j = global - slice->row_off;
    const MtpRing ring = rings[slice->slot];
    const int32_t* rows = accepted + slice->row_off;
    const auto* src = reinterpret_cast<const float4*>(residuals);
    auto* dst = reinterpret_cast<float4*>(prev);
    if (!j) {
        // Same thread reads and replaces each tail vector, including the
        // skipped-draft case where the root still needs to be projected.
        float4* tail = mtp_tail(ring);
        if (!root_appended) dst[global * (kHcDim / 4) + i] = tail[i];
        tail[i] = src[rows[slice->n_rows - 1] * (kHcDim / 4) + i];
    } else {
        dst[(global - root_appended) * (kHcDim / 4) + i] = src[rows[j - 1] * (kHcDim / 4) + i];
    }
    if (!i && global >= root_appended) {
        tokens[global - root_appended] = token_ids[rows[j]];
        cursor[global - root_appended] = {ring.kv, ring.capacity, slice->pos0 + j - 1};
    }
}

__global__ void mtp_add_embedding(const float* embedding, float* hidden) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int idx = blockIdx.x * 256 + threadIdx.x;
    hidden[idx] += embedding[idx / kHcDim * kHidden + (idx % kHidden)];
}

__device__ __forceinline__ float mtp_warp_sum(float x) {
    for (int offset = 16; offset; offset /= 2)
        x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}

// A Q head has a gate after its query. K and V use two compact heads.
__global__ void mtp_norm_rope(const float* src, const float* gamma, const float* value,
                              float* query, MtpRing ring, const MtpRing* cursor) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = threadIdx.x;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int base = query ? h * (2 * kDim) : row * kKvWidth + h * kDim;
    const float x = src[base + i];
    if (cursor) ring = cursor[row];
    const int pos = ring.first + (cursor ? 0 : row);
    __shared__ float buf[8];
    __shared__ float pair[kQsaRopeDim];
    const float w = mtp_warp_sum(x * x);
    if (!(i & 31)) buf[i >> 5] = w;
    __syncthreads();
    const float sum = mtp_warp_sum((i & 31) < 8 ? buf[i & 31] : 0.0f);
    float q = x * rsqrtf(sum / kDim + kRmsEps) * gamma[i];
    if (i < kQsaRopeDim) pair[i] = q;
    __syncthreads();
    if (i < kQsaRopeDim) {
        float sn, cs;
        const float freq = __expf(-0.5036904890924475f * (i & 31)); // -log(1e7)/32
        __sincosf(float(pos) * freq, &sn, &cs);
        q = q * cs + (i < 32 ? -sn : sn) * pair[i ^ 32];
    }
    if (query) {
        query[h * kDim + i] = q;
    } else {
        MtpKvCell& cell = ring.kv[pos % ring.capacity];
        const int kb = h * 8 + (i >> 5);
        const int lane = i & 31;
        float kmx = fabsf(q);
        #pragma unroll
        for (int off = 16; off; off >>= 1) kmx = fmaxf(kmx, __shfl_xor_sync(0xffffffffu, kmx, off));
        const uint16_t ksc_bits = __half_as_ushort(__float2half_rn(kmx * (1.0f / 127.0f)));
        const float ksc = gemm::fp16_bits_to_f32(ksc_bits);
        const float kinv = ksc > 0.0f ? (1.0f / ksc) : 0.0f;
        cell.k[h * kDim + i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(q * kinv))));
        if (!lane) cell.ks[kb] = ksc_bits;

        const float vv = value[base + i];
        float vmx = fabsf(vv);
        #pragma unroll
        for (int off = 16; off; off >>= 1) vmx = fmaxf(vmx, __shfl_xor_sync(0xffffffffu, vmx, off));
        const uint16_t vsc_bits = __half_as_ushort(__float2half_rn(vmx * (1.0f / 127.0f)));
        const float vsc = gemm::fp16_bits_to_f32(vsc_bits);
        const float vinv = vsc > 0.0f ? (1.0f / vsc) : 0.0f;
        cell.v[h * kDim + i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv * vinv))));
        if (!lane) cell.vs[kb] = vsc_bits;
    }
}

// One warp streams a stripe of INT8 KV cells with its query and eight partial
// output elements per lane in registers. Neighboring CTAs share the KV head.
// Each stripe wraps by subtraction after one initial ring index calculation.
__global__ void mtp_attention_parts(MtpRing ring, const MtpRing* cursor, const float* q,
                                    int window, float* partial) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    if (cursor) ring = *cursor;
    const int h = blockIdx.x, split = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int length = min(window, ring.first + 1);
    if (split * 8 >= length) return;
    const int stride = gridDim.y * 8;
    const int token = split * 8 + warp;
    int index = (ring.first + 1 - length + token) % ring.capacity;
    const int kh = h / 8;
    const int elem_off = kh * kDim + lane * 8;
    const int sc_idx = kh * 8 + (lane >> 2);
    float query[8], acc[8] = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j) query[j] = q[h * kDim + lane * 8 + j];
    float peak = -INFINITY, denom = 0.0f;
    for (int p = token; p < length; p += stride) {
        const MtpKvCell& cell = ring.kv[index];
        const uint2 k8 = *reinterpret_cast<const uint2*>(cell.k + elem_off);
        const float ksc = gemm::fp16_bits_to_f32(cell.ks[sc_idx]);
        const uint2 v8 = *reinterpret_cast<const uint2*>(cell.v + elem_off);
        const float vsc = gemm::fp16_bits_to_f32(cell.vs[sc_idx]);
        float dot = float(int8_t(k8.x))        * query[0]
                  + float(int8_t(k8.x >> 8))   * query[1]
                  + float(int8_t(k8.x >> 16))  * query[2]
                  + float(int8_t(k8.x >> 24))  * query[3]
                  + float(int8_t(k8.y))        * query[4]
                  + float(int8_t(k8.y >> 8))   * query[5]
                  + float(int8_t(k8.y >> 16))  * query[6]
                  + float(int8_t(k8.y >> 24))  * query[7];
        const float score = mtp_warp_sum(dot * ksc) * 0.0625f;
        const float next = fmaxf(peak, score);
        const float old = __expf(peak - next), weight = __expf(score - next);
        const float wv = weight * vsc;
        acc[0] = old * acc[0] + wv * float(int8_t(v8.x));
        acc[1] = old * acc[1] + wv * float(int8_t(v8.x >> 8));
        acc[2] = old * acc[2] + wv * float(int8_t(v8.x >> 16));
        acc[3] = old * acc[3] + wv * float(int8_t(v8.x >> 24));
        acc[4] = old * acc[4] + wv * float(int8_t(v8.y));
        acc[5] = old * acc[5] + wv * float(int8_t(v8.y >> 8));
        acc[6] = old * acc[6] + wv * float(int8_t(v8.y >> 16));
        acc[7] = old * acc[7] + wv * float(int8_t(v8.y >> 24));
        denom = old * denom + weight;
        peak = next;
        index += stride;
        if (index >= ring.capacity) index -= ring.capacity;
    }
    __shared__ float values[8][8][32], maxima[8], sums[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) values[warp][j][lane] = acc[j];
    if (!lane) { maxima[warp] = peak; sums[warp] = denom; }
    __syncthreads();
    float* dst = partial + (h * gridDim.y + split) * (kDim + 2);
    if (!warp) {
        const float high = lane < 8 ? maxima[lane] : -INFINITY;
        const float top = gemm::warp_reduce_max(high);
        const float scale = __expf(high - top);
        const float mass = mtp_warp_sum(lane < 8 ? scale * sums[lane] : 0.0f);
        if (lane < 8) maxima[lane] = scale;
        if (!lane) { dst[kDim] = top; dst[kDim + 1] = mass; }
    }
    __syncthreads();
    float result = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) result += maxima[j] * values[j][warp][lane];
    dst[t] = result;
}

__global__ void mtp_attention_merge(const float* partial, const float* q_full, int splits,
                                    const MtpRing* cursor, float* out) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int h = blockIdx.x, t = threadIdx.x;
    const float* src = partial + h * splits * (kDim + 2);
    const int n = cursor ? min(splits, (cursor->first + 8) / 8) : splits;
    __shared__ float weights[kSplits];
    __shared__ float inv;
    if (t < 32) {
        float peak = -INFINITY;
        for (int p = t; p < n; p += 32)
            peak = fmaxf(peak, src[p * (kDim + 2) + kDim]);
        peak = gemm::warp_reduce_max(peak);
        float mass = 0.0f;
        for (int p = t; p < n; p += 32) {
            const float w = __expf(src[p * (kDim + 2) + kDim] - peak);
            weights[p] = w;
            mass += w * src[p * (kDim + 2) + kDim + 1];
        }
        mass = mtp_warp_sum(mass);
        if (!t) inv = 1.0f / mass;
    }
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 4
    for (int p = 0; p < n; ++p) acc += src[p * (kDim + 2) + t] * weights[p];
    const int d = (t & 31) * 8 + (t >> 5);
    const float gate = q_full[(2 * h + 1) * kDim + d];
    out[h * kDim + d] = acc * inv / (1.0f + __expf(-gate));
}

// Q2_0 stores four adjacent codes in one byte, LSB first. Transpose
// each 4x4 activation tile once, so a 32-bit weight word supplies four
// DP4A operands with shifts and a byte mask. Keep the Q8_1 scales and
// half-block sums in their usual positions for the zero point correction.
__device__ __forceinline__ void mtp_pack_q2(float x, int i, SfQ8_1* dst) {
    const int lane = i & 31;
    const float mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(x))));
    const int q = mx > 0.0f ? max(-127, min(127, __float2int_rn(x * (127.0f / mx)))) : 0;
    SfQ8_1& b = dst[i >> 5];
    const int pos = (lane & 16) + (lane & 3) * 4 + ((lane >> 2) & 3);
    reinterpret_cast<int8_t*>(b.qs)[pos] = int8_t(q);
    const int lo = __reduce_add_sync(0xffffffffu, lane < 16 ? q : 0);
    const int hi = __reduce_add_sync(0xffffffffu, lane < 16 ? 0 : q);
    if (!lane) {
        b.d = mx * (1.0f / 127.0f);
        b.sum_lo16 = lo;
        b.sum_hi16 = hi;
        b.sum_all = mx * (1.0f / 127.0f) * float(lo + hi);
    }
}

// One warp keeps the 256 routing candidates in registers. An extra CTA
// computes the scalar shared gate while the other CTAs pack the inputs.
__global__ void mtp_route(const float* logits, int32_t* ids, float* weights,
                          const uint16_t* shared_gate, const float* x, float* sg, SfQ8_1* packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int t = threadIdx.x;
    if (blockIdx.x < kHidden / 256) {
        const int i = blockIdx.x * 256 + t;
        mtp_pack_q2(x[i], i, packed);
        return;
    }
    if (blockIdx.x == kHidden / 256) {
        __shared__ float tmp[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = t; i < kHidden; i += 256)
            sum += x[i] * gemm::bf16_bits_to_f32(shared_gate[i]);
        sum = mtp_warp_sum(sum);
        if (!(t & 31)) tmp[t >> 5] = sum;
        __syncthreads();
        if (t < 32) {
            sum = mtp_warp_sum(t < 8 ? tmp[t] : 0.0f);
            if (!t) *sg = 1.0f / (1.0f + __expf(-sum));
        }
        return;
    }
    if (t >= 32) return;
    unsigned rank[kExperts / 32];
    #pragma unroll
    for (int j = 0; j < kExperts / 32; ++j) {
        const unsigned u = __float_as_uint(logits[j * 32 + t]);
        rank[j] = u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
    }
    float peak = 0.0f, prob = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < kChosen; ++k) {
        unsigned high = 0;
        int index = 0;
        #pragma unroll
        for (int j = 0; j < kExperts / 32; ++j) {
            if (rank[j] > high) { index = j * 32 + t; high = rank[j]; }
        }
        const unsigned best = __reduce_max_sync(0xffffffffu, high);
        const int winner = __reduce_min_sync(0xffffffffu, high == best ? index : kExperts);
        #pragma unroll
        for (int j = 0; j < kExperts / 32; ++j)
            if (j * 32 + t == winner) rank[j] = 0;
        const float value = __uint_as_float(best ^ ((best >> 31) ? 0x80000000u : 0xffffffffu));
        if (!k) peak = value;
        if (t == k) { ids[k] = winner; prob = __expf(value - peak); }
    }
    const float denom = mtp_warp_sum(prob);
    if (t < kChosen) weights[t] = prob / denom;
}

__device__ __forceinline__ int mtp_dot16(unsigned w, int4 x, int correction) {
    int sum = __dp4a(int(w & 0x03030303u), x.x, -correction);
    sum = __dp4a(int((w >> 2) & 0x03030303u), x.y, sum);
    sum = __dp4a(int((w >> 4) & 0x03030303u), x.z, sum);
    return __dp4a(int((w >> 6) & 0x03030303u), x.w, sum);
}

__global__ void mtp_expert_gate(const uint8_t* base, const int32_t* ids, const SfQ8_1* mixed,
                                float* activations) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int hit = blockIdx.y, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const uint8_t* blob = base + size_t(ids[hit]) * kExpertBytes;
    const auto* codes = reinterpret_cast<const uint32_t*>(blob) + r * (kHidden / 8);
    const auto* scales = reinterpret_cast<const uint16_t*>(blob + 3 * kPlaneBytes) + r * (kHidden / 32);
    float g = 0.0f, u = 0.0f;
    #pragma unroll
    for (int c = lane; c < kHidden / 16; c += 32) {
        const SfQ8_1& b = mixed[c / 2];
        const int4 x = reinterpret_cast<const int4*>(b.qs)[c & 1];
        const int corr = c & 1 ? b.sum_hi16 : b.sum_lo16;
        const int gate = mtp_dot16(codes[c], x, corr);
        const int up = mtp_dot16(codes[c + kHidden / 16], x, corr);
        g += (b.d * gemm::fp16_bits_to_f32(scales[c / 4])) * float(gate);
        u += (b.d * gemm::fp16_bits_to_f32(scales[c / 4 + kHidden / 64])) * float(up);
    }
    g = mtp_warp_sum(g);
    u = mtp_warp_sum(u);
    if (!lane) activations[hit * kFeed + r] = g * u / (1.0f + __expf(-g));
}

__global__ void mtp_pack_down(const float* activations, SfQ8_1* packed) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * 128 + threadIdx.x;
    mtp_pack_q2(activations[i], i, packed);
}

// One warp per output channel. Reduce over the chosen experts in registers,
// then across lanes and add the shared expert without a parts buffer.
__global__ void mtp_expert_down(const uint8_t* base, const int32_t* ids, const SfQ8_1* activations,
                                const float* weights, const float* sg, const float* shared, float* output) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    static_assert(kFeed == 16 * 32);
    float sum = 0.0f;
    #pragma unroll 4
    for (int hit = 0; hit < kChosen; ++hit) {
        const uint8_t* blob = base + size_t(ids[hit]) * kExpertBytes;
        const auto* codes = reinterpret_cast<const uint32_t*>(blob + 2 * kPlaneBytes);
        const auto* scales = reinterpret_cast<const uint16_t*>(blob + 3 * kPlaneBytes + 2 * kScaleBytes);
        const SfQ8_1& b = activations[hit * (kFeed / 32) + lane / 2];
        const int4 x = reinterpret_cast<const int4*>(b.qs)[lane & 1];
        const int dot = mtp_dot16(codes[r * 32 + lane], x, lane & 1 ? b.sum_hi16 : b.sum_lo16);
        const float d = gemm::fp16_bits_to_f32(scales[r * (kFeed / 64) + lane / 4]);
        sum += weights[hit] * (b.d * d * float(dot));
    }
    sum = mtp_warp_sum(sum);
    if (!lane) output[r] = sum + *sg * shared[r];
}

} // namespace

struct NativeMtp::Scratch {
    MtpRing rings[kMaxBatchRunning], cursor[kRows + 4], pending_cursor[kRows + 4];
    int32_t tokens[kPromptRows], pending_tokens[kRows + 4], ids[kChosen], context[kDraftContextRows];
    int32_t proposals[kMaxDepth * kDfTopK];
    float log_probs[kMaxDepth * kDfTopK];
    alignas(32) float inj[(kRows + 4) * kHcCount], inj2[kHcCount];
    alignas(32) float q_full[2 * kHeads * kDim], query[kHeads * kDim], attn[kHeads * kDim];
    alignas(32) float block[kHidden], logits[kExperts], weights[kChosen], acts[kChosen * kFeed];
    alignas(32) SfQ8_1 packed[kChosen * kFeed / 32];
    alignas(32) float sg[4], gate[kFeed], up[kFeed], active[kFeed], shared_out[kHidden];
    alignas(32) float pending_prev[(kRows + 4) * kHcDim];
};

bool NativeMtp::init(const BasaltPack& pack, ModelWeights& model, int window,
                     cudaStream_t stream, std::string& err) {
    if (window <= 0) { err = "MTP context must be positive"; return false; }
    window_ = window;
    model_ = &model;
    stream_ = stream;
    err.clear();
    const auto* experts = pack.find_section("mtp/experts");
    if (!experts || !experts->dev_ptr || (reinterpret_cast<uintptr_t>(experts->dev_ptr) & 3) ||
        experts->bytes != size_t(kExperts) * kExpertBytes) {
        err = "MTP requires 256 native Q2_0 expert blobs";
        return false;
    }
    experts_ = experts->dev_ptr;
    const auto matrix = [&](const std::string& name, int rows, int cols, TensorDType type) {
        LinearWeight w{};
        const auto* tensor = pack.find_mtp_tensor(name + ".weight");
        const size_t elements = size_t(rows) * cols;
        const size_t bytes = type == TensorDType::Q8_0 ? elements / 32 * 34 :
                             type == TensorDType::BF16 ? elements * 2 : elements * 4;
        if (!tensor || tensor->dtype != type || !tensor->dev_ptr || tensor->shape[0] != rows ||
            tensor->shape[1] != cols || tensor->bytes != bytes ||
            (reinterpret_cast<uintptr_t>(tensor->dev_ptr) & 15)) {
            if (err.empty()) err = "Incompatible MTP tensor " + name;
            return w;
        }
        w.data = tensor->dev_ptr;
        w.rows = rows;
        w.cols = cols;
        w.dtype = type;
        return w;
    };
    const auto norm = [&](const std::string& name, int width) {
        return static_cast<const float*>(matrix(name, 1, width, TensorDType::F32).data);
    };
    const auto hc = [&](const std::string& name, bool inject) {
        HcWeights w{};
        w.norm_f32 = norm(name + ".hc_norm", kHcDim);
        w.down_bf16 = matrix(name + ".input_mix_weight_down", kHcLowRank, kHcDim, TensorDType::BF16);
        w.up_bf16 = matrix(name + ".input_mix_weight_up", kHcDim, kHcLowRank, TensorDType::BF16);
        if (inject)
            w.inj_bf16 = matrix(name + ".block_inject_weight", kHcCount, kHcDim, TensorDType::BF16);
        w.has_inject = inject;
        return w;
    };
    norm_e_ = norm("pre_fc_norm_embedding", kHidden);
    norm_h_ = norm("pre_fc_norm_hidden", kHcDim);
    norm_q_ = norm("self_attn.q_norm", kDim);
    norm_k_ = norm("self_attn.k_norm", kDim);
    fc_e_ = matrix("fc_embedding", kHidden, kHidden, TensorDType::Q8_0);
    fc_h_ = matrix("fc_hidden", kHidden, kHidden, TensorDType::Q8_0);
    attn_ = hc("attn_hyper_connection", true);
    mlp_ = hc("mlp_hyper_connection", true);
    output_ = hc("hyper_connection_mixer", false);
    q_ = matrix("self_attn.q_proj", 2 * kHeads * kDim, kHidden, TensorDType::Q8_0);
    k_ = matrix("self_attn.k_proj", kKvWidth, kHidden, TensorDType::Q8_0);
    v_ = matrix("self_attn.v_proj", kKvWidth, kHidden, TensorDType::Q8_0);
    o_ = matrix("self_attn.o_proj", kHidden, kHeads * kDim, TensorDType::Q8_0);
    router_ = matrix("mlp.gate", kExperts, kHidden, TensorDType::BF16);
    shared_gate_ = matrix("mlp.shared_expert_gate", 1, kHidden, TensorDType::BF16);
    gate_ = matrix("mlp.shared_expert.gate_proj", kFeed, kHidden, TensorDType::Q8_0);
    up_ = matrix("mlp.shared_expert.up_proj", kFeed, kHidden, TensorDType::Q8_0);
    down_ = matrix("mlp.shared_expert.down_proj", kHidden, kFeed, TensorDType::Q8_0);
    if (!err.empty()) return false;
    model.mtp_q8 = {fc_e_, fc_h_, q_, k_, v_, o_, gate_, up_, down_};
    if (cudaMalloc(&scratch_, sizeof(Scratch)) != cudaSuccess) {
        err = "Cannot allocate MTP scratch";
        return false;
    }
    const char* en_hc8 = std::getenv("SF_ENABLE_MTP_HC8");
    if (en_hc8 && *en_hc8 == '1') {
        constexpr size_t kMatCodes = size_t(kHcLowRank) * kHcDim;          // 2 MiB
        constexpr size_t kMatScales = (kMatCodes / 32) * sizeof(uint16_t); // 128 KiB
        constexpr size_t kMatStride = kMatCodes + kMatScales;
        if (cudaMalloc(&hc8_buf_, 6 * kMatStride) == cudaSuccess) {
            uint8_t* ptr = static_cast<uint8_t*>(hc8_buf_);
            auto quantize_mat = [&](const LinearWeight& src, LinearWeight& dst) {
                int8_t* codes = reinterpret_cast<int8_t*>(ptr);
                uint16_t* scales = reinterpret_cast<uint16_t*>(ptr + kMatCodes);
                ptr += kMatStride;
                const int num_blks = int(size_t(src.rows) * src.cols / 32);
                mtp_quantize_bf16_to_hc8<<<(num_blks + 7) / 8, 256, 0, stream_>>>(
                    static_cast<const uint16_t*>(src.data), codes, scales, num_blks);
                dst = LinearWeight{};
                dst.data = codes;
                dst.hc8_scale = scales;
                dst.dtype = TensorDType::HC8;
                dst.rows = src.rows;
                dst.cols = src.cols;
                dst.srow = src.cols / 32;
            };
            quantize_mat(attn_.down_bf16, attn_.down_hc8);
            quantize_mat(attn_.up_bf16, attn_.up_hc8);
            quantize_mat(mlp_.down_bf16, mlp_.down_hc8);
            quantize_mat(mlp_.up_bf16, mlp_.up_hc8);
            quantize_mat(output_.down_bf16, output_.down_hc8);
            quantize_mat(output_.up_bf16, output_.up_hc8);
        }
    }
    return true;
}

void NativeMtp::shutdown() {
    clear_pending();
    for (int i = 0; i < kMaxBatchRunning; ++i) end_slot(i);
    for (int i = 0; i < kMaxBatchRunning + 32; ++i) clear_checkpoint(i);
    if (hc8_buf_) cudaFree(hc8_buf_);
    hc8_buf_ = nullptr;
    if (scratch_) cudaFree(scratch_);
    scratch_ = nullptr;
}

void NativeMtp::end_slot(int id) {
    if (pending_slot_ == id) clear_pending();
    auto& slot = slots_[id];
    if (slot.kv) cudaFree(slot.kv);
    slot = {};
}

bool NativeMtp::begin_slot(int id, int max_cells, std::string& err) {
    end_slot(id);
    auto& slot = slots_[id];
    // Preserve live history even when the verifier rejects every proposed
    // token after a multi-row draft crossing the ring boundary.
    slot.capacity = std::min(window_, max_cells) + kRows;
    const size_t kv_bytes = size_t(slot.capacity) * kCellBytes;
    if (cudaMalloc(&slot.kv, kv_bytes + kTailBytes) != cudaSuccess) {
        slot = {};
        err = "Cannot allocate MTP history. Reduce --mtp-window or concurrency.";
        return false;
    }
    slot.tail = reinterpret_cast<float*>(slot.kv + size_t(slot.capacity));
    mtp_bind_slot<<<1, 1, 0, stream_>>>(scratch_->rings, id, slot.kv, slot.capacity);
    if (cudaGetLastError() != cudaSuccess) {
        end_slot(id);
        err = "Cannot bind MTP history";
        return false;
    }
    return true;
}

void NativeMtp::clear_checkpoint(int cache_slot) {
    auto& snapshot = checkpoints_[cache_slot];
    if (snapshot.kv) cudaFree(snapshot.kv);
    snapshot = {};
}

// Snapshots are dense, in chronological order. The live range excludes the
// root (created by the next draft), tentative cells, and the guard region.
// A restore can therefore target a slot with a different ring capacity.
static bool copy_mtp_history(MtpKvCell* ring, int capacity, MtpKvCell* dense, int first,
                             int cells, bool save, cudaStream_t stream) {
    const int begin = first % capacity;
    const int n = std::min(cells, capacity - begin);
    const auto copy = [&](MtpKvCell* a, MtpKvCell* b, int count) {
        return !count || cudaMemcpyAsync(save ? b : a, save ? a : b, size_t(count) * kCellBytes,
                                         cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    };
    return copy(ring + size_t(begin), dense, n)
        && copy(ring, dense + size_t(n), cells - n);
}

bool NativeMtp::save_checkpoint(int cache_slot, int id, int length) {
    if (pending_slot_ == id && !flush_pending()) return false;
    const auto& slot = slots_[id];
    if (length <= 0 || !slot.kv || slot.written != length - 1) return false;
    const int first = prefill_start(length);
    const int cells = slot.written - first;
    auto& dst = checkpoints_[cache_slot];
    if (!dst.kv || dst.capacity < cells || dst.capacity > 2 * std::max(32, cells)) {
        clear_checkpoint(cache_slot);
        if (cudaMalloc(&dst.kv, size_t(cells) * kCellBytes + kTailBytes) != cudaSuccess) return false;
        dst.capacity = cells;
        dst.tail = reinterpret_cast<float*>(dst.kv + size_t(cells));
    }
    dst.written = -1;
    if (!copy_mtp_history(slot.kv, slot.capacity, dst.kv, first, cells, true, stream_) ||
        cudaMemcpyAsync(dst.tail, slot.tail, kTailBytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
        return false;
    dst.written = slot.written;
    return true;
}

bool NativeMtp::restore_checkpoint(int id, int cache_slot, int length) {
    if (pending_slot_ == id) clear_pending();
    const auto& slot = slots_[id];
    const auto& src = checkpoints_[cache_slot];
    if (length <= 0 || !slot.kv || !src.kv || src.written != length - 1) return false;
    const int first = prefill_start(length);
    const int cells = src.written - first;
    if (cells > src.capacity || cells > slot.capacity ||
        !copy_mtp_history(slot.kv, slot.capacity, src.kv, first, cells, false, stream_) ||
        cudaMemcpyAsync(slot.tail, src.tail, kTailBytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
        return false;
    slots_[id].written = src.written;
    return true;
}

// Two or three Q8_0 projections consume the same packed activation.
static void project_q8(const LinearWeight& w, const kernels::GemmWeightCache* cache,
                       const SfQ8_1* x, float* y, int n, cudaStream_t stream) {
    gemm::launch_q8_0_with_prequant(w, cache ? cache->find_q80(w.data) : nullptr,
                                   x, w.cols / 32, y, w.rows, n, stream);
}

void NativeMtp::append(const Slot* slot, const float* residuals, const int32_t* tokens,
                        int first, int n, bool with_query, const void* cursor_override) {
    auto& s = *scratch_;
    const auto ws = gemm::make_workspace_view(ws_);
    float* r = ws.ple_emb;
    float* emb = ws.ple_val;
    float* mixed = ws.ple_val + kPromptRows * kHidden;
    kernels::launch_embedding_gather(model_->token_embd, tokens, n, emb, nullptr, stream_);
    kernels::launch_rms_norm_f32w(emb, norm_e_, mixed, n, kHidden, kRmsEps, stream_);
    kernels::launch_linear(fc_e_, mixed, emb, n, cache_, ws_, stream_);
    kernels::launch_rms_norm_f32w(residuals, norm_h_, ws.hc_xn, n, kHcDim, kRmsEps, stream_);
    kernels::launch_linear(fc_h_, ws.hc_xn, r, n * kHcCount, cache_, ws_, stream_);
    kernels::launch_pdl(n * kHcDim / 256, 256, stream_, mtp_add_embedding, emb, r);
    HcWeights attn_hc = attn_;
    if (n > 16) {
        attn_hc.down_hc8 = {};
        attn_hc.up_hc8 = {};
    }
    kernels::launch_hc_read(attn_hc, r, nullptr, nullptr, mixed, with_query ? s.inj : nullptr,
                            n, ws_, stream_, nullptr, 0, n <= 5 ? 1 : 0);
    float* key = emb;
    float* value = key + n * kKvWidth;
    gemm::launch_quantize_q8_1(mixed, ws.q8_act, n, kHidden, stream_);
    project_q8(k_, cache_, ws.q8_act, key, n, stream_);
    project_q8(v_, cache_, ws.q8_act, value, n, stream_);
    if (with_query) {
        project_q8(q_, cache_, ws.q8_act + size_t(n - 1) * (kHidden / 32), s.q_full, 1, stream_);
    }
    const MtpRing ring = slot ? MtpRing{slot->kv, slot->capacity, first} : MtpRing{};
    const MtpRing* cur = slot ? nullptr
        : (cursor_override ? static_cast<const MtpRing*>(cursor_override) : s.cursor);
    kernels::launch_pdl(dim3(2, n), kDim, stream_, mtp_norm_rope,
        key, norm_k_, value, nullptr, ring, cur);
}

bool NativeMtp::prefill(int id, const float* residuals, const int32_t* tokens,
                        int pos0, int rows, int prompt_size, const int32_t* d_tokens) {
    if (pending_slot_ == id && !flush_pending()) return false;
    auto& slot = slots_[id];
    if (!slot.kv || rows <= 0 || pos0 + rows > prompt_size) return false;
    const int start = prefill_start(prompt_size);
    const int last = pos0 + rows - 1;
    if (last < start) return true;

    const auto project = [&](int p, int token_offset, const float* src, int n) {
        const int32_t* ids = d_tokens ? d_tokens + token_offset : scratch_->tokens;
        if (!d_tokens && cudaMemcpyAsync(scratch_->tokens, tokens + token_offset, n * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream_) != cudaSuccess) return false;
        append(&slot, src, ids, p, n);
        return true;
    };
    // A checkpoint has no knowledge of the following token. Complete that
    // pair from the saved residual only when the new chunk becomes available.
    if (pos0 > start && (slot.written != pos0 - 1 || !project(pos0 - 1, 0, slot.tail, 1)))
        return false;
    for (int p = std::max(pos0, start); p < last; p += kPromptRows) {
        if (!project(p, p - pos0 + 1, residuals + size_t(p - pos0) * kHcDim,
                     std::min(kPromptRows, last - p))) return false;
    }
    if (cudaMemcpyAsync(slot.tail, residuals + size_t(rows - 1) * kHcDim, kTailBytes,
                        cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) return false;
    slot.written = last;
    return cudaGetLastError() == cudaSuccess;
}

void NativeMtp::forward(const Slot* slot, int cell, const float* residuals, const int32_t* token,
                         float* output, int n_rows, const void* cursor_override) {
    auto& s = *scratch_;
    const auto ws = gemm::make_workspace_view(ws_);
    const MtpRing ring = slot ? MtpRing{slot->kv, slot->capacity, cell} : MtpRing{};
    const MtpRing* base_cursor = slot ? nullptr
        : (cursor_override ? static_cast<const MtpRing*>(cursor_override) : s.cursor);
    const MtpRing* q_cursor = base_cursor ? (base_cursor + (n_rows - 1)) : nullptr;
    append(slot, residuals, token, cell, n_rows, true, base_cursor);
    kernels::launch_pdl(kHeads, kDim, stream_, mtp_norm_rope, s.q_full, norm_q_, nullptr, s.query, ring, q_cursor);
    const int length = slot ? std::min(cell + 1, window_) : window_;
    const int splits = std::min((length + 7) / 8, std::clamp((length + 127) / 128, 16, kSplits));
    kernels::launch_pdl(dim3(kHeads, splits), kDim, stream_, mtp_attention_parts,
        ring, q_cursor, s.query, window_, ws.moe_routed_down);
    kernels::launch_pdl(kHeads, kDim, stream_, mtp_attention_merge,
        ws.moe_routed_down, s.q_full, splits, q_cursor, s.attn);
    kernels::launch_linear(o_, s.attn, s.block, 1, cache_, ws_, stream_);
    float* mixed = ws.ple_val;
    float* r_last = ws.ple_emb + size_t(n_rows - 1) * kHcDim;
    const float* inj_last = s.inj + size_t(n_rows - 1) * kHcCount;
    kernels::launch_hc_read(mlp_, r_last, s.block, inj_last, mixed, s.inj2, 1, ws_, stream_);
    kernels::launch_linear(router_, mixed, s.logits, 1, cache_, ws_, stream_);
    kernels::launch_pdl(kHidden / 256 + 2, 256, stream_, mtp_route, s.logits, s.ids, s.weights,
        static_cast<const uint16_t*>(shared_gate_.data), mixed, s.sg, s.packed);
    kernels::launch_pdl(dim3(kFeed / 4, kChosen), 128, stream_, mtp_expert_gate, experts_, s.ids, s.packed, s.acts);
    kernels::launch_pdl(kChosen * kFeed / 128, 128, stream_, mtp_pack_down, s.acts, s.packed);
    gemm::launch_quantize_q8_1(mixed, ws.q8_act, 1, kHidden, stream_);
    project_q8(gate_, cache_, ws.q8_act, s.gate, 1, stream_);
    project_q8(up_, cache_, ws.q8_act, s.up, 1, stream_);
    kernels::launch_swiglu_f32(s.gate, s.up, s.active, kFeed, stream_);
    kernels::launch_linear(down_, s.active, s.shared_out, 1, cache_, ws_, stream_);
    kernels::launch_pdl(kHidden / 4, 128, stream_, mtp_expert_down,
        experts_, s.ids, s.packed, s.weights, s.sg, s.shared_out, s.block);
    kernels::launch_hc_read(output_, r_last, s.block, s.inj2, output, nullptr, 1, ws_, stream_);
}

bool NativeMtp::emit_root(const int32_t* d_slot, const int32_t* d_past, const int32_t* d_anchor,
                           float* d_mixed, int pending_n) {
    if (!scratch_ || !ws_ || !d_slot || !d_past || !d_anchor || !d_mixed ||
        pending_n < 0 || pending_n > kRows) return false;
    if (pending_n == 0) {
        float* prev = gemm::make_workspace_view(ws_).moe_routed_down;
        kernels::launch_pdl(kHcDim / (4 * 256), 256, stream_, mtp_root_input,
            scratch_->rings, d_slot, d_past, static_cast<const int32_t*>(nullptr), 0,
            scratch_->cursor, prev, static_cast<int32_t*>(nullptr));
        forward(nullptr, 0, prev, d_anchor, d_mixed, 1, scratch_->cursor);
    } else {
        kernels::launch_pdl(kHcDim / (4 * 256), 256, stream_, mtp_root_input,
            scratch_->rings, d_slot, d_past, d_anchor, pending_n,
            scratch_->pending_cursor, scratch_->pending_prev, scratch_->pending_tokens);
        forward(nullptr, 0, scratch_->pending_prev, scratch_->pending_tokens,
                d_mixed, pending_n + 1, scratch_->pending_cursor);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool NativeMtp::emit_commit(const kernels::CommitSlice* d_slice, const float* d_R,
                             const int32_t* d_accepted, const int32_t* d_token_ids,
                             int n_keep, bool root_appended, bool defer) {
    if (!scratch_ || !ws_ || n_keep < 1 || n_keep > kRows ||
        !d_slice || !d_R || !d_accepted || !d_token_ids) return false;
    const int n = n_keep - root_appended;
    if (defer && n > 0) {
        kernels::launch_pdl(dim3(kHcDim / (4 * 256), n_keep), 256, stream_, mtp_commit_input,
            scratch_->rings, d_slice, d_R, d_accepted, d_token_ids, root_appended,
            scratch_->pending_cursor, scratch_->pending_prev, scratch_->pending_tokens);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    float* prev = gemm::make_workspace_view(ws_).moe_routed_down;
    kernels::launch_pdl(dim3(kHcDim / (4 * 256), n_keep), 256, stream_, mtp_commit_input,
        scratch_->rings, d_slice, d_R, d_accepted, d_token_ids, root_appended,
        scratch_->cursor, prev, scratch_->tokens);
    if (n) append(nullptr, prev, scratch_->tokens, 0, n, false, scratch_->cursor);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool NativeMtp::flush_pending() {
    if (pending_count_ <= 0) { clear_pending(); return true; }
    if (!scratch_ || !ws_) { clear_pending(); return false; }
    const int n = pending_count_;
    clear_pending();
    append(nullptr, scratch_->pending_prev, scratch_->pending_tokens, 0, n, false, scratch_->pending_cursor);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool NativeMtp::propose(int id, int past, int32_t anchor, int depth,
                        const int32_t* context, Prediction& output) {
    if (has_pending() && !flush_pending()) return false;
    auto& slot = slots_[id];
    auto& s = *scratch_;
    if (depth < 1 || depth > kMaxDepth || !slot.kv || slot.written != past - 1) return false;
    if (cudaMemcpyAsync(s.context, context, sizeof(s.context), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(s.tokens, &anchor, sizeof(anchor), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return false;
    const auto ws = gemm::make_workspace_view(ws_);
    for (int i = 0; i < depth; ++i) {
        forward(&slot, past - 1 + i, i ? ws.ple_emb : slot.tail,
                i ? s.proposals + (i - 1) * kDfTopK : s.tokens, ws.ple_val);
        kernels::launch_lm_head_topk_logprobs(model_->lm_head, ws.ple_val, s.proposals + i * kDfTopK,
            s.log_probs + i * kDfTopK, 1, kDfTopK, cache_, ws_, stream_, false, s.context, 1);
    }
    int32_t ids[kMaxDepth * kDfTopK];
    float lp[kMaxDepth * kDfTopK];
    const int n = depth * kDfTopK;
    if (cudaMemcpyAsync(ids, s.proposals, n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaMemcpyAsync(lp, s.log_probs, n * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess || cudaGetLastError() != cudaSuccess) return false;
    for (int i = 0; i < depth; ++i) {
        output.tokens[i] = ids[i * kDfTopK];
        output.log_p[i] = lp[i * kDfTopK];
        if (unsigned(output.tokens[i]) >= kVocabSize || !std::isfinite(output.log_p[i])) return false;
    }
    slot.written = past; // Only the first pair included a target residual.
    return true;
}

bool NativeMtp::commit(int id, int past, int32_t anchor, const float* residuals,
                       const int32_t* rows, const int32_t* emitted, int count) {
    if (has_pending() && !flush_pending()) return false;
    auto& slot = slots_[id];
    auto& s = *scratch_;
    if (count < 1 || count > kRows || !slot.kv || (slot.written != past && slot.written != past - 1))
        return false;
    // Catch up if an edit or large batch skipped neural drafting entirely.
    const int first = slot.written;
    const int n = past + count - 1 - first;
    if (n > 0) {
        float* prev = gemm::make_workspace_view(ws_).moe_routed_down;
        int32_t tokens[kRows];
        for (int j = 0; j < n; ++j) {
            const int r = first + j - past;
            tokens[j] = r < 0 ? anchor : emitted[r];
            const float* source = r < 0 ? slot.tail : residuals + size_t(rows[r]) * kHcDim;
            if (cudaMemcpyAsync(prev + j * kHcDim, source, kHcDim * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) return false;
        }
        if (cudaMemcpyAsync(s.tokens, tokens, n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
        append(&slot, prev, s.tokens, first, n);
    }
    if (cudaMemcpyAsync(slot.tail, residuals + size_t(rows[count - 1]) * kHcDim,
                        kHcDim * sizeof(float), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
        return false;
    slot.written = first + n;
    return cudaGetLastError() == cudaSuccess;
}

} // namespace sf
