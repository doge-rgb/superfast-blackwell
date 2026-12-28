#pragma once
// include/sf_model.hpp — Clean Device-Ready Weight Structs for qwen4exp (40L) & DFlash2 (5L)
// Designed so kernels-gemm, kernels-attn, and engine-spec pass flat POD pointers directly into CUDA Graphs!

#include "sf_config.h"
#include "sf_pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sf {

// ---------------------------------------------------------------------------
// POD Device Weight Descriptors (trivially copyable into CUDA kernel args)
// ---------------------------------------------------------------------------

// Generic Quantized / Dense Linear Matrix View
// Convention: weight matrix represents W of logical shape [out_features, in_features] (each output row has `in_features` contiguous elements)
// Note: In GGUF meta.tensors, shape is [ne0 = in_features, ne1 = out_features]. In dflash2/hc8, shape is [rows = out_features, cols = in_features].
// `LinearWeight` ALWAYS normalizes `rows = out_features` and `cols = in_features`!
struct LinearWeight {
    const void*     data      = nullptr;  // device pointer to primary payload (Q6_K, Q8_0, BF16, NVFP4_PLANES, or HC8 codes)
    const uint16_t* hc8_scale = nullptr;  // non-null when HC8: device pointer to [rows, srow] fp16 scales
    const float*    d_scale   = nullptr;  // non-null when NVFP4_PLANES: device pointer to 1-element FP32 global scale
    float           h_scale   = 1.0f;     // host copy of global FP32 scale
    TensorDType     dtype     = TensorDType::F32;
    int32_t         rows      = 0;        // out_features (N)
    int32_t         cols      = 0;        // in_features  (K)
    int32_t         srow      = 0;        // HC8 scale stride per row
};
static_assert(sizeof(LinearWeight) == 48 && alignof(LinearWeight) == 8);
static_assert(offsetof(LinearWeight, data) == 0);
static_assert(offsetof(LinearWeight, hc8_scale) == 8);
static_assert(offsetof(LinearWeight, d_scale) == 16);
static_assert(offsetof(LinearWeight, h_scale) == 24);
static_assert(offsetof(LinearWeight, dtype) == 28);
static_assert(offsetof(LinearWeight, rows) == 32);
static_assert(offsetof(LinearWeight, cols) == 36);
static_assert(offsetof(LinearWeight, srow) == 40);

// Hyper-Connection Sublayer Weights (wraps Attn/GDN and MoE, plus output_hc with has_inject=false)
struct HcWeights {
    const float*    norm_f32  = nullptr;  // [8192] F32 in gguf (already includes +1)
    LinearWeight    down_bf16;            // [256, 8192] BF16 in gguf
    LinearWeight    up_bf16;              // [8192, 256] BF16 in gguf
    LinearWeight    inj_bf16;             // [4, 8192]   BF16 in gguf (empty on output_hc)
    LinearWeight    down_hc8;             // [256, 8192] INT8+FP16 in hc8 (srow=256)
    LinearWeight    up_hc8;               // [8192, 256] INT8+FP16 in hc8 (srow=8)
    LinearWeight    inj_hc8;              // [4, 8192]   INT8+FP16 in hc8 (srow=256; empty on output_hc)
    bool            has_inject = true;
};

// GDN (Gated DeltaNet) Weights (30 layers: l % 4 != 3)
struct GdnLayerWeights {
    LinearWeight    attn_qkv;             // Q6_K [8192, 2048] -> [q(2048) | k(2048) | v(4096)]
    LinearWeight    attn_gate;            // Q6_K [4096, 2048] -> z[4096]
    const float*    ssm_conv1d = nullptr; // F32  [8192, 4] (4 taps contiguous per channel c: tap 3 is current)
    LinearWeight    ssm_alpha;            // BF16 [32, 2048]
    LinearWeight    ssm_beta;             // BF16 [32, 2048]
    const float*    ssm_dt_bias= nullptr; // F32  [32]
    const float*    ssm_a      = nullptr; // F32  [32] (-exp(A_log) < 0)
    const float*    ssm_norm   = nullptr; // F32  [128]
    LinearWeight    ssm_out;              // Q6_K [2048, 4096]
};

// QSA (Qwen Sparse GQA Attention + Block-4 Indexer) Weights (10 layers: l % 4 == 3)
struct QsaLayerWeights {
    LinearWeight    attn_q;               // Q6_K [8192, 2048] -> 16 heads x [q(256), gate(256)] interleaved per head!
    LinearWeight    attn_k;               // Q6_K [512, 2048]  -> 2 heads x 256
    LinearWeight    attn_v;               // Q6_K [512, 2048]  -> 2 heads x 256
    const float*    attn_q_norm = nullptr;// F32  [256]
    const float*    attn_k_norm = nullptr;// F32  [256]
    LinearWeight    attn_output;          // Q6_K [2048, 4096]

    LinearWeight    idx_q_proj;           // BF16 [512, 2048]  -> 4 heads x 128
    LinearWeight    idx_k_proj;           // BF16 [128, 2048]  -> 128 raw key
    const float*    idx_q_norm  = nullptr;// F32  [128]
    const float*    idx_k_norm  = nullptr;// F32  [128]
};

// PLE (Per-Layer N-Gram Embedding) Weights — ONLY Layer 1
struct PleLayerWeights {
    const uint8_t*  table_iq4nl = nullptr;// IQ4_NL [160003584, 128], 72 B/row (11.52 GB zero-copy GPU pointer!)
    uint64_t        table_rows  = kPleTotalRows;
    LinearWeight    ple_key;              // BF16 [8192, 2048]
    LinearWeight    ple_value;            // BF16 [2048, 2048]
    const float*    norm_key    = nullptr;// F32  [8192]
    const float*    norm_query  = nullptr;// F32  [8192]
    const float*    norm_conv   = nullptr;// F32  [8192]
    const uint16_t* conv1d_f16  = nullptr;// F16  [8192, 4] (4 fp16 taps per channel c, dilation=3 -> t-9,t-6,t-3,t)
};

// MoE Weights (all 40 layers)
struct MoeLayerWeights {
    LinearWeight    router;               // BF16 [256, 2048] (blk.l.ffn_gate_inp.weight)
    const uint8_t*  experts_base = nullptr; // NVFP4_BLOCKS: 256 experts x 1,769,488 B
    uint64_t        expert_stride= kExpertBlobBytes;
    // Within each expert blob (e in 0..255):
    //   [0 .. 589824)         : gate [512, 2048] NVFP4_BLOCKS (1152 B/row)
    //   [589824 .. 1179648)   : up   [512, 2048] NVFP4_BLOCKS (1152 B/row)
    //   [1179648 .. 1769472)  : down [2048, 512] NVFP4_BLOCKS (288 B/row)
    //   [1769472 .. 1769488)  : float4 {s_gate, s_up, s_down, 0.0f}

    // Gated Shared Expert
    LinearWeight    shexp_gate_inp;       // BF16 [1, 2048] (ffn_gate_inp_shexp.weight -> scalar sigmoid gate!)
    LinearWeight    shexp_gate;           // Q6_K [512, 2048]
    LinearWeight    shexp_up;             // Q6_K [512, 2048]
    LinearWeight    shexp_down;           // Q6_K [2048, 512]
};

struct TargetLayerWeights {
    int             layer_idx   = 0;
    bool            is_qsa      = false;
    bool            has_ple     = false;
    HcWeights       hc_attn;
    HcWeights       hc_ffn;
    GdnLayerWeights gdn;                  // valid when !is_qsa
    QsaLayerWeights qsa;                  // valid when is_qsa
    PleLayerWeights ple;                  // valid when has_ple (layer_idx == 1)
    MoeLayerWeights moe;
};

// ---------------------------------------------------------------------------
// DFlash2 Block Drafter Weights (5 layers, 81 tensors)
// ---------------------------------------------------------------------------
struct DFlash2LayerWeights {
    const uint16_t* attn_norm_bf16 = nullptr; // BF16 [2048] (input_layernorm.weight)
    const uint16_t* attn_conv_base = nullptr; // BF16 [4, 2048] ([2,2,2048]: pre=[0..4096), post=[4096..8192))
    LinearWeight    attn_conv_proj;           // BF16 [512, 2048] ([4*128, 2048])

    LinearWeight    q_proj;                   // NVFP4_PLANES [2048, 2048] (16 * 128)
    LinearWeight    k_proj;                   // NVFP4_PLANES [256, 2048]  (2 * 128)
    LinearWeight    v_proj;                   // NVFP4_PLANES [256, 2048]  (2 * 128)
    LinearWeight    o_proj;                   // NVFP4_PLANES [2048, 2048]
    const uint16_t* q_norm_bf16    = nullptr; // BF16 [128]
    const uint16_t* k_norm_bf16    = nullptr; // BF16 [128]

    const uint16_t* post_norm_bf16 = nullptr; // BF16 [2048] (post_attention_layernorm.weight)
    const uint16_t* mlp_conv_base  = nullptr; // BF16 [4, 2048] ([2,2,2048])
    LinearWeight    mlp_conv_proj;            // BF16 [512, 2048]

    LinearWeight    gate_proj;                // NVFP4_PLANES [6144, 2048]
    LinearWeight    up_proj;                  // NVFP4_PLANES [6144, 2048]
    LinearWeight    down_proj;                // NVFP4_PLANES [2048, 6144]
};

struct DFlash2Weights {
    bool            loaded           = false;
    LinearWeight    fc;                       // NVFP4_PLANES [2048, 10240] (projects 5 x 2048 target taps)
    const uint16_t* hidden_norm_bf16 = nullptr; // BF16 [2048]
    const uint16_t* norm_bf16        = nullptr; // BF16 [2048] (final drafter norm before shared LM head)

    LinearWeight    sel_hidden_proj;          // BF16 [256, 2048]
    const uint16_t* pred_codebook    = nullptr; // BF16 [248320, 256]
    const uint16_t* succ_codebook    = nullptr; // BF16 [248320, 256]

    DFlash2LayerWeights layers[kDfLayers];
};

// Proposal-only vocabulary. The target always projects every Q8_0 row.
inline constexpr int kDraftContextRows = 1024;
struct DraftVocab {
    std::vector<int32_t> base;
    int frequent_rows = 0;
    std::vector<uint64_t> membership, extended;
    bool in_second_tier(int32_t id) const noexcept {
        if (extended.empty() || static_cast<uint32_t>(id) >= kVocabSize) return false;
        return ((extended[id >> 6] & ~membership[id >> 6]) >> (id & 63)) & 1u;
    }
    bool enabled() const noexcept { return !base.empty(); }
};

struct DraftContext {
    void reset() noexcept { scored.clear(); }
    void fill(const DraftVocab& vocab, const std::vector<int32_t>& committed,
              int32_t anchor, int32_t* output);
private:
    std::vector<uint64_t> scored;
    int32_t ring[kDraftContextRows]{};
    size_t cursor = 0, seen = 0;
};

// ---------------------------------------------------------------------------
// Complete Zero-Copy Device Model View
// ---------------------------------------------------------------------------
struct ModelWeights {
    LinearWeight        token_embd;           // Q8_0 [248320, 2048] in gguf
    HcWeights           output_hc;            // output_hc_{norm,down,up} (has_inject = false)
    LinearWeight        lm_head;              // Q8_0 [248320, 2048] (output.weight in gguf; shared w/ DFlash2!)

    TargetLayerWeights  layers[kNumLayers];
    PleLayerWeights     ple;                  // convenience copy of layers[1].ple
    DFlash2Weights      dflash2;
    DraftVocab          draft_vocab;
    std::vector<LinearWeight> mtp_q8; // Optional native MTP projections to swizzle alongside the head

    // Device buffer holding scalar FP32 scales for DFlash2 NVFP4_PLANES tensors (allocated once at bind time)
    float*              d_nvfp4_scales = nullptr;

    // Populate all pointers from an open BasaltPack (allocates tiny ~256B d_nvfp4_scales on GPU if gpu_mapped)
    bool bind(const BasaltPack& pack, std::string& err);
    void release();
};

} // namespace sf
