#pragma once
// include/sf_config.h — Ground-truth architectural & hardware constants for superfast-blackwell
// Target: Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt (qwen4exp + DFlash2) on RTX Spark N1X (sm_121a, 120 GiB UMA)

#include <cstddef>
#include <cstdint>

namespace sf {

// ---------------------------------------------------------------------------
// 1. Hardware & Pack Container Constants (.basalt BASALTMF v2/v3)
// ---------------------------------------------------------------------------
inline constexpr char     kBasaltMagic[8]        = {'B','A','S','A','L','T','M','F'};
inline constexpr uint32_t kBasaltVersionV2       = 2;
inline constexpr uint32_t kBasaltVersionV3       = 3;
inline constexpr uint64_t kBasaltHeaderBytes     = 64ULL << 10;   // 65,536 B
inline constexpr uint64_t kBasaltSectionAlign    = 2ULL << 20;    // 2 MiB
inline constexpr uint32_t kBasaltMaxSections     = 256;

inline constexpr char     kHc8Magic[8]           = {'B','A','S','A','L','T','H','8'};
inline constexpr uint32_t kHc8Version            = 1;

// ---------------------------------------------------------------------------
// 2. Target Model Geometry: qwen4exp (Qwen4-35B-A3B)
// ---------------------------------------------------------------------------
inline constexpr int      kNumLayers             = 40;
inline constexpr int      kHiddenSize            = 2048;          // qwen4exp.embedding_length
inline constexpr int      kVocabSize             = 248320;
// Draft-only projection. The target head always sees the full vocabulary.
// 163,840 covers ASCII/English, code, and Qwen4 multi-byte CJK tokens [98304..163840).
inline constexpr int      kDraftCommonRows       = 163840;
inline constexpr int      kDraftTailStart        = 248000;
inline constexpr int      kDraftHeadRows         = kDraftCommonRows + kVocabSize - kDraftTailStart;
inline constexpr float    kRmsEps                = 1e-6f;         // ALL norms in qwen4exp & dflash2 use plain * w (1+w already baked!)

// 4-Stream Gated Hyper-Connections (wraps EVERY sublayer + output_hc)
inline constexpr int      kHcCount               = 4;             // qwen4exp.hyper_connection.count
inline constexpr int      kHcDim                 = kHcCount * kHiddenSize; // 8192
inline constexpr int      kHcLowRank             = 256;           // qwen4exp.hyper_connection.low_rank
inline constexpr int      kHc8GroupSize          = 32;            // int8 codes + 1 fp16 scale per 32 cols

// Hybrid Layer Schedule:
//   l % 4 != 3 (30 layers: 0,1,2, 4,5,6, ..., 36,37,38) -> GDN (Gated DeltaNet)
//   l % 4 == 3 (10 layers: 3,7,11,15,19,23,27,31,35,39) -> QSA (Qwen Sparse GQA Attention w/ Block-4 Indexer)
inline constexpr int      kFullAttnInterval      = 4;
inline constexpr int      kNumGdnLayers          = 30;
inline constexpr int      kNumQsaLayers          = 10;

constexpr bool is_qsa_layer(int layer) noexcept { return (layer % kFullAttnInterval) == (kFullAttnInterval - 1); }
constexpr bool is_gdn_layer(int layer) noexcept { return !is_qsa_layer(layer); }

// GDN (Gated DeltaNet) Constants (30 layers)
inline constexpr int      kGdnStateSize          = 128;           // S = 128
inline constexpr int      kGdnKHeads             = 16;            // ssm.group_count (q & k heads; NOTE: qh = v_head % 16!)
inline constexpr int      kGdnVHeads             = 32;            // ssm.time_step_rank (v heads)
inline constexpr int      kGdnConvKernel         = 4;             // ssm.conv_kernel (history = 3 rows)
inline constexpr int      kGdnQkDim              = kGdnKHeads * kGdnStateSize; // 2048
inline constexpr int      kGdnValueDim           = kGdnVHeads * kGdnStateSize; // 4096 (ssm.inner_size)
inline constexpr int      kGdnConvChannels       = 2 * kGdnQkDim + kGdnValueDim; // 8192 [q(2048) | k(2048) | v(4096)]

// QSA (Qwen Sparse GQA Attention + Block-4 DSA Indexer) Constants (10 layers)
inline constexpr int      kQsaHeads              = 16;            // attention.head_count
inline constexpr int      kQsaKvHeads            = 2;             // attention.head_count_kv (GQA 8:1)
inline constexpr int      kQsaHeadDim            = 256;           // attention.key_length = value_length = 256
inline constexpr int      kQsaQFullDim           = kQsaHeads * 2 * kQsaHeadDim; // 8192: per head [q(256), gate(256)]!
inline constexpr int      kQsaKvDim              = kQsaKvHeads * kQsaHeadDim;   // 512
inline constexpr int      kQsaOutInDim           = kQsaHeads * kQsaHeadDim;     // 4096
inline constexpr int      kQsaRopeDim            = 64;            // partial NeoX RoPE on first 64 of 256 (and 64 of 128 in indexer)
inline constexpr float    kRopeFreqBase          = 10000000.0f;   // 1e7
inline constexpr int      kQsaIdxHeads           = 4;             // attention.indexer.head_count
inline constexpr int      kQsaIdxKeyDim          = 128;           // attention.indexer.key_length
inline constexpr int      kQsaIdxBlock           = 4;             // attention.compress_ratios = 4
inline constexpr int      kQsaIdxTopKCells       = 2048;          // attention.indexer.top_k
inline constexpr int      kQsaIdxSelectionCap    = kQsaIdxTopKCells + kQsaIdxBlock - 1; // 2051 cells (512 blocks + up to 3 tail cells; identity when n_kv <= 2051!)
inline constexpr int      kQsaIdxTopKBlocks      = kQsaIdxTopKCells / kQsaIdxBlock; // 512

// PLE (Per-Layer N-Gram Embedding) Constants — ONLY on Layer 1 (before blk.1.hc_attn)
inline constexpr int      kPleLayer              = 1;
inline constexpr int      kPleHeads              = 16;            // 8 bigram + 8 trigram heads
inline constexpr int      kPleHeadDim            = 128;           // 16 * 128 = 2048
inline constexpr int      kPleNgramSize          = 3;
inline constexpr int      kPleHeadsPerNgram      = 8;
inline constexpr int32_t  kPleEosTokenId         = 248044;
inline constexpr int32_t  kPleImageTokenId       = 248056;
inline constexpr int      kPleConvKernel         = 4;             // dilation = 3 -> taps at t-9, t-6, t-3, t
inline constexpr int      kPleConvDilation       = 3;
inline constexpr int      kPleHistoryRows        = 9;             // last 9 normalized [8192] vectors
inline constexpr uint64_t kPleTotalRows          = 160003584ULL;  // IQ4_NL [128, 160003584], 72 B/row = 11,520,258,048 B
inline constexpr uint32_t kPleRowBytes           = (kPleHeadDim / 32) * 18; // 72 B

inline constexpr uint64_t kPleMultipliers[3] = {
    23703573157769ULL, 20109073645365ULL, 8052911324071ULL
};
inline constexpr uint64_t kPleHeadVocabSizes[16] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};
inline constexpr uint64_t kPleHeadOffsets[16] = {
    0ULL,         10000019ULL,  20000098ULL,  30000201ULL,
    40000322ULL,  50000461ULL,  60000602ULL,  70000771ULL,
    80000960ULL,  90001183ULL,  100001412ULL, 110001659ULL,
    120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
};

// MoE Constants (all 40 layers)
inline constexpr int      kNumExperts            = 256;
inline constexpr int      kNumExpertsUsed        = 8;             // top-8 softmax-over-256 + renorm (clamp 2^-14)
inline constexpr int      kExpertFfSize          = 512;
inline constexpr int      kSharedExpertFfSize    = 512;
inline constexpr uint64_t kExpertMatrixBytes     = (uint64_t)kExpertFfSize * kHiddenSize / 64 * 36; // 589,824 B
inline constexpr uint64_t kExpertTailBytes       = 16;            // float {s_gate, s_up, s_down, 0.0f}
inline constexpr uint64_t kExpertBlobBytes       = 3 * kExpertMatrixBytes + kExpertTailBytes;       // 1,769,488 B
inline constexpr uint64_t kExpertLayerBytes      = (uint64_t)kNumExperts * kExpertBlobBytes;        // 452,988,928 B

// ---------------------------------------------------------------------------
// 3. DFlash2 Block Drafter Constants (81 tensors, 421,022,208 B)
// ---------------------------------------------------------------------------
inline constexpr int      kDfLayers              = 5;
inline constexpr int      kDfBlockSize           = 8;             // row 0 = anchor, rows 1..7 = mask -> 7 draft positions
inline constexpr int32_t  kDfMaskTokenId         = 248077;
inline constexpr int      kDfNumTargets          = 5;
inline constexpr int      kDfTargetLayers[5]     = {19, 23, 27, 31, 35}; // CRITICAL: taps mixed[2048] of blk.{20,24,28,32,36}.hc_attn!
inline constexpr int      kDfTapDim              = kDfNumTargets * kHiddenSize; // 10240
inline constexpr int      kDfWindow              = 2048;
inline constexpr bool     kDfCausal              = true;          // causal intra-block + sliding-window context attention
inline constexpr int      kDfHeads               = 16;
inline constexpr int      kDfKvHeads             = 2;
inline constexpr int      kDfHeadDim             = 128;           // full 128-dim NeoX RoPE (theta = 1e7)
inline constexpr int      kDfFfSize              = 6144;
inline constexpr int      kDfConvGroup           = 16;            // groups = 2048 / 16 = 128; dyn proj = 4 * 128 = 512
inline constexpr int      kDfConvGroups          = kHiddenSize / kDfConvGroup; // 128
inline constexpr int      kDfRank                = 256;           // candidate_selector rank
inline constexpr int      kDfMaxBlockSize        = 16;
inline constexpr int      kDfMaxTopK             = 32;
inline constexpr int      kDfTopK                = 16;            // top-16 logprob candidates per draft position

// ---------------------------------------------------------------------------
// 4. Special Token IDs (Qwen4 BPE, vocab = 248,320, merges = 500,709)
// ---------------------------------------------------------------------------
inline constexpr int32_t  kTokEndOfText          = 248044;        // <|endoftext|> (BOS / PAD / PLE EOS)
inline constexpr int32_t  kTokImStart            = 248045;        // <|im_start|>
inline constexpr int32_t  kTokImEnd              = 248046;        // <|im_end|> (EOS)
inline constexpr int32_t  kTokImagePad           = 248056;        // <|image_pad|>
inline constexpr int32_t  kTokToolCallStart      = 248058;        // <tool_call>
inline constexpr int32_t  kTokToolCallEnd        = 248059;        // </tool_call>
inline constexpr int32_t  kTokThinkStart         = 248068;        // <think>
inline constexpr int32_t  kTokThinkEnd           = 248069;        // </think>

// ---------------------------------------------------------------------------
// 5. GGML / Basalt Tensor Type IDs
// ---------------------------------------------------------------------------
enum class TensorDType : uint32_t {
    F32          = 0,
    F16          = 1,
    Q4_0         = 2,
    Q5_0         = 6,
    Q5_1         = 7,
    Q8_0         = 8,   // 32 elems -> 34 B: {fp16 d, int8 qs[32]}
    Q4_K         = 12,
    Q5_K         = 13,
    Q6_K         = 14,  // 256 elems -> 210 B: {uint8 ql[128], uint8 qh[64], int8 scales[16], fp16 d}
    IQ4_NL       = 20,  // 32 elems -> 18 B: {fp16 d, uint8 qs[16]} split-halves w/ kIq4Nl[16]
    IQ4_XS       = 23,
    BF16         = 30,
    NVFP4_BLOCKS = 40,  // 64 elems -> 36 B: {ue4m3 scales[4], uint8 qs[32]} split-halves per 16 + tensor fp32 scale
    Q2_0         = 42,  // 64 elems -> 18 B: {fp16 d, uint8 qs[16]} (code - 1) * d (used in mtp/experts)
    NVFP4_PLANES = 45,  // rows*K/64*36 B: codes [rows][K/2] adjacent pairs + swizzled ue4m3 scales (dflash2)
    HC8          = 100, // BASALTH8: int8 [rows][cols] + fp16 scales [rows][srow], 1 scale per 32 cols
};

// Runtime Engine Limits for Static CUDA Graph Buckets
inline constexpr int      kMaxTreeNodes          = 64;            // supports M=1, 8, 16, 24, 32, 64 static graph buckets
inline constexpr int      kMaxBatchRunning       = 64;            // C=1..64 concurrent sequences
inline constexpr int      kKvPageSize            = 64;            // multiple of kQsaIdxBlock (4)

} // namespace sf
