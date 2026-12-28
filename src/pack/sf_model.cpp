// src/pack/sf_model.cpp — Validates and Binds All qwen4exp (40L) & DFlash2 (5L) Device Weights

#include "sf_model.hpp"

#include "sf_gpu.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <vector>

namespace sf {

namespace {

const uint8_t* active_ptr(const BasaltPack& pack, const TensorMeta& tm) {
    return pack.gpu_mapped() ? tm.dev_ptr : tm.host_ptr;
}

// GGUF 2D matrix convention: shape is [ne0 = cols (in_features), ne1 = rows (out_features)]
bool bind_gguf_linear(const BasaltPack& pack, const std::string& name, int32_t want_rows, int32_t want_cols,
                      TensorDType want_dtype, LinearWeight& out, std::string& err) {
    const TensorMeta* tm = pack.find_gguf_tensor(name);
    if (!tm) {
        err = "Missing GGUF tensor: " + name;
        return false;
    }
    if (tm->dtype != want_dtype) {
        err = "GGUF tensor '" + name + "' unexpected dtype (got " + std::to_string(static_cast<uint32_t>(tm->dtype)) +
              ", expected " + std::to_string(static_cast<uint32_t>(want_dtype)) + ")";
        return false;
    }
    if (tm->n_dims != 2 || tm->shape[0] != want_cols || tm->shape[1] != want_rows) {
        err = "GGUF tensor '" + name + "' shape mismatch: got [" + std::to_string(tm->shape[0]) + ", " +
              std::to_string(tm->shape[1]) + "], expected [" + std::to_string(want_cols) + ", " + std::to_string(want_rows) + "]";
        return false;
    }
    const uint8_t* ptr = active_ptr(pack, *tm);
    if (!ptr) {
        err = "Null pointer for GGUF tensor: " + name;
        return false;
    }
    out = LinearWeight{};
    out.data  = ptr;
    out.dtype = tm->dtype;
    out.rows  = want_rows;
    out.cols  = want_cols;
    return true;
}

const void* bind_gguf_raw(const BasaltPack& pack, const std::string& name, int64_t want_elems,
                          TensorDType want_dtype, std::string& err) {
    const TensorMeta* tm = pack.find_gguf_tensor(name);
    if (!tm) {
        err = "Missing GGUF tensor: " + name;
        return nullptr;
    }
    if (tm->dtype != want_dtype || tm->numel() != want_elems) {
        err = "GGUF tensor '" + name + "' dtype/numel mismatch (got numel=" + std::to_string(tm->numel()) +
              ", want=" + std::to_string(want_elems) + ")";
        return nullptr;
    }
    const uint8_t* ptr = active_ptr(pack, *tm);
    if (!ptr) {
        err = "Null pointer for GGUF tensor: " + name;
        return nullptr;
    }
    return ptr;
}

bool bind_hc8_linear(const BasaltPack& pack, const std::string& name, uint32_t want_rows, uint32_t want_cols,
                     LinearWeight& out, std::string& err) {
    const Hc8TensorView* hv = pack.find_hc8_tensor(name);
    if (!hv) {
        err = "Missing HC8 tensor: " + name;
        return false;
    }
    if (hv->rows != want_rows || hv->cols != want_cols) {
        err = "HC8 tensor '" + name + "' shape mismatch";
        return false;
    }
    out = LinearWeight{};
    out.data      = pack.gpu_mapped() ? static_cast<const void*>(hv->dev_codes) : static_cast<const void*>(hv->host_codes);
    out.hc8_scale = pack.gpu_mapped() ? hv->dev_scales : hv->host_scales;
    out.dtype     = TensorDType::HC8;
    out.rows      = static_cast<int32_t>(hv->rows);
    out.cols      = static_cast<int32_t>(hv->cols);
    out.srow      = static_cast<int32_t>(hv->srow);
    if (!out.data || !out.hc8_scale) {
        err = "Null pointer for HC8 tensor: " + name;
        return false;
    }
    return true;
}

bool bind_hc_group(const BasaltPack& pack, const std::string& prefix, bool has_inject, HcWeights& hc, std::string& err) {
    hc = HcWeights{};
    hc.has_inject = has_inject;
    hc.norm_f32 = static_cast<const float*>(bind_gguf_raw(pack, prefix + "norm.weight", kHcDim, TensorDType::F32, err));
    if (!hc.norm_f32) return false;

    if (!bind_gguf_linear(pack, prefix + "down.weight", kHcLowRank, kHcDim, TensorDType::BF16, hc.down_bf16, err)) return false;
    if (!bind_gguf_linear(pack, prefix + "up.weight",   kHcDim, kHcLowRank, TensorDType::BF16, hc.up_bf16, err))   return false;
    if (!bind_hc8_linear (pack, prefix + "down.weight", kHcLowRank, kHcDim, hc.down_hc8, err))                     return false;
    if (!bind_hc8_linear (pack, prefix + "up.weight",   kHcDim, kHcLowRank, hc.up_hc8, err))                       return false;

    if (has_inject) {
        if (!bind_gguf_linear(pack, prefix + "inject.weight", kHcCount, kHcDim, TensorDType::BF16, hc.inj_bf16, err)) return false;
        if (!bind_hc8_linear (pack, prefix + "inject.weight", kHcCount, kHcDim, hc.inj_hc8, err))                     return false;
    }
    return true;
}

// DFlash2 2D matrix convention: shape in meta.dflash2 is [rows = out_features, cols = in_features]
bool bind_df_linear(const BasaltPack& pack, const std::string& name, int32_t want_rows, int32_t want_cols,
                    TensorDType want_dtype, std::vector<float>& host_scales, std::vector<LinearWeight*>& scale_targets,
                    LinearWeight& out, std::string& err) {
    const TensorMeta* tm = pack.find_dflash2_tensor(name);
    if (!tm) {
        err = "Missing DFlash2 tensor: " + name;
        return false;
    }
    if (tm->dtype != want_dtype || tm->n_dims != 2 || tm->shape[0] != want_rows || tm->shape[1] != want_cols) {
        err = "DFlash2 tensor '" + name + "' shape/dtype mismatch";
        return false;
    }
    const uint8_t* ptr = active_ptr(pack, *tm);
    if (!ptr) {
        err = "Null pointer for DFlash2 tensor: " + name;
        return false;
    }
    out = LinearWeight{};
    out.data    = ptr;
    out.dtype   = tm->dtype;
    out.rows    = want_rows;
    out.cols    = want_cols;
    out.h_scale = tm->has_scale ? tm->scale : 1.0f;
    if (want_dtype == TensorDType::NVFP4_PLANES) {
        if (!tm->has_scale) {
            err = "DFlash2 NVFP4_PLANES tensor '" + name + "' missing FP32 scale";
            return false;
        }
        host_scales.push_back(out.h_scale);
        scale_targets.push_back(&out);
    }
    return true;
}

const uint16_t* bind_df_bf16(const BasaltPack& pack, const std::string& name, int64_t want_elems, std::string& err) {
    const TensorMeta* tm = pack.find_dflash2_tensor(name);
    if (!tm || tm->dtype != TensorDType::BF16 || tm->numel() != want_elems) {
        err = "Missing or malformed DFlash2 BF16 tensor: " + name;
        return nullptr;
    }
    const uint8_t* ptr = active_ptr(pack, *tm);
    if (!ptr) {
        err = "Null pointer for DFlash2 BF16 tensor: " + name;
        return nullptr;
    }
    return reinterpret_cast<const uint16_t*>(ptr);
}

// The first descending ID separates two frequency tiers, each sorted by
// physical token ID. The frequent head is a prefix of the extended head.
// Legacy packs or an invalid optional section keep the original screen.
void bind_draft_vocab(const BasaltPack& pack, DraftVocab& vocab) {
    const char* mode = std::getenv("SF_DRAFT_VOCAB");
    const char* exact = std::getenv("SF_EXACT_DRAFT_HEAD");
    if ((mode && std::strcmp(mode, "0") == 0) || (exact && std::strcmp(exact, "1") == 0) ||
        std::getenv("SF_DFLASH_FULL_HEAD")) return;
    const auto* section = pack.find_section("mtp/draft_vocab");
    if (!section || !section->host_ptr || !section->bytes ||
        section->bytes % sizeof(int32_t) || section->bytes > kVocabSize * sizeof(int32_t)) return;
    std::vector<int32_t> ids(section->bytes / sizeof(int32_t));
    std::memcpy(ids.data(), section->host_ptr, section->bytes);
    if (const char* path = std::getenv("SF_DRAFT_VOCAB_FILE")) {
        std::ifstream f(path, std::ios::ate | std::ios::binary);
        auto n = static_cast<std::streamoff>(f.tellg());
        if (n <= 0 || n > 4*kVocabSize || n%4) return;
        ids.resize(size_t(n)/4);
        if (!f.seekg(0).read(reinterpret_cast<char*>(ids.data()),n)) return;
    }
    std::vector<uint64_t> seen((kVocabSize + 63) / 64);
    size_t split = ids.size();
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto id = static_cast<uint32_t>(ids[i]);
        if (id >= kVocabSize) return;
        const uint64_t bit = uint64_t{1} << (id & 63);
        if (seen[id >> 6] & bit) return;
        seen[id >> 6] |= bit;
        if (i && ids[i] < ids[i - 1]) {
            if (split != ids.size()) return;
            split = i;
        }
    }
    // The two-pass shortlist needs a full stripe of valid rows and room
    // for one session's dynamic tail in its second stripe.
    if (split < 32768 || split + kDraftContextRows > 65536) return;
    vocab.base.assign(ids.begin(), ids.begin() + split);
    vocab.membership.assign(seen.size(), 0);
    for (const int32_t id : vocab.base)
        vocab.membership[id >> 6] |= uint64_t{1} << (id & 63);
    vocab.frequent_rows = static_cast<int>(split);
    if (ids.size() > split && ids.size() + kDraftContextRows <= 131072 &&
        !(mode && std::strcmp(mode, "1") == 0)) {
        vocab.base = std::move(ids);
        vocab.extended = std::move(seen);
    }
}

} // namespace

void DraftContext::fill(const DraftVocab& vocab, const std::vector<int32_t>& committed,
                        int32_t anchor, int32_t* output) {
    if (!vocab.enabled()) return;
    auto append = [&](int32_t id) {
        if (static_cast<uint32_t>(id) >= kVocabSize) return;
        const uint64_t bit = uint64_t{1} << (id & 63);
        if (scored[id >> 6] & bit) return;
        int32_t& old = ring[cursor++ % kDraftContextRows];
        if (old >= 0) scored[old >> 6] &= ~(uint64_t{1} << (old & 63));
        old = id;
        scored[id >> 6] |= bit;
    };
    if (scored.empty() || seen > committed.size()) {
        scored = vocab.membership;
        cursor = 0;
        std::fill_n(ring, kDraftContextRows, -1);
        // Seed from the latest distinct prompt tokens, evict oldest first.
        for (auto it = committed.rbegin(); it != committed.rend() && cursor < 768; ++it)
            append(*it);
        std::reverse(ring, ring + cursor);
        seen = committed.size();
    }
    while (seen < committed.size()) append(committed[seen++]);
    append(anchor);
    std::memcpy(output, ring, sizeof(ring));
}

void ModelWeights::release() {
    if (d_nvfp4_scales != nullptr) {
        cudaFree(d_nvfp4_scales);
        d_nvfp4_scales = nullptr;
    }
    *this = ModelWeights{};
}

bool ModelWeights::bind(const BasaltPack& pack, std::string& err) {
    release();
    if (!pack.is_open()) {
        err = "BasaltPack is not open";
        return false;
    }
    if (pack.architecture() != "qwen4exp") {
        err = "Unsupported architecture '" + pack.architecture() + "' (expected 'qwen4exp')";
        return false;
    }
    if (pack.expert_layers().size() != kNumLayers) {
        err = "Expected 40 layers in experts.layout, got " + std::to_string(pack.expert_layers().size());
        return false;
    }

    // 1. Global Embeddings, Final Hyper-Connection & LM Head
    if (!bind_gguf_linear(pack, "token_embd.weight", kVocabSize, kHiddenSize, TensorDType::Q8_0, token_embd, err)) return false;
    if (!bind_hc_group   (pack, "output_hc_", false, output_hc, err))                                              return false;
    if (!bind_gguf_linear(pack, "output.weight",     kVocabSize, kHiddenSize, TensorDType::Q8_0, lm_head, err))    return false;

    // 2. All 40 Hybrid GDN / QSA + MoE (+ Layer 1 PLE) Blocks
    for (int l = 0; l < kNumLayers; ++l) {
        TargetLayerWeights& lw = layers[l];
        lw.layer_idx = l;
        lw.is_qsa    = is_qsa_layer(l);
        lw.has_ple   = (l == kPleLayer);

        const std::string p = "blk." + std::to_string(l) + ".";
        if (!bind_hc_group(pack, p + "hc_attn_", true, lw.hc_attn, err)) return false;
        if (!bind_hc_group(pack, p + "hc_ffn_",  true, lw.hc_ffn,  err)) return false;

        if (!lw.is_qsa) {
            // GDN layer (30 layers)
            GdnLayerWeights& g = lw.gdn;
            if (!bind_gguf_linear(pack, p + "attn_qkv.weight",  kGdnConvChannels, kHiddenSize, TensorDType::Q6_K, g.attn_qkv,  err)) return false;
            if (!bind_gguf_linear(pack, p + "attn_gate.weight", kGdnValueDim,     kHiddenSize, TensorDType::Q6_K, g.attn_gate, err)) return false;
            g.ssm_conv1d = static_cast<const float*>(bind_gguf_raw(pack, p + "ssm_conv1d.weight",
                                static_cast<int64_t>(kGdnConvKernel) * kGdnConvChannels, TensorDType::F32, err));
            if (!g.ssm_conv1d) return false;
            if (!bind_gguf_linear(pack, p + "ssm_alpha.weight", kGdnVHeads, kHiddenSize, TensorDType::BF16, g.ssm_alpha, err)) return false;
            if (!bind_gguf_linear(pack, p + "ssm_beta.weight",  kGdnVHeads, kHiddenSize, TensorDType::BF16, g.ssm_beta,  err)) return false;
            g.ssm_dt_bias = static_cast<const float*>(bind_gguf_raw(pack, p + "ssm_dt.bias",     kGdnVHeads,   TensorDType::F32, err));
            g.ssm_a       = static_cast<const float*>(bind_gguf_raw(pack, p + "ssm_a",           kGdnVHeads,   TensorDType::F32, err));
            g.ssm_norm    = static_cast<const float*>(bind_gguf_raw(pack, p + "ssm_norm.weight", kGdnStateSize,TensorDType::F32, err));
            if (!g.ssm_dt_bias || !g.ssm_a || !g.ssm_norm) return false;
            if (!bind_gguf_linear(pack, p + "ssm_out.weight", kHiddenSize, kGdnValueDim, TensorDType::Q6_K, g.ssm_out, err)) return false;
        } else {
            // QSA layer (10 layers)
            QsaLayerWeights& q = lw.qsa;
            if (!bind_gguf_linear(pack, p + "attn_q.weight",      kQsaQFullDim, kHiddenSize, TensorDType::Q6_K, q.attn_q,      err)) return false;
            if (!bind_gguf_linear(pack, p + "attn_k.weight",      kQsaKvDim,    kHiddenSize, TensorDType::Q6_K, q.attn_k,      err)) return false;
            if (!bind_gguf_linear(pack, p + "attn_v.weight",      kQsaKvDim,    kHiddenSize, TensorDType::Q6_K, q.attn_v,      err)) return false;
            q.attn_q_norm = static_cast<const float*>(bind_gguf_raw(pack, p + "attn_q_norm.weight", kQsaHeadDim, TensorDType::F32, err));
            q.attn_k_norm = static_cast<const float*>(bind_gguf_raw(pack, p + "attn_k_norm.weight", kQsaHeadDim, TensorDType::F32, err));
            if (!q.attn_q_norm || !q.attn_k_norm) return false;
            if (!bind_gguf_linear(pack, p + "attn_output.weight", kHiddenSize,  kQsaOutInDim,TensorDType::Q6_K, q.attn_output, err)) return false;

            if (!bind_gguf_linear(pack, p + "indexer.q_proj.weight", kQsaIdxHeads * kQsaIdxKeyDim, kHiddenSize, TensorDType::BF16, q.idx_q_proj, err)) return false;
            if (!bind_gguf_linear(pack, p + "indexer.k_proj.weight", kQsaIdxKeyDim,                kHiddenSize, TensorDType::BF16, q.idx_k_proj, err)) return false;
            q.idx_q_norm = static_cast<const float*>(bind_gguf_raw(pack, p + "indexer.q_norm.weight", kQsaIdxKeyDim, TensorDType::F32, err));
            q.idx_k_norm = static_cast<const float*>(bind_gguf_raw(pack, p + "indexer.k_norm.weight", kQsaIdxKeyDim, TensorDType::F32, err));
            if (!q.idx_q_norm || !q.idx_k_norm) return false;
        }

        // Layer 1 PLE
        if (lw.has_ple) {
            PleLayerWeights& pl = lw.ple;
            const TensorMeta* t_emb = pack.find_gguf_tensor("per_layer_token_embd.weight");
            if (!t_emb || t_emb->dtype != TensorDType::IQ4_NL || t_emb->n_dims != 2 ||
                t_emb->shape[0] != kPleHeadDim || static_cast<uint64_t>(t_emb->shape[1]) != kPleTotalRows) {
                err = "Missing or malformed per_layer_token_embd.weight";
                return false;
            }
            pl.table_iq4nl = active_ptr(pack, *t_emb);
            pl.table_rows  = kPleTotalRows;
            if (!pl.table_iq4nl) { err = "Null pointer for per_layer_token_embd.weight"; return false; }

            if (!bind_gguf_linear(pack, p + "ple_key.weight",   kHcDim,      kHiddenSize, TensorDType::BF16, pl.ple_key,   err)) return false;
            if (!bind_gguf_linear(pack, p + "ple_value.weight", kHiddenSize, kHiddenSize, TensorDType::BF16, pl.ple_value, err)) return false;
            pl.norm_key   = static_cast<const float*>(bind_gguf_raw(pack, p + "ple_norm_key.weight",   kHcDim, TensorDType::F32, err));
            pl.norm_query = static_cast<const float*>(bind_gguf_raw(pack, p + "ple_norm_query.weight", kHcDim, TensorDType::F32, err));
            pl.norm_conv  = static_cast<const float*>(bind_gguf_raw(pack, p + "ple_norm_conv.weight",  kHcDim, TensorDType::F32, err));
            pl.conv1d_f16 = static_cast<const uint16_t*>(bind_gguf_raw(pack, p + "ple_conv1d.weight",
                                static_cast<int64_t>(kPleConvKernel) * kHcDim, TensorDType::F16, err));
            if (!pl.norm_key || !pl.norm_query || !pl.norm_conv || !pl.conv1d_f16) return false;
            ple = pl;
        }

        // MoE (all 40 layers)
        MoeLayerWeights& m = lw.moe;
        if (!bind_gguf_linear(pack, p + "ffn_gate_inp.weight",       kNumExperts,       kHiddenSize,         TensorDType::BF16, m.router,         err)) return false;
        if (!bind_gguf_linear(pack, p + "ffn_gate_inp_shexp.weight", 1,                 kHiddenSize,         TensorDType::BF16, m.shexp_gate_inp, err)) return false;
        if (!bind_gguf_linear(pack, p + "ffn_gate_shexp.weight",     kSharedExpertFfSize, kHiddenSize,       TensorDType::Q6_K, m.shexp_gate,     err)) return false;
        if (!bind_gguf_linear(pack, p + "ffn_up_shexp.weight",       kSharedExpertFfSize, kHiddenSize,       TensorDType::Q6_K, m.shexp_up,       err)) return false;
        if (!bind_gguf_linear(pack, p + "ffn_down_shexp.weight",     kHiddenSize,       kSharedExpertFfSize, TensorDType::Q6_K, m.shexp_down,     err)) return false;

        const ExpertLayerLayout& el = pack.expert_layers()[static_cast<size_t>(l)];
        if (el.gu_type != 40 || el.d_type != 40 || el.n_experts != kNumExperts || el.blob_bytes != kExpertBlobBytes) {
            err = "Unexpected expert layout parameters on layer " + std::to_string(l);
            return false;
        }
        m.experts_base  = pack.gpu_mapped() ? el.dev_base : el.host_base;
        m.expert_stride = el.blob_bytes;
        if (!m.experts_base) {
            err = "Null experts_base on layer " + std::to_string(l);
            return false;
        }
    }

    // 3. DFlash2 Block Drafter (81 tensors)
    if (pack.has_dflash2()) {
        std::vector<float> host_scales;
        std::vector<LinearWeight*> scale_targets;
        host_scales.reserve(40);
        scale_targets.reserve(40);

        if (!bind_df_linear(pack, "fc.weight", kHiddenSize, kDfTapDim, TensorDType::NVFP4_PLANES,
                            host_scales, scale_targets, dflash2.fc, err)) return false;
        dflash2.hidden_norm_bf16 = bind_df_bf16(pack, "hidden_norm.weight", kHiddenSize, err);
        dflash2.norm_bf16        = bind_df_bf16(pack, "norm.weight",        kHiddenSize, err);
        if (!dflash2.hidden_norm_bf16 || !dflash2.norm_bf16) return false;

        if (!bind_df_linear(pack, "candidate_selector.hidden_projection.weight", kDfRank, kHiddenSize, TensorDType::BF16,
                            host_scales, scale_targets, dflash2.sel_hidden_proj, err)) return false;
        dflash2.pred_codebook = bind_df_bf16(pack, "candidate_selector.predecessor_codebook", static_cast<int64_t>(kVocabSize) * kDfRank, err);
        dflash2.succ_codebook = bind_df_bf16(pack, "candidate_selector.successor_codebook",   static_cast<int64_t>(kVocabSize) * kDfRank, err);
        if (!dflash2.pred_codebook || !dflash2.succ_codebook) return false;

        const int32_t aq = kDfHeads * kDfHeadDim;     // 2048
        const int32_t kv = kDfKvHeads * kDfHeadDim;   // 256
        const int32_t cg = 4 * kDfConvGroups;         // 512

        for (int l = 0; l < kDfLayers; ++l) {
            DFlash2LayerWeights& dl = dflash2.layers[l];
            const std::string p = "layers." + std::to_string(l) + ".";

            dl.attn_norm_bf16 = bind_df_bf16(pack, p + "input_layernorm.weight",          kHiddenSize,     err);
            dl.attn_conv_base = bind_df_bf16(pack, p + "attention_conv.base_kernel",      4 * kHiddenSize, err);
            dl.q_norm_bf16    = bind_df_bf16(pack, p + "self_attn.q_norm.weight",         kDfHeadDim,      err);
            dl.k_norm_bf16    = bind_df_bf16(pack, p + "self_attn.k_norm.weight",         kDfHeadDim,      err);
            dl.post_norm_bf16 = bind_df_bf16(pack, p + "post_attention_layernorm.weight", kHiddenSize,     err);
            dl.mlp_conv_base  = bind_df_bf16(pack, p + "mlp_conv.base_kernel",            4 * kHiddenSize, err);
            if (!dl.attn_norm_bf16 || !dl.attn_conv_base || !dl.q_norm_bf16 || !dl.k_norm_bf16 ||
                !dl.post_norm_bf16 || !dl.mlp_conv_base) return false;

            if (!bind_df_linear(pack, p + "attention_conv.kernel_projection.weight", cg, kHiddenSize, TensorDType::BF16,
                                host_scales, scale_targets, dl.attn_conv_proj, err)) return false;
            if (!bind_df_linear(pack, p + "mlp_conv.kernel_projection.weight",       cg, kHiddenSize, TensorDType::BF16,
                                host_scales, scale_targets, dl.mlp_conv_proj,  err)) return false;

            if (!bind_df_linear(pack, p + "self_attn.q_proj.weight", aq,          kHiddenSize, TensorDType::NVFP4_PLANES,
                                host_scales, scale_targets, dl.q_proj, err)) return false;
            if (!bind_df_linear(pack, p + "self_attn.k_proj.weight", kv,          kHiddenSize, TensorDType::NVFP4_PLANES,
                                host_scales, scale_targets, dl.k_proj, err)) return false;
            if (!bind_df_linear(pack, p + "self_attn.v_proj.weight", kv,          kHiddenSize, TensorDType::NVFP4_PLANES,
                                host_scales, scale_targets, dl.v_proj, err)) return false;
            if (!bind_df_linear(pack, p + "self_attn.o_proj.weight", kHiddenSize, aq,          TensorDType::NVFP4_PLANES,
                                host_scales, scale_targets, dl.o_proj, err)) return false;

            if (!bind_df_linear(pack, p + "mlp.gate_proj.weight", kDfFfSize,   kHiddenSize, TensorDType::NVFP4_PLANES,
                                host_scales, scale_targets, dl.gate_proj, err)) return false;
            if (!bind_df_linear(pack, p + "mlp.up_proj.weight",   kDfFfSize,   kHiddenSize, TensorDType::NVFP4_PLANES,
                                host_scales, scale_targets, dl.up_proj,   err)) return false;
            if (!bind_df_linear(pack, p + "mlp.down_proj.weight", kHiddenSize, kDfFfSize,   TensorDType::NVFP4_PLANES,
                                host_scales, scale_targets, dl.down_proj, err)) return false;
        }

        if (pack.gpu_mapped() && !host_scales.empty()) {
            const size_t sb = host_scales.size() * sizeof(float);
            if (cudaMalloc(reinterpret_cast<void**>(&d_nvfp4_scales), sb) != cudaSuccess ||
                cudaMemcpy(d_nvfp4_scales, host_scales.data(), sb, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "Failed to upload DFlash2 NVFP4 global FP32 scales to GPU";
                release();
                return false;
            }
            for (size_t i = 0; i < scale_targets.size(); ++i) {
                scale_targets[i]->d_scale = d_nvfp4_scales + i;
            }
        }
        bind_draft_vocab(pack, draft_vocab);
        if (std::getenv("SF_DRAFT_VOCAB_FILE") && !draft_vocab.enabled()) {
            err = "invalid or unsupported draft vocabulary";
            return false;
        }
        dflash2.loaded = true;
    }

    return true;
}

} // namespace sf
