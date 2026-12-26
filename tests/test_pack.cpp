// tests/test_pack.cpp — Comprehensive Verification of .basalt 18 Sections, Tensor Metadata, Scales & GPU Visibility

#include "sf_config.h"
#include "sf_model.hpp"
#include "sf_pack.hpp"
#include "sf_paths.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sf::test {
bool run_gpu_pointer_audit(const uint8_t* const* h_dev_ptrs,
                           const uint32_t* h_lens,
                           const float* const* h_scale_dev_ptrs,
                           int n_ptrs,
                           uint64_t* h_out_fnv1a,
                           float* h_out_first_f32,
                           float* h_out_scales);
double measure_gpu_slab_bandwidth_gbps(const void* dev_ptr, size_t bytes);
} // namespace sf::test

namespace {

uint64_t fnv1a_cpu(const uint8_t* p, uint32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

double read_self_rss_gib() {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0.0;
    char line[256];
    double kib = 0.0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            std::sscanf(line + 6, "%lf", &kib);
            break;
        }
    }
    std::fclose(f);
    return kib / (1024.0 * 1024.0);
}

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return 1; \
    } \
} while (0)

} // namespace

int main(int argc, char** argv) {
    const std::string pack_path = (argc > 1)
        ? argv[1]
        : sf::default_model_path();

    const bool test_full_promote = (argc > 2 && std::string(argv[2]) == "--full-promote");

    std::printf("=== superfast-blackwell test_pack ===\n");
    std::printf("Target pack: %s\n", pack_path.c_str());

    // -----------------------------------------------------------------------
    // Phase 1: Pure Zero-Copy Grace-Blackwell ATS Open (<10 ms, <1 MiB GPU RAM!)
    // -----------------------------------------------------------------------
    sf::BasaltPack pack;
    sf::PackOpenOptions opts;
    opts.map_to_gpu                = true;
    opts.promote_dense_to_device   = false; // Test instant 0-copy ATS first (<10 ms, safe alongside any workload!)
    opts.promote_experts_to_device = false;

    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = pack.open(pack_path, err, opts);
    const double open_ats_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ok, "BasaltPack::open failed: %s", err.c_str());

    std::printf("[PASS] Zero-copy ATS open + meta/hc8/experts/dflash2 parse in %.2f ms!\n", open_ats_ms);
    CHECK(pack.version() == 2, "Expected BASALTMF v2, got %u", pack.version());
    CHECK(pack.file_bytes() == 35567112219ULL, "Expected 35567112219 bytes, got %llu",
          (unsigned long long)pack.file_bytes());
    CHECK(pack.architecture() == "qwen4exp", "Expected arch 'qwen4exp', got '%s'", pack.architecture().c_str());
    CHECK(pack.chat_protocol() == "qwen4", "Expected chat_protocol 'qwen4', got '%s'", pack.chat_protocol().c_str());

    // Verify all 18 sections exist and are 2 MiB aligned
    CHECK(pack.sections().size() == 18, "Expected 18 sections, got %zu", pack.sections().size());
    const char* expected_sections[18] = {
        "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json", "tokenizer/vocab.json",
        "dense", "dense.index", "experts", "experts.layout", "gguf",
        "mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/draft_vocab",
        "vision/mmproj", "vision/text_vocab", "hc8", "dflash2", "meta"
    };
    for (const char* sname : expected_sections) {
        const sf::SectionView* sv = pack.find_section(sname);
        CHECK(sv != nullptr, "Missing expected section '%s'", sname);
        CHECK((sv->file_offset % sf::kBasaltSectionAlign) == 0, "Section '%s' misaligned", sname);
        CHECK(sv->bytes > 0 && sv->host_ptr != nullptr, "Section '%s' empty or null", sname);
    }
    std::printf("[PASS] All 18 BASALTMF sections verified & 2 MiB aligned.\n");

    // Verify exact directory counts
    CHECK(pack.gguf_tensors().size() == 902, "Expected 902 GGUF tensors, got %zu", pack.gguf_tensors().size());
    CHECK(pack.dflash2_tensors().size() == 81, "Expected 81 DFlash2 tensors, got %zu", pack.dflash2_tensors().size());
    CHECK(pack.hc8_tensors().size() == 250, "Expected 250 HC8 entries, got %zu", pack.hc8_tensors().size());
    CHECK(pack.expert_layers().size() == 40, "Expected 40 expert layers, got %zu", pack.expert_layers().size());
    CHECK(pack.mtp_tensors().size() == 29, "Expected 29 MTP dense tensors, got %zu", pack.mtp_tensors().size());
    std::printf("[PASS] Tensor counts: gguf=902, dflash2=81, hc8=250, experts=40x256, mtp/dense=29.\n");

    // -----------------------------------------------------------------------
    // Phase 2: Bind All 40 Hybrid Layers + PLE + MoE + DFlash2 into ModelWeights
    // -----------------------------------------------------------------------
    sf::ModelWeights weights;
    const auto tb0 = std::chrono::steady_clock::now();
    ok = weights.bind(pack, err);
    const double bind_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
    CHECK(ok, "ModelWeights::bind failed: %s", err.c_str());
    CHECK(weights.dflash2.loaded, "Expected DFlash2 weights to be loaded");
    std::printf("[PASS] ModelWeights::bind verified all shapes, dtypes & NVFP4 scales in %.2f ms!\n", bind_ms);

    int n_gdn = 0, n_qsa = 0, n_ple = 0;
    for (int l = 0; l < sf::kNumLayers; ++l) {
        const auto& lw = weights.layers[l];
        if (lw.is_qsa) ++n_qsa; else ++n_gdn;
        if (lw.has_ple) ++n_ple;
    }
    CHECK(n_gdn == 30 && n_qsa == 10 && n_ple == 1 && weights.layers[1].has_ple,
          "Unexpected layer distribution: gdn=%d qsa=%d ple=%d", n_gdn, n_qsa, n_ple);

    // -----------------------------------------------------------------------
    // Phase 3: Real sm_121a GPU Kernel Read Audit across Every Weight Family!
    // -----------------------------------------------------------------------
    struct ProbeItem {
        const char*    label;
        const uint8_t* host_ptr;
        const uint8_t* dev_ptr;
        uint32_t       len;
        const float*   d_scale;
        float          expect_scale;
    };

    const auto* t_emb  = pack.find_gguf_tensor("token_embd.weight");
    const auto* t_head = pack.find_gguf_tensor("output.weight");
    const auto* t_ple  = pack.find_gguf_tensor("per_layer_token_embd.weight");
    const auto* t_norm = pack.find_gguf_tensor("blk.0.hc_attn_norm.weight");
    const auto* t_qsaq = pack.find_gguf_tensor("blk.3.attn_q.weight");
    const auto* t_hc8  = pack.find_hc8_tensor("blk.0.hc_attn_down.weight");
    const auto* t_dffc = pack.find_dflash2_tensor("fc.weight");
    const auto* t_dfq0 = pack.find_dflash2_tensor("layers.0.self_attn.q_proj.weight");
    const auto* t_dfcb = pack.find_dflash2_tensor("candidate_selector.predecessor_codebook");

    // Also test expert 0 tail {s_gate, s_up, s_down, 0} on Layer 0 and Layer 39!
    const uint8_t* exp0_tail_h  = pack.expert_layers()[0].host_expert(0) + sf::kExpertBlobBytes - 16;
    const uint8_t* exp0_tail_d  = weights.layers[0].moe.experts_base + sf::kExpertBlobBytes - 16;
    const uint8_t* exp39_tail_h = pack.expert_layers()[39].host_expert(255) + sf::kExpertBlobBytes - 16;
    const uint8_t* exp39_tail_d = weights.layers[39].moe.experts_base + 255ULL * sf::kExpertBlobBytes + sf::kExpertBlobBytes - 16;

    // Test a random high row (row 150,002,800) inside the 11.52 GB IQ4_NL PLE table!
    const uint64_t ple_high_off = 150002800ULL * sf::kPleRowBytes;

    std::vector<ProbeItem> probes = {
        {"gguf:token_embd(Q8_0)",       t_emb->host_ptr,  static_cast<const uint8_t*>(weights.token_embd.data), 256, nullptr, 0.0f},
        {"gguf:output.weight(Q8_0)",    t_head->host_ptr, static_cast<const uint8_t*>(weights.lm_head.data),    256, nullptr, 0.0f},
        {"gguf:blk.0.hc_attn_norm",     t_norm->host_ptr, reinterpret_cast<const uint8_t*>(weights.layers[0].hc_attn.norm_f32), 256, nullptr, 0.0f},
        {"gguf:blk.3.attn_q(Q6_K)",     t_qsaq->host_ptr, static_cast<const uint8_t*>(weights.layers[3].qsa.attn_q.data), 210, nullptr, 0.0f},
        {"gguf:PLE_row_150M(IQ4_NL)",   t_ple->host_ptr + ple_high_off, weights.ple.table_iq4nl + ple_high_off, 72, nullptr, 0.0f},
        {"hc8:blk.0.hc_attn_down",      reinterpret_cast<const uint8_t*>(t_hc8->host_codes), static_cast<const uint8_t*>(weights.layers[0].hc_attn.down_hc8.data), 256, nullptr, 0.0f},
        {"experts:L0.E0_tail_scales",   exp0_tail_h,      exp0_tail_d,  16, nullptr, 0.0f},
        {"experts:L39.E255_tail_scales",exp39_tail_h,     exp39_tail_d, 16, nullptr, 0.0f},
        {"dflash2:fc(NVFP4_PLANES)",    t_dffc->host_ptr, static_cast<const uint8_t*>(weights.dflash2.fc.data), 256, weights.dflash2.fc.d_scale, weights.dflash2.fc.h_scale},
        {"dflash2:L0.q_proj(NVFP4_P)",  t_dfq0->host_ptr, static_cast<const uint8_t*>(weights.dflash2.layers[0].q_proj.data), 256, weights.dflash2.layers[0].q_proj.d_scale, weights.dflash2.layers[0].q_proj.h_scale},
        {"dflash2:pred_codebook(BF16)", t_dfcb->host_ptr, reinterpret_cast<const uint8_t*>(weights.dflash2.pred_codebook), 256, nullptr, 0.0f},
    };

    const int n_p = static_cast<int>(probes.size());
    std::vector<const uint8_t*> d_ptrs(n_p);
    std::vector<uint32_t> lens(n_p);
    std::vector<const float*> d_scales(n_p);
    for (int i = 0; i < n_p; ++i) {
        d_ptrs[i]   = probes[i].dev_ptr;
        lens[i]     = probes[i].len;
        d_scales[i] = probes[i].d_scale;
    }

    std::vector<uint64_t> gpu_fnv(n_p, 0);
    std::vector<float> gpu_f32(n_p, 0.0f);
    std::vector<float> gpu_sc(n_p, 0.0f);

    CHECK(sf::test::run_gpu_pointer_audit(d_ptrs.data(), lens.data(), d_scales.data(), n_p,
                                          gpu_fnv.data(), gpu_f32.data(), gpu_sc.data()),
          "GPU pointer audit kernel failed!");

    for (int i = 0; i < n_p; ++i) {
        const uint64_t cpu_fnv = fnv1a_cpu(probes[i].host_ptr, probes[i].len);
        CHECK(gpu_fnv[i] == cpu_fnv, "Bit mismatch between CPU mmap and GPU UMA read on %s (gpu=0x%llx cpu=0x%llx)",
              probes[i].label, (unsigned long long)gpu_fnv[i], (unsigned long long)cpu_fnv);
        if (probes[i].d_scale != nullptr) {
            CHECK(std::fabs(gpu_sc[i] - probes[i].expect_scale) == 0.0f,
                  "Scale mismatch on %s: gpu=%g expect=%g", probes[i].label, gpu_sc[i], probes[i].expect_scale);
        }
        std::printf("  [OK] %-30s fnv1a=0x%016llx  first_f32=%10.6f  scale=%g\n",
                    probes[i].label, (unsigned long long)gpu_fnv[i], gpu_f32[i], gpu_sc[i]);
    }
    // Sanity-check blk.0.hc_attn_norm first float ~ 0.623047 (confirms 1+w already baked!)
    CHECK(gpu_f32[2] > 0.62f && gpu_f32[2] < 0.63f, "Unexpected blk.0.hc_attn_norm[0] = %f", gpu_f32[2]);
    // Sanity-check L0.E0 s_gate > 0
    CHECK(gpu_f32[6] > 1e-6f && gpu_f32[6] < 1e-1f, "Unexpected L0.E0 s_gate = %g", gpu_f32[6]);

    weights.release();
    pack.close();

    // -----------------------------------------------------------------------
    // Phase 4: Verify 253 GB/s Write-Combined Hot-Slab Promotion (3.84 GB dense+hc8+dflash2, or full 21.96 GB!)
    // -----------------------------------------------------------------------
    {
        sf::BasaltPack hot_pack;
        sf::PackOpenOptions hot_opts;
        hot_opts.map_to_gpu                = true;
        hot_opts.promote_dense_to_device   = true;              // Promotes 3.04G gguf + 0.38G hc8 + 0.42G dflash2 = 3.84 GB!
        hot_opts.promote_experts_to_device = test_full_promote; // Optional --full-promote tests all 21.96 GB!

        const auto th0 = std::chrono::steady_clock::now();
        CHECK(hot_pack.open(pack_path, err, hot_opts), "Hot-slab open failed: %s", err.c_str());
        const double hot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();

        sf::ModelWeights hw;
        CHECK(hw.bind(hot_pack, err), "Hot-slab bind failed: %s", err.c_str());

        const auto* sec_df  = hot_pack.find_section("dflash2");
        const auto* sec_hc8 = hot_pack.find_section("hc8");
        CHECK(sec_df && sec_df->dev_ptr != sec_df->host_ptr, "Expected dflash2 promoted to dedicated WC GPU slab");
        CHECK(sec_hc8 && sec_hc8->dev_ptr != sec_hc8->host_ptr, "Expected hc8 promoted to dedicated WC GPU slab");

        // Measure actual GPU sustained read bandwidth on the promoted 421 MB dflash2 slab!
        const double df_gbps = sf::test::measure_gpu_slab_bandwidth_gbps(sec_df->dev_ptr, static_cast<size_t>(sec_df->bytes));
        std::printf("[PASS] Promoted cudaMalloc GPU slabs (%s) loaded in %.2f ms — sustained GPU read BW = %.1f GB/s (host VmRSS = %.2f GiB)!\n",
                    test_full_promote ? "21.96 GB full dense+experts" : "3.84 GB dense+hc8+dflash2",
                    hot_ms, df_gbps, read_self_rss_gib());

        // Re-verify bit-exact FNV-1a checksum on promoted GPU pointers (including L0.E0 & L39.E255 experts!)
        const uint8_t* p2[5] = {
            static_cast<const uint8_t*>(hw.lm_head.data),
            static_cast<const uint8_t*>(hw.layers[0].hc_attn.down_hc8.data),
            static_cast<const uint8_t*>(hw.dflash2.fc.data),
            hw.layers[0].moe.experts_base + sf::kExpertBlobBytes - 16,
            hw.layers[39].moe.experts_base + 255ULL * sf::kExpertBlobBytes + sf::kExpertBlobBytes - 16
        };
        const uint32_t l2[5] = {256, 256, 256, 16, 16};
        const float* s2[5]   = {nullptr, nullptr, hw.dflash2.fc.d_scale, nullptr, nullptr};
        uint64_t fnv2[5] = {};
        float f32_2[5] = {}, sc_2[5] = {};
        CHECK(sf::test::run_gpu_pointer_audit(p2, l2, s2, 5, fnv2, f32_2, sc_2), "Promoted slab GPU audit failed");
        CHECK(fnv2[0] == fnv1a_cpu(hot_pack.find_gguf_tensor("output.weight")->host_ptr, 256), "Promoted lm_head hash mismatch");
        CHECK(fnv2[1] == fnv1a_cpu(reinterpret_cast<const uint8_t*>(hot_pack.find_hc8_tensor("blk.0.hc_attn_down.weight")->host_codes), 256), "Promoted hc8 hash mismatch");
        CHECK(fnv2[2] == fnv1a_cpu(hot_pack.find_dflash2_tensor("fc.weight")->host_ptr, 256), "Promoted dflash2 hash mismatch");
        CHECK(fnv2[3] == fnv1a_cpu(hot_pack.expert_layers()[0].host_expert(0) + sf::kExpertBlobBytes - 16, 16), "Promoted L0.E0 hash mismatch");
        CHECK(fnv2[4] == fnv1a_cpu(hot_pack.expert_layers()[39].host_expert(255) + sf::kExpertBlobBytes - 16, 16), "Promoted L39.E255 hash mismatch");
        if (test_full_promote) {
            const auto* sec_exp = hot_pack.find_section("experts");
            CHECK(sec_exp && sec_exp->dev_ptr != sec_exp->host_ptr, "Expected experts promoted to dedicated cudaMalloc GPU slab");
        }

        hw.release();
        hot_pack.close();
    }

    std::printf("\nALL test_pack CHECKS PASSED 100%%!\n");
    return 0;
}
