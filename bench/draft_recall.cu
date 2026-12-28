// Diagnostic only. Compare two draft heads on identical normalized hidden states.
// The planner always receives the screened proposals. Timings here include extra
// launches, host transfers and CPU reference calculations.
#include "sf_kernels.cuh"
#include "../kernels/gemm/sf_gemm_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace sf::kernels {
namespace {
void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "Draft comparison failed (%s)\n", cudaGetErrorString(status));
    std::abort();
}

template<class T>
void download(std::vector<T>& host, const T* src, cudaStream_t stream) {
    check(cudaMemcpyAsync(host.data(), src, host.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
}
} // namespace

void measure_draft_recall(const LinearWeight& head, const float* x,
                          int32_t* ids, float* lp, int M, int K,
                          const GemmWeightCache* cache, void* workspace, cudaStream_t stream, bool compact,
                          const int32_t* context, int rows_per_slot, int keep,
                          const float* mtp_mixed, int mtp_quarters) {
    // The recall report samples ordinary seven-position, top-16 drafts.
    // A joint head also writes the padded MTP row, outside that report.
    if (mtp_mixed || M != 7 || K != 16) {
        launch_lm_head_topk_logprobs(head, x, ids, lp, M, K, cache, workspace, stream, compact,
                                      context, rows_per_slot, keep, mtp_mixed, mtp_quarters);
        return;
    }
    if (!cache || !cache->find_draft_head(head.data) || !cache->find_q80(head.data) ||
        head.rows != kVocabSize) {
        std::fprintf(stderr, "Expected screened Q8_0 head, seven draft rows and Top-16\n");
        std::abort();
    }
    // Sample all positions in one out of eight draft invocations.
    static thread_local unsigned ordinal = 0;
    const unsigned n = ordinal++;
    auto propose = [&](const GemmWeightCache* view) {
        launch_lm_head_topk_logprobs(head, x, ids, lp, M, K, view, workspace, stream, compact,
                                      context, rows_per_slot, keep);
    };
    if (n % 8 != 0) {
        propose(cache);
        return;
    }

    // The Q8_0 view borrows only the packed head. Keep all writes on the
    // caller's stream and leave the original screen and its allocations intact.
    GemmWeightCache exact{};
    exact.q80_map.emplace(head.data, *cache->find_q80(head.data));
    std::vector<int32_t> full_ids(M * K), screen_ids(M * K);
    std::vector<float> full_lp(M * K), screen_lp(M * K);
    std::vector<float> logits(M * head.rows);
    launch_lm_head_topk_logprobs(head, x, ids, lp, M, K, &exact, workspace, stream, false);
    download(full_ids, ids, stream);
    download(full_lp, lp, stream);
    // The full head materializes logits in this scratch buffer before Top-K.
    download(logits, gemm_internal::make_workspace_view(workspace).moe_routed_down, stream);
    propose(cache);
    download(screen_ids, ids, stream);
    download(screen_lp, lp, stream);
    check(cudaStreamSynchronize(stream));

    std::vector<int> order(head.rows);
    for (int m = 0; m < M; ++m) {
        const float* row = logits.data() + m * head.rows;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + K, order.end(), [row](int a, int b) {
            return row[a] != row[b] ? row[a] > row[b] : a < b;
        });
        const double peak = row[order[0]];
        double sum = 0;
        for (int i = 0; i < head.rows; ++i) sum += std::exp(row[i] - peak);
        const double lse = peak + std::log(sum);
        int hits = 0, exact_matches = 0;
        double max_error = 0;
        for (int k = 0; k < K; ++k) {
            const int j = m * K + k;
            if (screen_ids[j] < 0 || screen_ids[j] >= head.rows ||
                !std::isfinite(screen_lp[j]) || !std::isfinite(full_lp[j]) ||
                std::find(screen_ids.begin() + m * K, screen_ids.begin() + j, screen_ids[j])
                    != screen_ids.begin() + j) {
                std::fprintf(stderr, "Invalid or repeated proposal in row %d\n", m);
                std::abort();
            }
            hits += std::find(order.begin(), order.begin() + K, screen_ids[j]) != order.begin() + K;
            exact_matches += full_ids[j] == order[k];
            max_error = std::max(max_error, std::abs((row[order[k]] - lse) - full_lp[j]));
        }
        // Infer the normalizer from the winning rescored Q8_0 logit. This
        // includes any rounding difference in the short-list dot product.
        const double screen_error = std::abs((row[screen_ids[m*K]] - lse) - screen_lp[m*K]);
        std::fprintf(stderr, "RECALL\t%u\t%d\t%d\t%d\t%d\t%.10g\t%.10g\n",
                     n, m, screen_ids[m*K] == order[0], hits, exact_matches, screen_error, max_error);
    }
}
} // namespace sf::kernels
