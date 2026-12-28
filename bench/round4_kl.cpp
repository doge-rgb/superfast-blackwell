// Full-vocabulary teacher-forced probe. Link the Direct engine
// without the regular sampler object. No production source is modified.
#include "sf_engine.hpp"
#include "sf_tokenizer.hpp"
#include "gumbel_sampler.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
void check(bool ok, const char* text) {
    if (!ok) {
        std::fprintf(stderr, "round4_kl: %s\n", text);
        std::exit(2);
    }
}
constexpr int vocab = sf::kQwen4VocabSize;
using Row = std::vector<float>;
int argmax(const Row& row) {
    return static_cast<int>(std::max_element(row.begin(), row.end()) - row.begin());
}
struct Run {
    bool record = false;
    std::FILE* fp = nullptr;
    Row reference = Row(vocab);
    Row candidate = Row(vocab);
    std::vector<int32_t> forced;
    std::string label;
} run;
}

// Exact full-logit comparison at every shared prefix. Use FP64 log-sum-exp
// with max subtraction, then force the reference greedy ID on every branch.
void sf::launch_coupled_gumbel_sample(float* logits, int M, int N, const DeviceRowSampleParams*,
    const int32_t*, const int32_t*, bool penalty, bool want_lp, int32_t* tokens,
    DeviceRowLogprobOut* lp, cudaStream_t stream) {
    check(M == 1 && N == vocab && !penalty && !want_lp && !lp, "unexpected sampler shape");
    Row& q = run.candidate;
    Row& p = run.reference;
    check(cudaMemcpyAsync(q.data(), logits, N * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
          cudaStreamSynchronize(stream) == cudaSuccess, "logit copy failed");
    for (float x : q) check(std::isfinite(x), "nonfinite target logit");
    const int32_t pred = argmax(q);
    int32_t teacher = pred;
    if (run.record) {
        check(std::fwrite(q.data(), sizeof(float), N, run.fp) == size_t(N), "reference write");
    } else {
        check(std::fread(p.data(), sizeof(float), N, run.fp) == size_t(N), "reference read");
        teacher = argmax(p);
        const double a = p[teacher], b = q[pred];
        double sp = 0, sq = 0, diff = 0;
        for (int v = 0; v < N; ++v) {
            const double lp = p[v] - a, lq = q[v] - b;
            const double u = std::exp(lp);
            sp += u;
            sq += std::exp(lq);
            diff += u * (lp - lq);
        }
        const double kl = diff / sp + std::log(sq / sp);
        check(std::isfinite(kl) && kl >= -1e-10, "invalid KL divergence");
        std::printf("KLD %s %zu %d %d %.17g %d\n", run.label.c_str(), run.forced.size(),
                    teacher, pred, std::max(0., kl), int(std::memcmp(q.data(), p.data(), N * sizeof(float)) == 0));
    }
    run.forced.push_back(teacher);
    check(cudaMemcpyAsync(tokens, &teacher, sizeof(teacher), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
          cudaStreamSynchronize(stream) == cudaSuccess, "teacher token copy failed");
}

int main(int argc, char** argv) {
    check(argc >= 6 && argc % 2 == 0, "usage: probe record|compare reference.bin steps name prompt ...");
    run.record = std::string(argv[1]) == "record";
    const int steps = std::stoi(argv[3]);
    run.fp = std::fopen(argv[2], run.record ? "wb" : "rb");
    check(run.fp && steps > 0, "reference path or step count");
    sf::EngineConfig cfg;
    cfg.model_path = std::getenv("SF_MODEL") ? std::getenv("SF_MODEL") : "";
    cfg.drafter = sf::DrafterMode::None;
    cfg.spec_tree_budget = cfg.spec_max_chain = 0;
    cfg.max_context = 8192;
    cfg.max_running = 1;
    cfg.enable_prefix_cache = cfg.warmup_graphs = cfg.verbose = false;
    sf::Tokenizer tok;
    sf::Engine engine;
    std::string err;
    if (!tok.load_from_pack(cfg.model_path, err) || !engine.load(cfg, &err)) check(false, err.c_str());
    for (int i = 4; i < argc; i += 2) {
        run.label = argv[i];
        run.forced.clear();
        sf::ChatMessage msg{};
        msg.role = "user";
        msg.content = argv[i+1];
        sf::ChatFormatOptions format{};
        format.add_generation_prompt = true;
        format.reasoning_effort = run.label == "reasoning" ? "high" : "none";
        sf::FormattedPrompt fp;
        sf::GenerateRequest req{};
        if (!sf::Qwen4ChatFormatter::format({msg}, {}, format, fp, err) ||
            !sf::Qwen4ChatFormatter::encode_formatted(tok, fp, req.prompt_tokens, err))
            check(false, err.c_str());
        req.max_new_tokens = steps + 1;
        req.ignore_eos = true;
        // Request the full logits path without any sampling truncation.
        // The local sampler above ignores randomness and chooses argmax.
        req.sampling.temperature = 1.0f;
        req.sampling.has_seed = true;
        req.sampling.seed = 7;
        auto result = engine.generate(req);
        check(result.ok, result.error_message.c_str());
        check(result.output_tokens == run.forced && result.output_tokens.size() == size_t(steps + 1) &&
              result.decode_steps == steps, "unexpected decode length or teacher tokens");
    }
    if (!run.record) check(std::fgetc(run.fp) == EOF, "unused reference data");
    check(std::fclose(run.fp) == 0, "close reference");
    engine.shutdown();
}
