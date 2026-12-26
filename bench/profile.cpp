// Optional CUDA 13 launch tracer. Linked only into bin/superfast-profile.
// Collect one event pair per kernel, drain after existing stream synchronizations.
#include <cuda_runtime.h>
#include <cxxabi.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "GPU profile error %s\n", cudaGetErrorString(status));
    std::abort();
}

struct Event {
    cudaEvent_t begin, end;
    cudaKernel_t kernel;
    dim3 grid;
    Event() { check(cudaEventCreate(&begin)); check(cudaEventCreate(&end)); }
};

struct Trace {
    std::vector<Event> events;
    std::unordered_map<cudaKernel_t, std::string> names;
    size_t count = 0, group = 0;

    const char* name(cudaKernel_t k) {
        auto [it, inserted] = names.try_emplace(k);
        if (inserted) {
            const char* symbol = nullptr;
            check(cudaFuncGetName(&symbol, k));
            char* s = abi::__cxa_demangle(symbol, nullptr, nullptr, nullptr);
            std::string name(s ? s : symbol);
            std::free(s);
            const std::string anon = "(anonymous namespace)::";
            auto pos = name.find(anon);
            if (pos != std::string::npos) name.erase(0, pos + anon.size());
            // Enum template arguments include parenthesized casts. Stop at
            // the first top-level parameter list, before any template types
            // in the arguments can be mistaken for the kernel's name.
            int depth = 0;
            for (size_t i = 0; i < name.size(); ++i) {
                if (name[i] == '<') ++depth;
                else if (name[i] == '>') --depth;
                else if (name[i] == '(' && depth == 0) {
                    name.resize(i);
                    break;
                }
            }
            auto ns = name.rfind("::", name.find('<'));
            it->second = ns == std::string::npos ? name : name.substr(ns + 2);
        }
        return it->second.c_str();
    }

    void drain() {
        if (!count) return;
        ++group;
        for (size_t i = 0; i < count; ++i) {
            const auto& e = events[i];
            float ms;
            check(cudaEventElapsedTime(&ms, e.begin, e.end));
            std::fprintf(stderr, "GPU\t%zu\t%.6f\t%u\t%u\t%u\t%s\n",
                         group, ms, e.grid.x, e.grid.y, e.grid.z, name(e.kernel));
        }
        count = 0;
    }

    ~Trace() {
        for (auto& e : events) {
            cudaEventDestroy(e.begin);
            cudaEventDestroy(e.end);
        }
    }
};
thread_local Trace trace;
} // namespace

extern "C" cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);

extern "C" cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t k, dim3 grid, dim3 block,
                                                void** args, size_t smem, cudaStream_t stream) {
    if (trace.count == trace.events.size()) trace.events.emplace_back();
    auto& e = trace.events[trace.count++];
    e.kernel = k;
    e.grid = grid;
    check(cudaEventRecord(e.begin, stream));
    auto status = __real___cudaLaunchKernel(k, grid, block, args, smem, stream);
    check(cudaEventRecord(e.end, stream));
    return status;
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    auto status = __real_cudaStreamSynchronize(stream);
    if (status == cudaSuccess) trace.drain();
    return status;
}
