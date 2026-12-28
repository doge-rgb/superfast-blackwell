#pragma once
#include "sf_gpu.hpp"
#include <cstdlib>

namespace sf::kernels {

// Only opt isolated chains of kernel nodes into programmatic dependencies.
// Ordinary stream edges guard graph forks, joins, copies and host callbacks.
class PdlScope {
    inline static thread_local PdlScope* current_ = nullptr;
    PdlScope* previous_ = current_;
    cudaError_t error_ = cudaSuccess;
public:
    explicit PdlScope(bool capture) {
        static const bool disabled = std::getenv("SF_DISABLE_PDL") != nullptr;
        current_ = capture && !disabled ? this : nullptr;
    }
    PdlScope(const PdlScope&) = delete;
    PdlScope& operator=(const PdlScope&) = delete;
    ~PdlScope() { current_ = previous_; }
    static PdlScope* current() { return current_; }
    cudaError_t status() const { return error_; }
    void record(cudaError_t error) {
        if (error_ == cudaSuccess) error_ = error;
    }
};

template<class Kernel, class... Args>
inline void launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, Kernel kernel, Args... args) {
    auto* scope = PdlScope::current();
#ifdef SF_DIRECT
    const auto rc = kernel(grid, block, 0, stream, scope != nullptr, args...);
    if (scope) scope->record(rc);
#else
    if (!scope) {
        kernel<<<grid, block, 0, stream>>>(args...);
        return;
    }
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    scope->record(cudaLaunchKernelEx(&cfg, kernel, args...));
#endif
}

#ifndef SF_DIRECT
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

#endif
} // namespace sf::kernels
