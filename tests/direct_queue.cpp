// Device regression for the Direct ABI. Run via make check-direct.
#include "sf_gpu.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>

using namespace sf::gpu;

static cudaGraphNode_t tail(cudaStream_t stream) {
    cudaStreamCaptureStatus status{};
    const cudaGraphNode_t *deps = nullptr;
    size_t count = 0;
    assert(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, nullptr, &count) == cudaSuccess);
    assert(status == cudaStreamCaptureStatusActive && count == 1);
    return *deps;
}

int main() {
    cudaStream_t stream{};
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    auto *host = static_cast<unsigned char *>(
        mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    assert(host != MAP_FAILED);
    assert(cudaHostRegister(host, 4096, cudaHostRegisterMapped) == cudaSuccess);
    void *alias{};
    assert(cudaHostGetDevicePointer(&alias, host + 7, 0) == cudaSuccess);
    assert(alias != host + 7);

    unsigned char *tensor = nullptr;
    assert(cudaMalloc(&tensor, 65536) == cudaSuccess);
    assert(cudaMemsetAsync(tensor + 1, 0, 65536, stream) == cudaErrorInvalidValue);
    assert(cudaGetLastError() == cudaErrorInvalidValue);

    // Exercise unaligned offsets, row padding, mapped outputs and a pitched
    // staging transfer with a GPU-cached tensor inaccessible to CPU loads.
    std::array<unsigned char, 17 * 53> input{};
    std::array<unsigned char, 17 * 49> output{};
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<unsigned char>(i * 17);
    memset(host, 0x8a, 4096);
    assert(cudaMemcpy2DAsync(tensor + 3, 59, input.data(), 53, 39, 17, cudaMemcpyHostToDevice, stream) ==
           cudaSuccess);
    assert(cudaMemcpy2DAsync(alias, 47, tensor + 3, 59, 39, 17, cudaMemcpyDeviceToDevice, stream) ==
           cudaSuccess);
    assert(cudaMemcpy2DAsync(output.data(), 49, tensor + 3, 59, 39, 17, cudaMemcpyDeviceToHost, stream) ==
           cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);
    for (size_t i = 0; i < 17; ++i) {
        assert(memcmp(input.data() + i * 53, host + 7 + i * 47, 39) == 0);
        assert(memcmp(input.data() + i * 53, output.data() + i * 49, 39) == 0);
        assert(host[6 + i * 47] == 0x8a && host[46 + i * 47] == 0x8a);
    }

    // Both branches write separate ranges of the final copy's source.
    assert(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    assert(cudaMemsetAsync(tensor, 0, 512, stream) == cudaSuccess);
    auto root = tail(stream);
    assert(cudaMemsetAsync(tensor, 0x5e, 256, stream) == cudaSuccess);
    auto left = tail(stream);
    assert(cudaStreamUpdateCaptureDependencies(stream, &root, nullptr, 1, cudaStreamSetCaptureDependencies) ==
           cudaSuccess);
    assert(cudaMemsetAsync(tensor + 256, 0x6c, 256, stream) == cudaSuccess);
    assert(cudaStreamUpdateCaptureDependencies(stream, &left, nullptr, 1, cudaStreamAddCaptureDependencies) ==
           cudaSuccess);
    assert(cudaMemcpyAsync(alias, tensor, 512, cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
    cudaGraph_t graph{};
    cudaGraphExec_t tape{};
    assert(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
    assert(cudaGraphInstantiate(&tape, graph, 0) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    for (int i = 0; i < 2050; ++i) {
        memset(host + 7, 0, 512);
        assert(cudaGraphLaunch(tape, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
        for (unsigned j = 0; j < 512; ++j)
            assert(host[7 + j] == (j < 256 ? 0x5e : 0x6c));
    }
    // Leave a complete eager pass outstanding. Reusing a stale argument
    // buffer would either write to a previous offset or repeat its byte.
    std::array<unsigned char, 2049> eager{};
    for (int n : {255, 256, 257, 1024, 1025, 1536, 2048, 2049}) {
        for (int i = 0; i < n; ++i)
            assert(cudaMemsetAsync(tensor + i, i * 17 + n + (i >> 8), 1, stream) == cudaSuccess);
        assert(cudaMemcpyAsync(eager.data(), tensor, n, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
        for (int i = 0; i < n; ++i)
            assert(eager[i] == static_cast<unsigned char>(i * 17 + n + (i >> 8)));
    }
    // Independent roots must wait on their predecessor, including when
    // the producer and consumer live in different scratch banks.
    uint64_t prev = 0;
    for (int i = 0; i < 2049; ++i) {
        assert(cudaMemsetAsync(tensor, i, 512, stream) == cudaSuccess);
        uint64_t ready = 0;
        assert(kick(&ready) == cudaSuccess && ready > prev);
        assert(cudaMemcpyAsync(alias, tensor, 512, cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
        assert(kick(&prev) == cudaSuccess && prev > ready);
        if ((i % 41) == 0 || i == 2048) {
            assert(wait_ticket(prev) == cudaSuccess);
            for (int j = 0; j < 512; ++j)
                assert(host[7 + j] == (i & 255));
        }
    }
    assert(cudaGraphExecDestroy(tape) == cudaSuccess);
    assert(cudaFree(tensor) == cudaSuccess);
    assert(cudaHostUnregister(host) == cudaSuccess);
    assert(munmap(host, 4096) == 0);
    assert(cudaStreamDestroy(stream) == cudaSuccess);
    puts("PASS Direct mapping, pitched copy, guards, DAG replay, two GPFIFO wraps");
}
