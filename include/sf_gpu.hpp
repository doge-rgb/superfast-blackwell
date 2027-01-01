#pragma once
#ifndef SF_DIRECT
#include <cuda_runtime.h>
#else
// The direct backend shares only the host-side call signatures. No toolkit
// types, runtime registration stubs or device code enter these translation units.
#include <cstddef>
#include <cstdint>
#include <type_traits>
namespace sf::gpu {
struct Stream;
struct Graph;
struct GraphExec;
struct GraphNode;
struct Event;
using cudaStream_t = Stream*;
using cudaGraph_t = Graph*;
using cudaGraphExec_t = GraphExec*;
using cudaGraphNode_t = GraphNode*;
using cudaEvent_t = Event*;
struct dim3 {
    unsigned x,y,z;
    constexpr dim3(unsigned a=1, unsigned b=1, unsigned c=1) : x(a),y(b),z(c) {}
};
struct alignas(8) uint2 { unsigned x,y; };
struct alignas(16) uint4 { unsigned x,y,z,w; };
struct alignas(8) float2 { float x,y; };
struct alignas(16) float4 { float x,y,z,w; };
constexpr float2 make_float2(float x,float y) { return {x,y}; }
constexpr float4 make_float4(float x,float y,float z,float w) { return {x,y,z,w}; }
static_assert(sizeof(dim3)==12 && alignof(dim3)==4);
static_assert(sizeof(uint2)==8 && sizeof(uint4)==16 && sizeof(float2)==8 && sizeof(float4)==16);
enum cudaError_t {
    cudaSuccess=0, cudaErrorInvalidValue, cudaErrorMemoryAllocation,
    cudaErrorIllegalState, cudaErrorUnknown, cudaErrorLaunchFailure,
    cudaErrorNotSupported, cudaErrorLaunchTimeout
};
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum cudaDeviceAttr { cudaDevAttrIntegrated, cudaDevAttrPageableMemoryAccess };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive, cudaStreamCaptureStatusInvalidated };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeRelaxed, cudaStreamCaptureModeThreadLocal };
enum : unsigned {
    cudaHostAllocDefault=0, cudaHostAllocPortable=1, cudaHostAllocMapped=2,
    cudaHostAllocWriteCombined=4, cudaHostRegisterMapped=2, cudaStreamNonBlocking=1,
    cudaEventDisableTiming=2, cudaStreamSetCaptureDependencies=1, cudaStreamAddCaptureDependencies=0
};
struct cudaDeviceProp { char name[256]; int major, minor, multiProcessorCount, l2CacheSize; };
// Pack-only direct operations. CPU aliases are valid until finish_upload.
void* upload_mapping(void*, size_t);
cudaError_t finish_upload(void*);
cudaError_t file_mapping(void*, size_t, bool add);
cudaError_t cudaGetDevice(int*);
cudaError_t cudaSetDevice(int);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);
cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
cudaError_t cudaDeviceGetStreamPriorityRange(int*, int*);
cudaError_t cudaDeviceSynchronize();
cudaError_t kick(std::uint64_t* ticket = nullptr);
cudaError_t wait_ticket(std::uint64_t ticket);
cudaError_t launch_commit(GraphExec*, bool defer, std::uint64_t* ticket);
cudaError_t launch_commit_fork(GraphExec* prereq, GraphExec* async_branch, std::uint64_t* ticket);
cudaError_t launch_draft(GraphExec* draft);
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaMemGetInfo(size_t*, size_t*);
cudaError_t cudaMalloc(void**, size_t);
cudaError_t cudaFree(void*);
cudaError_t cudaHostAlloc(void**, size_t, unsigned);
cudaError_t cudaFreeHost(void*);
cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned);
cudaError_t cudaHostRegister(void*, size_t, unsigned);
cudaError_t cudaHostUnregister(void*);
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t = nullptr);
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t = nullptr);
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t = nullptr);
cudaError_t cudaMemset(void*, int, size_t);
cudaError_t cudaStreamCreateWithPriority(cudaStream_t*, unsigned, int);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);
cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode);
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*);
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);
cudaError_t cudaStreamGetCaptureInfo(cudaStream_t, cudaStreamCaptureStatus*, unsigned long long*, cudaGraph_t*, const cudaGraphNode_t**, const void**, size_t*);
cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t, const cudaGraphNode_t*, const void*, size_t, unsigned);
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
cudaError_t cudaGraphUpload(cudaGraphExec_t, cudaStream_t);
cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
cudaError_t cudaGraphDestroy(cudaGraph_t);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t);
cudaError_t launch(unsigned index, dim3 grid, dim3 block, size_t smem,
                   cudaStream_t stream, bool pdl, const void* packed, size_t bytes);
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { return cudaEventCreateWithFlags(e,0); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned flags) {
    return cudaStreamCreateWithPriority(s,flags,0);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long flags) {
    return cudaGraphInstantiateWithFlags(e,g,flags);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, std::nullptr_t, std::nullptr_t, size_t) {
    return cudaGraphInstantiateWithFlags(e,g,0);
}
template<class T>
inline cudaError_t cudaMalloc(T** p, size_t n) {
    void* out = nullptr;
    auto rc = cudaMalloc(p ? &out : nullptr,n);
    if (p) *p = static_cast<T*>(out);
    return rc;
}
template<class T>
inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned f) {
    void* out = nullptr;
    auto rc = cudaHostAlloc(p ? &out : nullptr,n,f);
    if (p) *p = static_cast<T*>(out);
    return rc;
}
template<class T>
inline cudaError_t cudaHostGetDevicePointer(T** p, void* host, unsigned f) {
    void* out = nullptr;
    auto rc = cudaHostGetDevicePointer(p ? &out : nullptr,host,f);
    if (p) *p = static_cast<T*>(out);
    return rc;
}
} // namespace sf::gpu

using sf::gpu::dim3;
using sf::gpu::uint2;
using sf::gpu::uint4;
using sf::gpu::float2;
using sf::gpu::float4;
using sf::gpu::make_float2;
using sf::gpu::make_float4;
using sf::gpu::cudaDevAttrIntegrated;
using sf::gpu::cudaDevAttrPageableMemoryAccess;
using sf::gpu::cudaDeviceAttr;
using sf::gpu::cudaDeviceGetAttribute;
using sf::gpu::cudaDeviceGetStreamPriorityRange;
using sf::gpu::cudaDeviceProp;
using sf::gpu::cudaDeviceSynchronize;
using sf::gpu::cudaErrorIllegalState;
using sf::gpu::cudaErrorInvalidValue;
using sf::gpu::cudaErrorLaunchFailure;
using sf::gpu::cudaErrorLaunchTimeout;
using sf::gpu::cudaErrorMemoryAllocation;
using sf::gpu::cudaErrorNotSupported;
using sf::gpu::cudaErrorUnknown;
using sf::gpu::cudaError_t;
using sf::gpu::cudaEventCreate;
using sf::gpu::cudaEventCreateWithFlags;
using sf::gpu::cudaEventDestroy;
using sf::gpu::cudaEventDisableTiming;
using sf::gpu::cudaEventElapsedTime;
using sf::gpu::cudaEventRecord;
using sf::gpu::cudaEventSynchronize;
using sf::gpu::cudaEvent_t;
using sf::gpu::cudaFree;
using sf::gpu::cudaFreeHost;
using sf::gpu::cudaGetDevice;
using sf::gpu::cudaGetDeviceProperties;
using sf::gpu::cudaGetErrorString;
using sf::gpu::cudaGetLastError;
using sf::gpu::cudaGraphDestroy;
using sf::gpu::cudaGraphExecDestroy;
using sf::gpu::cudaGraphExec_t;
using sf::gpu::cudaGraphInstantiate;
using sf::gpu::cudaGraphInstantiateWithFlags;
using sf::gpu::cudaGraphLaunch;
using sf::gpu::cudaGraphNode_t;
using sf::gpu::cudaGraphUpload;
using sf::gpu::cudaGraph_t;
using sf::gpu::cudaHostAlloc;
using sf::gpu::cudaHostAllocDefault;
using sf::gpu::cudaHostAllocMapped;
using sf::gpu::cudaHostAllocPortable;
using sf::gpu::cudaHostAllocWriteCombined;
using sf::gpu::cudaHostGetDevicePointer;
using sf::gpu::cudaHostRegister;
using sf::gpu::cudaHostRegisterMapped;
using sf::gpu::cudaHostUnregister;
using sf::gpu::cudaMalloc;
using sf::gpu::cudaMemGetInfo;
using sf::gpu::cudaMemcpy;
using sf::gpu::cudaMemcpy2DAsync;
using sf::gpu::cudaMemcpyAsync;
using sf::gpu::cudaMemcpyDeviceToDevice;
using sf::gpu::cudaMemcpyDeviceToHost;
using sf::gpu::cudaMemcpyHostToDevice;
using sf::gpu::cudaMemcpyKind;
using sf::gpu::cudaMemset;
using sf::gpu::cudaMemsetAsync;
using sf::gpu::cudaPeekAtLastError;
using sf::gpu::cudaSetDevice;
using sf::gpu::cudaStreamAddCaptureDependencies;
using sf::gpu::cudaStreamBeginCapture;
using sf::gpu::cudaStreamCaptureMode;
using sf::gpu::cudaStreamCaptureModeGlobal;
using sf::gpu::cudaStreamCaptureModeRelaxed;
using sf::gpu::cudaStreamCaptureModeThreadLocal;
using sf::gpu::cudaStreamCaptureStatus;
using sf::gpu::cudaStreamCaptureStatusActive;
using sf::gpu::cudaStreamCaptureStatusInvalidated;
using sf::gpu::cudaStreamCaptureStatusNone;
using sf::gpu::cudaStreamCreateWithFlags;
using sf::gpu::cudaStreamCreateWithPriority;
using sf::gpu::cudaStreamDestroy;
using sf::gpu::cudaStreamEndCapture;
using sf::gpu::cudaStreamGetCaptureInfo;
using sf::gpu::cudaStreamIsCapturing;
using sf::gpu::cudaStreamNonBlocking;
using sf::gpu::cudaStreamSetCaptureDependencies;
using sf::gpu::cudaStreamSynchronize;
using sf::gpu::cudaStreamUpdateCaptureDependencies;
using sf::gpu::cudaStream_t;
using sf::gpu::cudaSuccess;
#endif
