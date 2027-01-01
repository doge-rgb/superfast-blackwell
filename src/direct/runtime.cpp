// Logical streams share a single ordered N1X queue. Host transfers, event
// recording and object retirement are visibility boundaries in this backend.
#include "queue.hpp"
namespace sf::gpu {
namespace {
thread_local cudaError_t last = cudaSuccess;
std::mutex mutex;
Queue &queue() {
    static Queue q;
    return q;
}
cudaError_t error(cudaError_t code) {
    last = code;
    return code;
}
template <class Fn> cudaError_t invoke(Fn fn) noexcept {
    try {
        std::lock_guard lock(mutex);
        fn(queue());
        return cudaSuccess;
    } catch (cudaError_t code) {
        return error(code);
    } catch (const std::bad_alloc &) {
        return error(cudaErrorMemoryAllocation);
    } catch (...) {
        return error(cudaErrorUnknown);
    }
}
void require(bool ok) {
    if (!ok)
        throw cudaErrorInvalidValue;
}
void *cpu(Queue &q, const void *ptr, size_t size) {
    auto *mem = q.find(u64(ptr), size);
    if (!mem) {
        // ATS from read-only pack mappings, outside the reserved GPU heap.
        require(q.ats(u64(ptr), size));
        return const_cast<void *>(ptr);
    }
    return mem->at(u64(ptr) - mem->va);
}
void copy_job(Queue &q, Stream *s, void *dst, size_t dp, const void *src, size_t sp, size_t bytes, size_t rows,
              unsigned value) {
    // Device ABI is six u64 words followed by one u32.
    u64 args[] = {u64(dst), u64(src), dp, sp, bytes, rows, value};
    dim3 grid(std::min<size_t>(2048, 1 + (bytes - 1) / 4096), std::min<size_t>(65535, rows));
    q.enqueue(s, {q.copy, grid, dim3(256), 0, false}, args);
}
} // namespace
cudaError_t cudaGetLastError() {
    return std::exchange(last, cudaSuccess);
}
cudaError_t cudaPeekAtLastError() {
    return last;
}
const char *cudaGetErrorString(cudaError_t code) {
    switch (code) {
    case cudaSuccess:
        return "success";
    case cudaErrorInvalidValue:
        return "invalid parameter";
    case cudaErrorMemoryAllocation:
        return "N1X memory allocation failed";
    case cudaErrorIllegalState:
        return "invalid capture state";
    case cudaErrorLaunchFailure:
        return "N1X queue or launch failed";
    case cudaErrorLaunchTimeout:
        return "N1X queue timeout";
    case cudaErrorNotSupported:
        return "unsupported direct operation";
    default:
        return "unknown direct error";
    }
}
cudaError_t cudaGetDevice(int *p) {
    if (!p)
        return error(cudaErrorInvalidValue);
    return invoke([&](Queue &) { *p = 0; });
}
cudaError_t cudaSetDevice(int dev) {
    if (dev)
        return error(cudaErrorInvalidValue);
    return invoke([](Queue &) {});
}
cudaError_t cudaDeviceGetAttribute(int *p, cudaDeviceAttr attr, int dev) {
    return invoke([&](Queue &) {
        require(p && !dev && (attr == cudaDevAttrIntegrated || attr == cudaDevAttrPageableMemoryAccess));
        *p = 1;
    });
}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int dev) {
    return invoke([&](Queue &) {
        require(p && !dev);
        *p = {"NVIDIA RTX Spark N1X (Direct)", 12, 1, 48, 24 * 1024 * 1024};
    });
}
cudaError_t cudaDeviceGetStreamPriorityRange(int *low, int *high) {
    if (low)
        *low = 0;
    if (high)
        *high = 0;
    return cudaSuccess;
}
cudaError_t cudaMemGetInfo(size_t *avail, size_t *total) {
    if (!avail || !total)
        return error(cudaErrorInvalidValue);
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f)
        return error(cudaErrorUnknown);
    char buf[128];
    unsigned long a = 0, t = 0;
    while (fgets(buf, sizeof(buf), f)) {
        if (sscanf(buf, "MemAvailable: %lu", &a) == 1)
            break;
        (void)sscanf(buf, "MemTotal: %lu", &t);
    }
    fclose(f);
    if (!a || !t)
        return error(cudaErrorUnknown);
    *avail = 1024 * a;
    *total = 1024 * t;
    return cudaSuccess;
}
cudaError_t cudaMalloc(void **p, size_t n) {
    if (!p)
        return error(cudaErrorInvalidValue);
    *p = nullptr;
    return invoke([&](Queue &q) { *p = (void *)q.allocate(n, Kind::Sys).va; });
}
cudaError_t cudaHostAlloc(void **p, size_t n, unsigned flags) {
    if (!p)
        return error(cudaErrorInvalidValue);
    *p = nullptr;
    return invoke([&](Queue &q) {
        require(!(flags & ~7u));
        *p = q.allocate(n, Kind::Pin).cpu;
    });
}
cudaError_t cudaHostRegister(void *p, size_t n, unsigned) {
    return invoke([&](Queue &q) {
        require(p && n && !(u64(p) % 4096) && !(n % 4096) && !q.host(p));
        q.allocate(n, Kind::Borrowed, 0, p);
    });
}
cudaError_t cudaHostGetDevicePointer(void **out, void *p, unsigned flags) {
    return invoke([&](Queue &q) {
        auto m = q.host(p);
        require(out && m && !flags);
        *out = (void *)(m->va + (u64(p) - u64(m->cpu)));
    });
}
void *upload_mapping(void *ptr, size_t size) {
    void *result = nullptr;
    invoke([&](Queue &q) {
        q.flush();
        auto m = q.find(u64(ptr), size);
        require(m && m->va == u64(ptr) && m->kind == Kind::Sys && !m->last_seqno);
        if (!m->cpu)
            m->cpu = q.mapcpu(m->handle, m->span, false);
        result = m->cpu;
    });
    return result;
}
cudaError_t finish_upload(void *ptr) {
    return invoke([&](Queue &q) {
        auto *m = q.find(u64(ptr));
        require(m && m->va == u64(ptr) && m->kind == Kind::Sys && m->cpu);
        asm volatile("dsb sy" ::: "memory");
        if (m->size >= 65536) {
            if (munmap(m->cpu, m->span))
                die("weight alias");
            m->cpu = nullptr;
        }
    });
}
cudaError_t file_mapping(void *base, size_t bytes, bool add) {
    return invoke([&](Queue &q) {
        require(base && bytes && u64(base) <= UINT64_MAX - bytes);
        if (add)
            require(q.readonly.emplace(u64(base), bytes).second);
        else {
            q.flush();
            require(q.readonly.erase(u64(base)) == 1);
        }
    });
}
static cudaError_t retire(void *ptr, Kind kind) {
    if (!ptr)
        return cudaSuccess;
    return invoke([&](Queue &q) {
        auto m = kind == Kind::Sys ? q.find(u64(ptr)) : q.host(ptr);
        require(m && m->kind == kind && m->va >= Device::heap &&
                (kind == Kind::Sys ? m->va == u64(ptr) : m->cpu == ptr));
        q.flush();
        require(q.ticket <= q.completed());
        q.release(m->va);
    });
}
cudaError_t cudaFree(void *p) {
    return retire(p, Kind::Sys);
}
cudaError_t cudaHostUnregister(void *p) {
    return retire(p, Kind::Borrowed);
}
cudaError_t cudaFreeHost(void *p) {
    return retire(p, Kind::Pin);
}
cudaError_t cudaMemcpy2DAsync(void *dst, size_t dp, const void *src, size_t sp, size_t n, size_t rows,
                              cudaMemcpyKind kind, Stream *s) {
    if (!n || !rows)
        return cudaSuccess;
    return invoke([&](Queue &q) {
        require(dst && src && n <= dp && n <= sp && (rows - 1) <= (SIZE_MAX - n) / std::max(dp, sp));
        require(kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyDeviceToHost ||
                kind == cudaMemcpyHostToDevice);
        auto writable = [&](u64 va, size_t len) {
            auto m = q.find(va, len);
            return m && va >= Device::heap &&
                   (m->kind == Kind::Sys || m->kind == Kind::Pin || m->kind == Kind::Borrowed);
        };
        if (kind != cudaMemcpyDeviceToHost)
            require(writable(u64(dst), dp * (rows - 1) + n));
        if (kind != cudaMemcpyHostToDevice)
            require(writable(u64(src), sp * (rows - 1) + n) || q.ats(u64(src), sp * (rows - 1) + n));
        if (kind == cudaMemcpyDeviceToDevice) {
            copy_job(q, s, dst, dp, src, sp, n, rows, 0);
            return;
        }
        // Host source addresses can point into short-lived vectors. Drain and
        // perform these UMA transfers immediately, preserving host lifetimes.
        auto &st = q.stream(s);
        if (st.capture) {
            st.invalid = true;
            throw cudaErrorNotSupported;
        }
        q.flush();
        const bool h2d = kind == cudaMemcpyHostToDevice;
        auto addr = h2d ? u64(dst) : u64(src);
        auto *m = q.find(addr, (h2d ? dp : sp) * (rows - 1) + n);
        if (m && !m->cpu) {
            // Full queue completion before staging reuse, including pitched
            // transfers into pageable host rows borrowed for this call.
            constexpr u64 chunk = 8 * MiB;
            constexpr u64 stage = Device::endVA;
            if (!q.find(stage))
                q.allocate(chunk, Kind::Pin, stage);
            for (size_t r = 0; r < rows; r++) {
                for (size_t offset = 0; offset < n; offset += chunk) {
                    auto len = std::min(n - offset, chunk);
                    auto *a = (const unsigned char *)src + sp * r + offset;
                    auto *b = (unsigned char *)dst + dp * r + offset;
                    if (h2d)
                        memcpy((void *)stage, a, len);
                    copy_job(q, s, h2d ? b : (void *)stage, len, h2d ? (void *)stage : a, len, len, 1, 0);
                    q.flush();
                    if (!h2d)
                        memcpy(b, (void *)stage, len);
                }
            }
            m->last_seqno = q.ticket;
            return;
        }
        auto *d = (unsigned char *)(kind == cudaMemcpyHostToDevice ? cpu(q, dst, dp * (rows - 1) + n) : dst);
        auto *a =
            (const unsigned char *)(kind == cudaMemcpyDeviceToHost ? cpu(q, src, sp * (rows - 1) + n) : src);
        for (size_t i = 0; i < rows; i++)
            memcpy(d + i * dp, a + i * sp, n);
    });
}
cudaError_t cudaMemcpyAsync(void *d, const void *a, size_t n, cudaMemcpyKind k, Stream *s) {
    return cudaMemcpy2DAsync(d, n, a, n, n, 1, k, s);
}
cudaError_t cudaMemcpy(void *d, const void *a, size_t n, cudaMemcpyKind k) {
    auto e = cudaMemcpyAsync(d, a, n, k);
    return e == cudaSuccess && k == cudaMemcpyDeviceToDevice ? cudaDeviceSynchronize() : e;
}
cudaError_t cudaMemsetAsync(void *p, int v, size_t n, Stream *s) {
    if (!n)
        return cudaSuccess;
    return invoke([&](Queue &q) {
        auto m = q.find(u64(p), n);
        require(m && m->va >= Device::heap &&
                (m->kind == Kind::Sys || m->kind == Kind::Pin || m->kind == Kind::Borrowed));
        copy_job(q, s, p, n, nullptr, 0, n, 1, v);
    });
}
cudaError_t cudaMemset(void *p, int v, size_t n) {
    auto e = cudaMemsetAsync(p, v, n);
    return e == cudaSuccess ? cudaDeviceSynchronize() : e;
}
cudaError_t cudaStreamCreateWithPriority(Stream **out, unsigned flags, int) {
    return invoke([&](Queue &) {
        require(out && flags <= 1);
        *out = new Stream;
    });
}
cudaError_t cudaStreamDestroy(Stream *s) {
    return invoke([&](Queue &q) {
        std::unique_ptr<Stream> owner(s);
        q.flush();
    });
}
cudaError_t cudaStreamSynchronize(Stream *s) {
    return invoke([&](Queue &q) {
        if (q.stream(s).capture)
            throw cudaErrorIllegalState;
        q.flush();
    });
}
cudaError_t kick(std::uint64_t *out) {
    return invoke([&](Queue &q) {
        auto target = q.kick();
        if (out)
            *out = target;
    });
}
cudaError_t wait_ticket(std::uint64_t target) {
    return invoke([&](Queue &q) {
        if (target > q.ticket)
            q.kick();
        q.wait(target);
    });
}
cudaError_t launch_commit(GraphExec *x, bool defer, std::uint64_t *out) {
    return invoke([&](Queue &q) {
        require(x && out);
        q.kick();
        if (defer && !q.immediate) {
            q.deferred = x;
            q.deferred_fork = nullptr;
            *out = q.ticket + 1;
        } else {
            q.replay(*x);
            *out = q.ticket;
        }
    });
}
cudaError_t launch_commit_fork(GraphExec *prereq, GraphExec *async_branch, std::uint64_t *out) {
    return invoke([&](Queue &q) {
        require(prereq && async_branch && out);
        q.kick();
        if (!q.immediate) {
            q.deferred = prereq;
            q.deferred_fork = async_branch;
            *out = q.ticket + 1;
        } else {
            q.replay(*prereq);
            q.replay(*async_branch);
            *out = q.ticket;
        }
    });
}
cudaError_t launch_draft(GraphExec *draft) {
    return invoke([&](Queue &q) {
        require(draft);
        q.replay(*draft, true);
    });
}
cudaError_t cudaDeviceSynchronize() {
    return invoke([](Queue &q) { q.flush(); });
}
cudaError_t cudaEventCreateWithFlags(Event **out, unsigned flags) {
    return invoke([&](Queue &) {
        require(out);
        *out = new Event{!(flags & cudaEventDisableTiming)};
    });
}
cudaError_t cudaEventDestroy(Event *e) {
    delete e;
    return cudaSuccess;
}
cudaError_t cudaEventRecord(Event *e, Stream *) {
    return invoke([&](Queue &q) {
        require(e);
        e->ticket = q.kick();
        if (e->timing)
            q.wait(e->ticket);
        e->time = Clock::now();
    });
}
cudaError_t cudaEventSynchronize(Event *e) {
    return invoke([&](Queue &q) {
        require(e);
        q.wait(e->ticket);
    });
}
cudaError_t cudaEventElapsedTime(float *ms, Event *a, Event *b) {
    return invoke([&](Queue &) {
        require(ms && a && b && a->timing && b->timing && a->ticket && b->ticket);
        *ms = std::chrono::duration<float, std::milli>(b->time - a->time).count();
    });
}
cudaError_t cudaStreamBeginCapture(Stream *s, cudaStreamCaptureMode) {
    return invoke([&](Queue &q) {
        auto &st = q.stream(s);
        if (st.capture)
            throw cudaErrorIllegalState;
        q.kick();
        st.capture = std::make_unique<Graph>();
        st.invalid = false;
    });
}
cudaError_t cudaStreamEndCapture(Stream *s, Graph **g) {
    return invoke([&](Queue &q) {
        auto &st = q.stream(s);
        require(g);
        *g = nullptr;
        auto owned = std::move(st.capture);
        if (!owned || std::exchange(st.invalid, false))
            throw cudaErrorIllegalState;
        *g = owned.release();
    });
}
cudaError_t cudaStreamGetCaptureInfo(Stream *s, cudaStreamCaptureStatus *state, unsigned long long *id,
                                     Graph **graph, GraphNode *const **deps, const void **edge, size_t *count) {
    return invoke([&](Queue &q) {
        auto &st = q.stream(s);
        auto g = st.capture.get();
        require(state);
        *state = !g           ? cudaStreamCaptureStatusNone
                 : st.invalid ? cudaStreamCaptureStatusInvalidated
                              : cudaStreamCaptureStatusActive;
        if (id)
            *id = u64(g);
        if (graph)
            *graph = g;
        if (deps)
            *deps = g ? g->tails.data() : nullptr;
        if (edge)
            *edge = nullptr;
        if (count)
            *count = g ? g->tails.size() : 0;
    });
}
cudaError_t cudaStreamIsCapturing(Stream *s, cudaStreamCaptureStatus *state) {
    return cudaStreamGetCaptureInfo(s, state, nullptr, nullptr, nullptr, nullptr, nullptr);
}
cudaError_t cudaStreamUpdateCaptureDependencies(Stream *s, GraphNode *const *deps, const void *, size_t n,
                                                unsigned flags) {
    return invoke([&](Queue &q) {
        auto &st = q.stream(s);
        auto g = st.capture.get();
        if (!g || st.invalid)
            throw cudaErrorIllegalState;
        st.invalid = true;
        require((deps || !n) && flags <= 1);
        std::vector<GraphNode *> next;
        if (flags == cudaStreamAddCaptureDependencies)
            next = g->tails;
        for (size_t i = 0; i < n; i++) {
            auto d = deps[i];
            require(d && d->ordinal < g->nodes.size() && &g->nodes[d->ordinal] == d);
            if (std::find(next.begin(), next.end(), d) == next.end())
                next.push_back(d);
        }
        g->tails.swap(next);
        st.invalid = false;
    });
}
cudaError_t cudaGraphInstantiateWithFlags(GraphExec **out, Graph *g, unsigned long long flags) {
    return invoke([&](Queue &q) {
        require(g && out && !flags);
        *out = nullptr;
        auto exec = std::make_unique<GraphExec>();
        q.build(*exec, *g);
        *out = exec.release();
    });
}
cudaError_t cudaGraphDestroy(Graph *g) {
    delete g;
    return cudaSuccess;
}
cudaError_t cudaGraphExecDestroy(GraphExec *x) {
    if (!x)
        return cudaSuccess;
    return invoke([&](Queue &q) {
        std::unique_ptr<GraphExec> owner(x);
        q.flush();
        q.release_exec(*x);
    });
}
cudaError_t cudaGraphUpload(GraphExec *x, Stream *) {
    return x ? cudaSuccess : error(cudaErrorInvalidValue);
}
cudaError_t cudaGraphLaunch(GraphExec *x, Stream *s) {
    return invoke([&](Queue &q) {
        require(x && !q.stream(s).capture);
        q.replay(*x);
    });
}
cudaError_t launch(unsigned index, dim3 g, dim3 b, size_t dyn, Stream *s, bool pdl, const void *args,
                   size_t bytes) {
    return invoke([&](Queue &q) {
        require(index < direct::kernel_count && dyn <= 100 * 1024);
        auto &k = direct::kernels[index];
        require(bytes == k.arg_size && (!bytes || args));
        q.enqueue(s, {&k, g, b, unsigned(dyn), pdl}, args);
    });
}
} // namespace sf::gpu
