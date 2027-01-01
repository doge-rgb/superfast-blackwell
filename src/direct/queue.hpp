#pragma once
#include "qmd.hpp"
#include <utility>

namespace sf::gpu {
using Clock = std::chrono::steady_clock;
struct Event {
    bool timing;
    u64 ticket = 0;
    Clock::time_point time{};
};
struct GraphNode {
    Launch launch;
    std::vector<unsigned char> args;
    std::vector<GraphNode *> parents;
    size_t ordinal, children = 0;
};
struct Graph {
    std::deque<GraphNode> nodes;
    std::vector<GraphNode *> tails;
    void append(Launch l, const void *p) {
        auto bytes = static_cast<const unsigned char *>(p);
        auto &n = nodes.emplace_back(GraphNode{l, {bytes, bytes + l.kernel->arg_size}, tails, nodes.size()});
        for (auto parent : tails)
            ++parent->children;
        tails.assign(1, &n);
    }
};
struct Stream {
    std::unique_ptr<Graph> capture;
    bool invalid = false;
};
struct GraphExec {
    u64 base = 0, tail = 0;
    size_t count = 0;
    const char *first = nullptr;
    u64 last = 0, last1 = 0;
    Qmd original{};
    bool linked = false;
    bool forked_sem = false;
    int pool_slab = -1, tail_slab = -1;
    u64 head() const { return count == 1 ? tail : base; }
};
struct QmdSlab {
    u64 va = 0;
    unsigned char *cpu = nullptr;
    u64 used = 0, cap = 0;
    size_t live = 0;
};
inline bool enabled(const char *name) {
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0");
}

// Single physical queue for all logical streams. A completed ticket covers
// every preceding request, including references embedded in by-value PODs.
struct Queue : Device {
    static constexpr u64 scratch = endVA + 8 * MiB;
    static constexpr unsigned stride = 2560;
    static constexpr unsigned max_batch = 256;
    static constexpr unsigned pb_slots = 64, batches = 4;
    static_assert(pb_slots < slots && pb_slots * 4096 + 0x2000 <= 2 * MiB);
    std::array<u64, batches> retired{};
    unsigned batch = 0;
    GraphExec *deferred = nullptr;
    GraphExec *deferred_fork = nullptr;
    const bool full_invalidate = enabled("SF_DIRECT_FULL_INVALIDATE");
    u64 image = 0, ticket = 0, ticket1 = 0;
    u64 *seq1 = nullptr;
    std::vector<QmdSlab> pool_slabs_, tail_slabs_;
    unsigned pending = 0;
    bool poisoned = false;
    const bool disable_pdl = enabled("SF_DISABLE_PDL");
    const bool trace = enabled("SF_DIRECT_TRACE");
    const bool immediate = enabled("SF_DIRECT_SYNC");
    Stream legacy;
    const char *first = nullptr;
    const direct::Kernel *copy = nullptr;
    Queue() {
        initialize();
        seq1 = reinterpret_cast<u64 *>(fork_sem_va);
        *seq1 = 0;
        allocate(batches * stride * max_batch, Kind::Pin, scratch);
        auto &code = allocate(round_up(direct::image_size, 2 * MiB), Kind::Cache);
        image = code.va;
        memcpy(code.cpu, direct::image, direct::image_size);
        copy = direct::lookup("sf_copy_bytes");
        if (!copy || copy->arg_size != 52)
            die("missing copy kernel");
        PB pb;
        setup(pb);
        pb.release(ticket + 1);
        wait(submit_async(pb, 0, "initialize"));
    }
    ~Queue() {
        if (!poisoned)
            try {
                flush();
            } catch (...) {
            }
    }
    u64 completed() const { return __atomic_load_n(seq, __ATOMIC_ACQUIRE); }
    u64 completed1() const { return __atomic_load_n(seq1, __ATOMIC_ACQUIRE); }
    void wait_sem(u64 *ptr, u64 target, u64 max_ticket) {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        if (target > max_ticket)
            throw cudaErrorIllegalState;
        if (__atomic_load_n(ptr, __ATOMIC_ACQUIRE) >= target)
            return;
        const auto start = Clock::now();
        for (u32 spins = 1; __atomic_load_n(ptr, __ATOMIC_ACQUIRE) < target; ++spins) {
            if ((spins & 8191u) != 0)
                continue;
            auto elapsed = Clock::now() - start;
            if (errors->status || elapsed > std::chrono::seconds(10)) {
                poisoned = true;
                fprintf(stderr, "[direct] failed seq=%lu completed=%lu status=%#x info=%#x submitted=%lu\n",
                        target, *ptr, errors->status, errors->info32, max_ticket);
                throw errors->status ? cudaErrorLaunchFailure : cudaErrorLaunchTimeout;
            }
            if (elapsed > std::chrono::milliseconds(2))
                std::this_thread::yield();
        }
    }
    void wait(u64 target) { wait_sem(seq, target, ticket); }
    void wait1(u64 target) { wait_sem(seq1, target, ticket1); }
    u64 submit_async(PB &p, size_t count, const char *label) {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        if (!p.n || p.n > 1024 || u64(p.base) >> 40)
            die("bad GP entry");
        const auto target = ++ticket;
        ring[cursor] = u64(p.base) | (u64(p.n) << 42);
        cursor = (cursor + 1) & (slots - 1);
        asm volatile("dsb sy" ::: "memory");
        *put = cursor;
        asm volatile("dsb sy" ::: "memory");
        *bell = token;
        if (trace)
            fprintf(stderr, "[direct] seq=%lu completed=%lu nodes=%zu first=%s\n", target, completed(), count,
                    label);
        if (immediate)
            wait(target);
        return target;
    }
    u64 run(u64 base, u64 tail, size_t n, const char *label) {
        if (ticket >= pb_slots)
            wait(ticket - pb_slots + 1);
        PB pb{reinterpret_cast<u32 *>(arenaVA + 0x2000 + (ticket % pb_slots) * 4096)};
        // Serialize independent PCAS roots on the GPU. Low-word equality
        // is unambiguous across wrap with at most 64 ordered entries.
        if (completed() < ticket)
            pb.method(0, NVC96F_SEM_ADDR_LO, {u32(arenaVA), u32(arenaVA >> 32), u32(ticket), 0, 0});
        if (completed1() < ticket1)
            pb.method(0, NVC96F_SEM_ADDR_LO, {u32(fork_sem_va), u32(fork_sem_va >> 32), u32(ticket1), 0, 0});
        start_grid(pb, base);
        auto next = ticket + 1;
        memcpy((void *)(tail + 68), &next, sizeof(next));
        return submit_async(pb, n, label);
    }
    u64 bank() const { return scratch + u64(batch) * stride * max_batch; }
    void prepare(GraphExec &g) {
        wait(g.last);
        wait1(g.last1);
        if (g.linked || g.forked_sem) {
            memcpy((void *)g.tail, &g.original, sizeof(Qmd));
            g.linked = false;
            g.forked_sem = false;
        }
    }
    u64 kick() {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        if (auto *x = std::exchange(deferred, nullptr)) {
            auto *f = std::exchange(deferred_fork, nullptr);
            prepare(*x);
            if (f && f != x) {
                prepare(*f);
                link_tail(*reinterpret_cast<Qmd *>(x->tail), f->head());
                x->linked = true;
                x->last = f->last = run(x->head(), f->tail, x->count + f->count, x->first);
            } else {
                x->last = run(x->head(), x->tail, x->count, x->first);
            }
        }
        if (!pending)
            return ticket;
        const auto n = std::exchange(pending, 0u);
        auto last = bank() + (n - 1) * stride;
        release64(*reinterpret_cast<Qmd *>(last));
        retired[batch] = run(bank(), last, n, first);
        batch = (batch + 1) % batches;
        return ticket;
    }
    void flush() {
        wait(kick());
        wait1(ticket1);
    }
    Stream &stream(Stream *s) { return s ? *s : legacy; }
    void enqueue(Stream *s, Launch l, const void *args) {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        auto &st = stream(s);
        if (st.capture) {
            try {
                st.capture->append(l, args);
            } catch (...) {
                st.invalid = true;
                throw;
            }
            return;
        }
        if (!pending)
            wait(retired[batch]);
        u64 va = bank() + pending * stride;
        grid(*reinterpret_cast<Qmd *>(va), va + 512, (void *)(va + 512), image, l, args);
        if (pending)
            chain(*reinterpret_cast<Qmd *>(va - stride), va);
        else
            first = l.kernel->name;
        if (++pending == max_batch || immediate)
            kick();
    }
    u64 alloc_slab_slice(std::vector<QmdSlab> &slabs, u64 bytes, u64 slab_cap, Kind kind,
                         int &slab_idx, unsigned char *&cpu_out) {
        bytes = round_up(bytes, 256);
        if (bytes > slab_cap) {
            auto &a = allocate(bytes, kind);
            slab_idx = -1;
            cpu_out = static_cast<unsigned char *>(a.cpu);
            return a.va;
        }
        // Never reuse a previously executed VA within the same mapping (GPU constant/L2 caches
        // may still hold prior QMD/argument lines). Always bump forward to fresh VAs, and only
        // reclaim an empty slab by unmapping/reallocating it via RM.
        for (size_t i = 0; i < slabs.size(); ++i) {
            if (slabs[i].va && slabs[i].used + bytes <= slabs[i].cap) {
                auto &s = slabs[i];
                u64 va = s.va + s.used;
                cpu_out = s.cpu + s.used;
                s.used += bytes;
                ++s.live;
                slab_idx = static_cast<int>(i);
                return va;
            }
        }
        for (size_t i = 0; i < slabs.size(); ++i) {
            if (slabs[i].live == 0) {
                if (slabs[i].va) release(slabs[i].va);
                auto &a = allocate(slab_cap, kind);
                slabs[i] = {a.va, static_cast<unsigned char *>(a.cpu), bytes, slab_cap, 1};
                slab_idx = static_cast<int>(i);
                cpu_out = static_cast<unsigned char *>(a.cpu);
                return a.va;
            }
        }
        auto &a = allocate(slab_cap, kind);
        slab_idx = static_cast<int>(slabs.size());
        slabs.push_back({a.va, static_cast<unsigned char *>(a.cpu), bytes, slab_cap, 1});
        cpu_out = static_cast<unsigned char *>(a.cpu);
        return a.va;
    }
    void release_exec(GraphExec &x) {
        if (x.tail_slab >= 0 && static_cast<size_t>(x.tail_slab) < tail_slabs_.size()) {
            auto &s = tail_slabs_[x.tail_slab];
            if (s.live) --s.live;
        } else if (x.tail) {
            release(x.tail);
        }
        if (x.pool_slab >= 0 && static_cast<size_t>(x.pool_slab) < pool_slabs_.size()) {
            auto &s = pool_slabs_[x.pool_slab];
            if (s.live) --s.live;
        } else if (x.base) {
            release(x.base);
        }
        x.base = x.tail = 0;
        x.pool_slab = x.tail_slab = -1;
    }
    void build(GraphExec &out, Graph &g) {
        auto n = g.nodes.size();
        if (!n || n > 1000000)
            throw cudaErrorInvalidValue;
        // The capture API allows only existing parents. Capture order is a
        // topological sort even across Set/Add dependencies in MoE.
        int pslab = -1, tslab = -1;
        unsigned char *pool_cpu = nullptr, *tail_cpu = nullptr;
        u64 pool_va = alloc_slab_slice(pool_slabs_, n * stride, 32 * MiB, Kind::Cache, pslab, pool_cpu);
        try {
            u64 tail_va = alloc_slab_slice(tail_slabs_, 512, 1 * MiB, Kind::Pin, tslab, tail_cpu);
            out = {pool_va, tail_va, n, g.nodes.front().launch.kernel->name, 0, 0, Qmd{}, false, false, pslab, tslab};
            std::vector<unsigned char> staged(n * stride);
            auto addr = [&](size_t i) { return i + 1 == n ? tail_va : pool_va + i * stride; };
            auto desc = [&](size_t i) -> Qmd & { return *reinterpret_cast<Qmd *>(staged.data() + stride * i); };
            u32 latch = 0x40;
            for (size_t i = 0; i < n; i++) {
                auto &node = g.nodes[i];
                auto &q = desc(i);
                grid(q, pool_va + i * stride + 512, staged.data() + i * stride + 512, image, node.launch,
                     node.args.data());
                if (!i)
                    continue;
                if (!full_invalidate)
                    immutable_constants(q);
                auto &prev = g.nodes[i - 1];
                chain(desc(i - 1), addr(i));
                // Fork and join boundaries require full visibility. Limit PDL
                // to adjacent, single-producer edges in the measured ID range.
                if (!disable_pdl && latch <= 0x83e && node.launch.pdl && prev.launch.pdl &&
                    node.parents.size() == 1 && node.parents.front() == &prev && prev.children == 1)
                    arrive_wait(desc(i - 1), q, latch++);
            }
            release64(desc(n - 1));
            out.original = desc(n - 1);
            if (trace)
                fprintf(stderr, "[direct] built nodes=%zu pdl=%u first=%s\n", n, latch - 0x40, out.first);
            memcpy(tail_cpu, &desc(n - 1), sizeof(Qmd));
            memcpy(pool_cpu, staged.data(), staged.size());
            asm volatile("dsb sy" ::: "memory");
        } catch (...) {
            out.base = pool_va;
            out.pool_slab = pslab;
            out.tail_slab = tslab;
            release_exec(out);
            throw;
        }
    }
    void replay(GraphExec &x, bool allow_fork = false) {
        if (deferred && !pending && deferred != &x && (!deferred_fork || allow_fork)) {
            auto &prev = *std::exchange(deferred, nullptr);
            auto *fork = std::exchange(deferred_fork, nullptr);
            prepare(prev);
            prepare(x);
            if (fork && fork != &x && fork != &prev) {
                prepare(*fork);
                link_tail_fork(*reinterpret_cast<Qmd *>(prev.tail), x.head(), fork->head());
                prev.linked = true;
                auto *fq = reinterpret_cast<Qmd *>(fork->tail);
                release64_at(*fq, fork_sem_va);
                const u64 next1 = ticket1 + 1;
                memcpy((void *)(fork->tail + 68), &next1, sizeof(next1));
                fork->forked_sem = true;
                x.last = prev.last = run(prev.head(), x.tail, prev.count + x.count + fork->count, prev.first);
                ticket1 = next1;
                fork->last1 = next1;
                return;
            }
            link_tail(*reinterpret_cast<Qmd *>(prev.tail), x.head());
            prev.linked = true;
            x.last = prev.last = run(prev.head(), x.tail, prev.count + x.count, prev.first);
            return;
        }
        kick();
        prepare(x);
        x.last = run(x.head(), x.tail, x.count, x.first);
    }
};
} // namespace sf::gpu
