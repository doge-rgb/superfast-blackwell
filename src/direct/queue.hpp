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
    u64 last = 0;
    Qmd original{};
    bool linked = false;
    u64 head() const { return count == 1 ? tail : base; }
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
    const bool full_invalidate = enabled("SF_DIRECT_FULL_INVALIDATE");
    u64 image = 0, ticket = 0;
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
    void wait(u64 target) {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        if (target > ticket)
            throw cudaErrorIllegalState;
        if (completed() >= target)
            return;
        const auto start = Clock::now();
        for (u32 spins = 1; __atomic_load_n(seq, __ATOMIC_ACQUIRE) < target; ++spins) {
            if ((spins & 8191u) != 0)
                continue;
            auto elapsed = Clock::now() - start;
            if (errors->status || elapsed > std::chrono::seconds(10)) {
                poisoned = true;
                fprintf(stderr, "[direct] failed seq=%lu completed=%lu status=%#x info=%#x submitted=%lu\n",
                        target, *seq, errors->status, errors->info32, ticket);
                throw errors->status ? cudaErrorLaunchFailure : cudaErrorLaunchTimeout;
            }
            if (elapsed > std::chrono::milliseconds(2))
                std::this_thread::yield();
        }
    }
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
        start_grid(pb, base);
        auto next = ticket + 1;
        memcpy((void *)(tail + 68), &next, sizeof(next));
        return submit_async(pb, n, label);
    }
    u64 bank() const { return scratch + u64(batch) * stride * max_batch; }
    void prepare(GraphExec &g) {
        wait(g.last);
        if (g.linked) {
            memcpy((void *)g.tail, &g.original, sizeof(Qmd));
            g.linked = false;
        }
    }
    u64 kick() {
        if (poisoned)
            throw cudaErrorLaunchFailure;
        if (auto *x = std::exchange(deferred, nullptr)) {
            prepare(*x);
            x->last = run(x->head(), x->tail, x->count, x->first);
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
    void flush() { wait(kick()); }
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
    void build(GraphExec &out, Graph &g) {
        auto n = g.nodes.size();
        if (!n || n > 1000000)
            throw cudaErrorInvalidValue;
        // The capture API allows only existing parents. Capture order is a
        // topological sort even across Set/Add dependencies in MoE.
        auto &pool = allocate(n * stride, Kind::Cache);
        try {
            auto &tail = allocate(4096, Kind::Pin);
            out = {pool.va, tail.va, n, g.nodes.front().launch.kernel->name};
            std::vector<unsigned char> staged(n * stride);
            auto addr = [&](size_t i) { return i + 1 == n ? tail.va : pool.va + i * stride; };
            auto desc = [&](size_t i) -> Qmd & { return *reinterpret_cast<Qmd *>(staged.data() + stride * i); };
            u32 latch = 0x40;
            for (size_t i = 0; i < n; i++) {
                auto &node = g.nodes[i];
                auto &q = desc(i);
                grid(q, pool.va + i * stride + 512, staged.data() + i * stride + 512, image, node.launch,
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
            memcpy(tail.cpu, &desc(n - 1), sizeof(Qmd));
            memcpy(pool.cpu, staged.data(), staged.size());
            asm volatile("dsb sy" ::: "memory");
        } catch (...) {
            if (out.tail)
                release(out.tail);
            release(pool.va);
            throw;
        }
    }
    void replay(GraphExec &x) {
        if (deferred && !pending && deferred != &x) {
            auto &prev = *std::exchange(deferred, nullptr);
            prepare(prev);
            prepare(x);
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
