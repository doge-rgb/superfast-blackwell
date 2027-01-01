#pragma once
#include "device.hpp"
#include "direct_image.hpp"
namespace sf::gpu {
struct PB {
    u32 *base = (u32 *)(Device::arenaVA + 0x2000);
    unsigned n = 0;
    void method(u32 sub, u32 op, std::initializer_list<u32> data) {
        if (n + 1 + data.size() > 1024)
            die("pb overflow");
        base[n++] = 0x20000000 | (data.size() << 16) | (sub << 13) | (op >> 2);
        for (auto w : data)
            base[n++] = w;
    }
    void addr(u32 op, u64 va) { method(1, op, {u32(va >> 32), u32(va)}); }
    void release(u64 value) {
        // class C96F offsets, release WFI bit 20, 64-bit bit 24 (also in public C56F)
        method(0, NVC96F_SEM_ADDR_LO,
               {u32(Device::arenaVA), u32(Device::arenaVA >> 32), u32(value), u32(value >> 32),
                1u | (1u << 20) | (1u << 24)});
    }
};
struct Qmd {
    u32 words[96]{};
    // Fields in the public class header are inclusive little-endian bit ranges.
    void put(unsigned hi, unsigned lo, u64 value) {
        unsigned width = hi - lo + 1;
        if (hi >= 3072 || width > 32 || value >> width)
            die("QMD field overflow", lo);
        unsigned shift = lo % 32;
        u64 mask = ((1ull << width) - 1) << shift;
        auto *p = words + lo / 32;
        p[0] = (p[0] & ~u32(mask)) | u32(value << shift);
        if (shift + width > 32)
            p[1] = (p[1] & ~u32(mask >> 32)) | u32((value << shift) >> 32);
    }
};
static_assert(sizeof(Qmd) == 384);
#define MW(x) (1?x),(0?x)
#define FIELD(q, k, v) (q).put(NVCEC0_QMDV05_00_##k, (v))
static constexpr u64 shared_base = 0x520000000000, local_base = shared_base - (1ull << 32);
static constexpr u64 fork_sem_va = Device::arenaVA + 0x40;
static void setup(PB &p) {
    p.method(1, NVCEC0_SET_OBJECT, {BLACKWELL_COMPUTE_B});
    p.addr(NVCEC0_SET_SHADER_SHARED_MEMORY_WINDOW_A, shared_base);
    p.addr(NVCEC0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, local_base);
    p.method(1, NVCEC0_SET_SPA_VERSION, {0xa04});
    p.method(1, NVCEC0_SET_QMD_VERSION, {0x10050});
    p.method(1, NVCEC0_INVALIDATE_SHADER_CACHES_NO_WFI, {0x1011});
}
static void start_grid(PB &p, u64 va) {
    if (va >> 40 || va % 256)
        die("PCAS range");
    p.method(1, NVCEC0_SEND_PCAS_A, {u32(va >> 8)});
    p.method(1, NVCEC0_SEND_SIGNALING_PCAS2_B, {NVCEC0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE});
}
static inline void chain(Qmd &q, u64 next, bool device_barrier = true) {
    if (next % 256 || next >> 40)
        die("chain VA");
    FIELD(q, DEPENDENT_QMD0_ENABLE, 1);
    FIELD(q, DEPENDENT_QMD0_ACTION, 1);
    FIELD(q, DEPENDENT_QMD0_PREFETCH, 1);
    FIELD(q, DEPENDENT_QMD0_POINTER, next >> 8);
    if (device_barrier)
        FIELD(q, CWD_MEMBAR_TYPE, 3);
}
static inline void chain1(Qmd &q, u64 next) {
    if (next % 256 || next >> 40)
        die("chain1 VA");
    FIELD(q, DEPENDENT_QMD1_ENABLE, 1);
    FIELD(q, DEPENDENT_QMD1_ACTION, 1);
    FIELD(q, DEPENDENT_QMD1_PREFETCH, 1);
    FIELD(q, DEPENDENT_QMD1_POINTER, next >> 8);
}
// L1_MEMBAR=3 internally and L1_SYSMEMBAR=1 on the tail. The 512-node
// traces keep texture/data invalidation. The root invalidates reused VAs.
static void immutable_constants(Qmd &q) {
    FIELD(q, INVALIDATE_SHADER_CONSTANT_CACHE, 0);
    for (unsigned i : {0u, 2u, 3u})
        FIELD(q, CONSTANT_BUFFER_INVALIDATE(i), 0);
}
static void link_tail(Qmd &q, u64 next) {
    FIELD(q, RELEASE_ENABLE(0), 0);
    chain(q, next);
}
static void link_tail_fork(Qmd &q, u64 next0, u64 next1) {
    FIELD(q, RELEASE_ENABLE(0), 0);
    chain(q, next0);
    chain1(q, next1);
}
static inline void arrive_wait(Qmd &a, Qmd &b, u32 id) {
    FIELD(a, ENABLE_PROGRAM_PRE_EXIT, 1);
    FIELD(a, ARRIVE_AT_LATCH_VALID, 1);
    FIELD(a, ARRIVE_AT_LATCH_ID, id);
    FIELD(b, WAIT_ON_LATCH_VALID, 1);
    FIELD(b, WAIT_ON_LATCH_ID, id);
    FIELD(b, LATCH_ACQUIRE_INVALIDATE_SHADER_DATA_CACHE, 1);
    FIELD(b, LATCH_ACQUIRE_INVALIDATE_TEXTURE_DATA_CACHE, 1);
}
static u32 *release64_at(Qmd &end, u64 sem_va) {
    FIELD(end, RELEASE_ENABLE(0), 1);
    FIELD(end, RELEASE_STRUCTURE_SIZE(0), 2);
    FIELD(end, RELEASE_MEMBAR_TYPE(0), 1);
    FIELD(end, RELEASE_PAYLOAD64B(0), 1);
    FIELD(end, RELEASE_SEMAPHORE0_ADDR_LOWER, u32(sem_va));
    FIELD(end, RELEASE_SEMAPHORE0_ADDR_UPPER, u32(sem_va >> 32));
    return end.words + 17;
}
static u32 *release64(Qmd &end) {
    return release64_at(end, Device::arenaVA);
}
struct Launch {
    const direct::Kernel *kernel;
    dim3 grid, block;
    unsigned dynamic;
    bool pdl;
};
static void bind(Qmd &q, unsigned i, u64 address, u32 bytes) {
    if (!bytes)
        return;
    if (address % 64 || i >= 8)
        die("constant alignment", i);
    FIELD(q, CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(i), u32(address >> 6));
    FIELD(q, CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(i), address >> 38);
    FIELD(q, CONSTANT_BUFFER_SIZE_SHIFTED4(i), (bytes + 15) >> 4);
    FIELD(q, CONSTANT_BUFFER_VALID(i), 1);
    FIELD(q, CONSTANT_BUFFER_INVALIDATE(i), 1);
}
// Preferred L1/shared split, measured on 620.85.02 by uploading all 221
// kernels with their probe CTA shapes. This is a preference only. Unobserved
// pairs use the 100 KiB target. The occupancy floor is computed independently.
static unsigned target_carveout(unsigned slots, unsigned smem) {
    struct Sample {
        unsigned slots, bytes, preferred;
    };
    static constexpr Sample samples[] = {
        {3, 1280, 3},   {1, 15360, 5},  {4, 1152, 5},  {4, 1792, 5},  {5, 1024, 5},  {5, 1152, 5},
        {5, 1408, 5},   {6, 1024, 5},   {6, 1152, 5},  {6, 1280, 5},  {6, 1664, 9},  {6, 2176, 9},
        {7, 1024, 9},   {8, 1024, 9},   {9, 1024, 9},  {9, 1152, 9},  {10, 1024, 9}, {10, 1152, 9},
        {10, 1280, 9},  {12, 1024, 9},  {12, 1152, 9}, {24, 1024, 9}, {24, 1152, 9}, {1, 33792, 17},
        {1, 38656, 17}, {3, 9472, 17},  {4, 5632, 17}, {5, 5120, 17}, {5, 5376, 17}, {6, 3072, 17},
        {6, 4224, 17},  {6, 5120, 17},  {8, 2176, 17}, {8, 2304, 17}, {8, 3200, 17}, {9, 2176, 17},
        {10, 1664, 17}, {12, 1664, 17},
    };
    for (auto sample : samples)
        if (sample.slots == slots && sample.bytes == smem)
            return sample.preferred;
    return 26;
}
static void grid(Qmd &q, u64 cb, void *cpu, u64 image, const Launch &launch, const void *args) {
    auto &k = *launch.kernel;
    auto g = launch.grid, b = launch.block;
    const u64 pc = image + k.offset;
    u32 threads = b.x * b.y * b.z;
    if (!g.x || g.x > 0x7fffffff || !g.y || !g.z || g.y > 65535 || g.z > 65535 || !threads || b.x > 1024 ||
        b.y > 1024 || b.z > 64 || threads > k.max_threads || threads > 1024 || k.arg_size > 1152 ||
        launch.dynamic > 100 * 1024)
        throw cudaErrorInvalidValue;
    // .nv.shared already includes the 1 KiB reserved region if present.
    u32 smem = round_up(std::max(k.smem, 1024u) + launch.dynamic, 128);
    u32 regs = std::max(16u, k.regs);
    u32 warps = (threads + 31) / 32;
    u32 slots =
        std::min({24u, 48 / warps, 4 * (512 / ((regs + 7) & ~7u)) / warps, 102400 / ((smem + 255) & ~255u)});
    if (!slots)
        die("CTA resource limit");
    q = Qmd{};
    FIELD(q, QMD_MAJOR_VERSION, 5);
    FIELD(q, QMD_TYPE, 2);
    FIELD(q, QMD_GROUP_ID, 63);
    FIELD(q, SASS_VERSION, 0xa4);
    FIELD(q, SAMPLER_INDEX, 1);
    FIELD(q, API_VISIBLE_CALL_LIMIT, 1);
    FIELD(q, INVALIDATE_TEXTURE_HEADER_CACHE, 1);
    FIELD(q, INVALIDATE_TEXTURE_SAMPLER_CACHE, 1);
    FIELD(q, INVALIDATE_TEXTURE_DATA_CACHE, 1);
    FIELD(q, INVALIDATE_SHADER_DATA_CACHE, 1);
    FIELD(q, INVALIDATE_SHADER_CONSTANT_CACHE, 1);
    FIELD(q, CWD_MEMBAR_TYPE, 1);
    FIELD(q, PROGRAM_ADDRESS_LOWER_SHIFTED4, u32(pc >> 4));
    FIELD(q, PROGRAM_ADDRESS_UPPER_SHIFTED4, pc >> 36);
    FIELD(q, PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED, u32(pc >> 8));
    FIELD(q, PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED, pc >> 40);
    FIELD(q, PROGRAM_PREFETCH_SIZE, std::min(k.size >> 8, 511u));
    FIELD(q, CTA_THREAD_DIMENSION0, b.x);
    FIELD(q, CTA_THREAD_DIMENSION1, b.y);
    FIELD(q, CTA_THREAD_DIMENSION2, b.z);
    FIELD(q, GRID_WIDTH, g.x);
    FIELD(q, GRID_HEIGHT, g.y);
    FIELD(q, GRID_DEPTH, g.z);
    FIELD(q, REGISTER_COUNT, regs);
    FIELD(q, BARRIER_COUNT, std::max(k.barriers, 1u));
    FIELD(q, FREE_CTA_SLOTS_EMPTY_SM, slots);
    FIELD(q, SHARED_MEMORY_SIZE_SHIFTED7, smem >> 7);
    unsigned carve = 26;
    for (unsigned v : {3, 5, 9, 17, 26})
        if ((v - 1) * 4096 >= smem * slots) {
            carve = v;
            break;
        }
    FIELD(q, MIN_SM_CONFIG_SHARED_MEM_SIZE, carve);
    FIELD(q, MAX_SM_CONFIG_SHARED_MEM_SIZE, 26);
    FIELD(q, TARGET_SM_CONFIG_SHARED_MEM_SIZE, std::max(carve, target_carveout(slots, smem)));
    bind(q, 0, cb, 0x380 + k.arg_size);
    bind(q, 2, image + k.cbuf2_offset, k.cbuf2_size);
    bind(q, 3, image + k.cbuf3_offset, k.cbuf3_size);
    auto *w = (u32 *)cpu;
    memset(w, 0, 0x380);
    memcpy(w + 188, &shared_base, 8);
    memcpy(w + 190, &local_base, 8);
    u64 end = cb + 0x380 + k.arg_size;
    u64 start = cb + 0x380;
    memcpy(w + 210, &start, 8);
    memcpy(w + 212, &end, 8);
    w[216] = b.x;
    w[217] = b.y;
    w[218] = b.z;
    w[220] = g.x;
    w[221] = g.y;
    w[222] = g.z;
    w[223] = 0xfffdc0;
    if (k.arg_size)
        memcpy(w + 224, args, k.arg_size);
}
#undef FIELD
#undef MW
} // namespace sf::gpu
