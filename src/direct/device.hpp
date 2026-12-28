#pragma once
#include "direct_abi/abi.hpp"
#include "sf_gpu.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <chrono>
#include <vector>
#include <deque>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace sf::gpu {
enum class Kind { Sys, Cache, Pin, Borrowed, Notify };
struct Allocation {
    uint64_t va = 0, size = 0, span = 0, last_seqno = 0;
    void *cpu = nullptr;
    Kind kind{};
    uint32_t handle = 0;
    bool external = false;
    void *at(uint64_t offset) const { return static_cast<unsigned char *>(cpu) + offset; }
};
constexpr uint64_t round_up(uint64_t n, uint64_t a) {
    return (n + a - 1) & ~(a - 1);
}
using u32 = uint32_t;
using u64 = uint64_t;
static_assert(sizeof(NVOS64_PARAMETERS) == 48 && sizeof(NVOS54_PARAMETERS) == 32);
static_assert(sizeof(NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS) == 376);
static_assert(sizeof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS) == 9264);
static_assert(sizeof(UVM_REGISTER_CHANNEL_PARAMS) == 56);
static_assert(sizeof(NV_MEMORY_ALLOCATION_PARAMS) == 128);
static_assert(sizeof(nv_ioctl_nvos02_parameters_with_fd) == 56);
static_assert(sizeof(nv_ioctl_nvos33_parameters_with_fd) == 56);
static_assert(sizeof(NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS) == 3);
static_assert(offsetof(Nvc96fControl_struct, GPPut) == 0x8c);
static constexpr u64 MiB = 1 << 20;
[[noreturn]] static void die(const char *s, u32 x = 0) {
    fprintf(stderr, "FAIL %s (%#x) last errno=%d %s\n", s, x, errno, strerror(errno));
    throw cudaErrorLaunchFailure;
}
static int openrw(const char *s) {
    int f = open(s, O_RDWR | O_CLOEXEC);
    if (f < 0)
        die(s);
    return f;
}
struct OwnedFd {
    int fd;
    explicit OwnedFd(int f) : fd(f) {}
    OwnedFd(const OwnedFd &) = delete;
    ~OwnedFd() {
        if (fd >= 0)
            close(fd);
    }
    int take() {
        int f = fd;
        fd = -1;
        return f;
    }
};
template <class T> static void esc(int fd, u32 nr, T &p) {
    if (ioctl(fd, _IOWR('F', nr, T), &p) != 0)
        die("ESC", nr);
}
template <class T> static void uv(int fd, u32 nr, T &p) {
    if (ioctl(fd, nr, &p) != 0 || p.rmStatus) {
        fprintf(stderr, "UVM op=%#x\n", nr);
        die("UVM", p.rmStatus);
    }
}
static void *reserve(u64 va, u64 n, int prot) {
    void *p = mmap((void *)va, n, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != (void *)va) {
        if (p != MAP_FAILED)
            munmap(p, n);
        die("reserve");
    }
    return p;
}
struct Device {
    u32 compute = 0, share = 0, user = 0;
    bool scheduled = false, attached = false, bound = false, registered = false;
    volatile NvNotification *errors = nullptr;
    void *usermap = nullptr;
    u64 ctx_size = 0;
    static constexpr u64 heap = 0x1200000000;
    std::map<u64, Allocation> memory;
    // ATS mappings stay owned by the pack. Only registered file ranges can be
    // read as device addresses outside the RM heap.
    std::map<u64, u64> readonly;
    bool ats(u64 address, u64 bytes) const {
        auto i = readonly.upper_bound(address);
        if (i == readonly.begin())
            return false;
        --i;
        return bytes <= i->second && address - i->first <= i->second - bytes;
    }
    Device() = default;
    Device(const Device &) = delete;
    ~Device() { shutdown(); }
    int ctl = -1, gpu = -1, uvm = -1, mm = -1;
    u32 root = 0, dev = 0, sub = 0, vas = 0, tsg = 0, channel = 0, token = 0, id = 0x51000000;
    NvProcessorUuid uuid{};
    volatile u32 *bell = nullptr, *put = nullptr;
    volatile u64 *ring = nullptr;
    u64 *seq = nullptr;
    unsigned cursor = 0;
    static constexpr u64 fifoVA = 0x1000000000, arenaVA = fifoVA + 2 * MiB, userVA = arenaVA + 2 * MiB;
    static constexpr u64 endVA = userVA + 2 * MiB, ctxVA = 0x1010000000;
    static constexpr u32 slots = 1024;
    u32 alloc(u32 parent, u32 cl, void *a = nullptr) {
        NVOS64_PARAMETERS p{};
        p.hRoot = root;
        p.hObjectParent = parent;
        p.hClass = cl;
        p.pAllocParms = a;
        p.hObjectNew = parent ? ++id : 0;
        esc(ctl, NV_ESC_RM_ALLOC, p);
        if (cl == 0x3e && p.status)
            throw cudaErrorMemoryAllocation;
        if (p.status || !p.hObjectNew) {
            fprintf(stderr, "alloc class=%#x parent=%#x\n", cl, parent);
            die("RM_ALLOC", p.status);
        }
        return p.hObjectNew;
    }
    template <class T> void control(u32 h, u32 cmd, T &a) {
        NVOS54_PARAMETERS p{};
        p.hClient = root;
        p.hObject = h;
        p.cmd = cmd;
        p.params = &a;
        p.paramsSize = sizeof(a);
        esc(ctl, NV_ESC_RM_CONTROL, p);
        if (p.status) {
            fprintf(stderr, "ctrl=%#x\n", cmd);
            die("RM_CONTROL", p.status);
        }
    }
    int newgpu() {
        OwnedFd f(openrw("/dev/nvidia0"));
        nv_ioctl_register_fd_t p{ctl};
        esc(f.fd, NV_ESC_REGISTER_FD, p);
        return f.take();
    }
    void *mapcpu(u32 obj, u64 size, bool mmio, u64 want = 0) {
        nv_ioctl_nvos33_parameters_with_fd m{};
        OwnedFd fd(mmio ? newgpu() : openrw("/dev/nvidiactl"));
        m.fd = fd.fd;
        auto &p = m.params;
        p.hClient = root;
        p.hDevice = sub;
        p.hMemory = obj;
        p.length = size;
        p.flags = mmio ? 0x80002 : 0xc0000;
        esc(ctl, NV_ESC_RM_MAP_MEMORY, m);
        if (p.status)
            die("MAP_MEMORY", p.status);
        void *cpu = mmap((void *)want, size, mmio ? PROT_WRITE : PROT_READ | PROT_WRITE,
                         MAP_SHARED | (want ? MAP_FIXED_NOREPLACE : 0), m.fd, 0);
        if (cpu == MAP_FAILED)
            die("mmap");
        if (want && cpu != (void *)want) {
            munmap(cpu, size);
            die("mmap address");
        }
        return cpu;
    }
    void mapgpu(u32 obj, u64 va, u64 n) {
        UVM_CREATE_EXTERNAL_RANGE_PARAMS r{};
        r.base = va;
        r.length = n;
        uv(uvm, UVM_CREATE_EXTERNAL_RANGE, r);
        memory.at(va).external = true;
        UVM_MAP_EXTERNAL_ALLOCATION_PARAMS a{};
        a.base = va;
        a.length = n;
        a.rmCtrlFd = ctl;
        a.hClient = root;
        a.hMemory = obj;
        a.gpuAttributesCount = 1;
        a.perGpuAttributes[0].gpuUuid = uuid;
        a.perGpuAttributes[0].gpuMappingType = 1;
        uv(uvm, UVM_MAP_EXTERNAL_ALLOCATION, a);
    }
    void release_object(u32 parent, u32 handle) noexcept {
        if (!handle)
            return;
        NVOS00_PARAMETERS f{root, parent, handle, 0};
        if (ioctl(ctl, _IOWR('F', NV_ESC_RM_FREE, NVOS00_PARAMETERS), &f) || f.status)
            std::fprintf(stderr, "[direct] RM_FREE %#x status=%#x\n", handle, f.status);
    }
    template <typename T> void detach(u32 op, T &arg) noexcept {
        if (ioctl(uvm, op, &arg) || arg.rmStatus)
            std::fprintf(stderr, "[direct] UVM cleanup %#x status=%#x\n", op, arg.rmStatus);
    }
    void release(u64 va) noexcept {
        auto it = memory.find(va);
        if (it == memory.end())
            return;
        auto &m = it->second;
        // UVM_FREE removes the external range together with its GPU mappings.
        if (m.external) {
            UVM_FREE_PARAMS p{m.va, 0};
            detach(UVM_FREE, p);
        }
        bool pinned = m.kind == Kind::Pin || m.kind == Kind::Borrowed;
        // mmap holds the last mapping fd reference, unmapping closes it.
        if (!pinned && m.cpu)
            munmap(m.cpu, m.span);
        release_object(dev, m.handle);
        munmap((void *)va, m.span);
        memory.erase(it);
    }
    Allocation &allocate(u64 n, Kind kind, u64 fixed = 0, void *borrow = nullptr) {
        if (!n || n >= (1ull << 39))
            throw cudaErrorMemoryAllocation;
        auto align = n >= 2 * MiB && !borrow ? 2 * MiB : 4096;
        auto span = round_up(n, align);
        u64 va = fixed ? fixed : heap;
        if (!fixed) {
            for (auto i = memory.lower_bound(heap); i != memory.end(); ++i) {
                if (va + span <= i->first)
                    break;
                va = round_up(i->first + i->second.span, align);
            }
        }
        if ((va + span) > (1ull << 40))
            throw cudaErrorMemoryAllocation;
        auto [it, ok] = memory.try_emplace(va);
        if (!ok)
            throw cudaErrorMemoryAllocation;
        auto &m = it->second;
        m.va = va;
        m.size = n;
        m.span = span;
        m.kind = kind;
        int prot = kind == Kind::Pin ? PROT_READ | PROT_WRITE : PROT_NONE;
        void *ptr = mmap((void *)va, span, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (ptr != (void *)va) {
            if (ptr != MAP_FAILED)
                munmap(ptr, span);
            memory.erase(it);
            throw cudaErrorMemoryAllocation;
        }
        try {
            if (kind == Kind::Pin || kind == Kind::Borrowed) {
                m.cpu = borrow ? borrow : ptr;
                nv_ioctl_nvos02_parameters_with_fd a{};
                auto &p = a.params;
                a.fd = -1;
                p.hRoot = root;
                p.hObjectParent = dev;
                p.hObjectNew = ++id;
                p.hClass = 0x71;
                p.flags = 0x40001010;
                p.pMemory = m.cpu;
                p.limit = span - 1;
                esc(gpu, NV_ESC_RM_ALLOC_MEMORY, a);
                if (p.status)
                    throw cudaErrorMemoryAllocation;
                m.handle = p.hObjectNew;
            } else {
                NV_MEMORY_ALLOCATION_PARAMS a{};
                a.owner = kind == Kind::Notify ? dev : root;
                a.type = kind == Kind::Notify ? NVOS32_TYPE_NOTIFIER : 0;
                a.flags = 0xc001;
                // Match Driver device memory for large tensors. CPU transfers to
                // GPU-cached mutable tensors go via the SM copy kernel only.
                bool tensor = kind == Kind::Sys && n >= 65536;
                a.attr = kind == Kind::Cache ? 0x1a000000 : tensor ? 0xba000000 : 0x3a000000;
                a.attr2 = (kind == Kind::Cache || tensor) ? 4 : 0;
                a.size = span;
                m.handle = alloc(dev, 0x3e, &a);
                if (!tensor)
                    m.cpu = mapcpu(m.handle, span, false);
            }
            if (kind != Kind::Notify)
                mapgpu(m.handle, m.va, m.span);
        } catch (...) {
            release(va);
            throw;
        }
        return m;
    }
    Allocation *find(u64 va, u64 n = 1) {
        auto it = memory.upper_bound(va);
        if (it == memory.begin())
            return nullptr;
        auto &m = (--it)->second;
        return n <= m.size && va - m.va <= m.size - n ? &m : nullptr;
    }
    Allocation *host(void *address) {
        for (auto &[_, m] : memory)
            if ((m.kind == Kind::Pin || m.kind == Kind::Borrowed) && u64(address) - u64(m.cpu) < m.size)
                return &m;
        return nullptr;
    }
    void initialize() {
        FILE *f = fopen("/proc/driver/nvidia/version", "r");
        char ver[512]{};
        if (!f)
            die("driver version");
        bool ok = fgets(ver, sizeof(ver), f) && strstr(ver, " 620.85.02 ");
        fclose(f);
        if (!ok)
            die("requires 620.85.02");
        ctl = openrw("/dev/nvidiactl");
        root = alloc(0, NV01_ROOT_CLIENT);
        uvm = openrw("/dev/nvidia-uvm");
        mm = openrw("/dev/nvidia-uvm");
        UVM_INITIALIZE_PARAMS init{};
        uv(uvm, UVM_INITIALIZE, init);
        UVM_MM_INITIALIZE_PARAMS mi{};
        mi.uvmFd = uvm;
        uv(mm, UVM_MM_INITIALIZE, mi);
        gpu = newgpu();
        NV0080_ALLOC_PARAMETERS d{};
        d.hClientShare = root;
        d.vaMode = 2;
        dev = alloc(root, 0x80, &d);
        NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS cl{};
        control(dev, NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2, cl);
        if (cl.numClasses > std::size(cl.classList))
            die("invalid class count");
        for (u32 c : {0xc661, 0xc96f, 0xcec0, 0x90f1, 0x9067, 0xa06c})
            if (std::find(cl.classList, cl.classList + cl.numClasses, c) == cl.classList + cl.numClasses)
                die("class missing", c);
        NV2080_ALLOC_PARAMETERS sd{};
        sub = alloc(dev, 0x2080, &sd);
        NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS arch{};
        control(sub, NV2080_CTRL_CMD_MC_GET_ARCH_INFO, arch);
        if (arch.architecture != 0x1b0 || arch.implementation != 0xb || arch.revision != 0xa1)
            die("unsupported GPU");
        NV2080_CTRL_GPU_GET_GID_INFO_PARAMS gid{};
        gid.flags = 2;
        control(sub, NV2080_CTRL_CMD_GPU_GET_GID_INFO, gid);
        if (gid.length != sizeof(uuid))
            die("GID size", gid.length);
        memcpy(&uuid, gid.data, sizeof(uuid));
        user = alloc(sub, 0xc661);
        usermap = mapcpu(user, 65536, true);
        bell = (volatile u32 *)usermap + NVC361_NOTIFY_CHANNEL_PENDING / 4;
        NV_VASPACE_ALLOCATION_PARAMETERS va{};
        va.flags = 0x58;
        va.vaBase = 4096;
        vas = alloc(dev, 0x90f1, &va);
        UVM_REGISTER_GPU_PARAMS g{};
        g.gpu_uuid = uuid;
        g.rmCtrlFd = -1;
        uv(uvm, UVM_REGISTER_GPU, g);
        registered = true;
        UVM_REGISTER_GPU_VASPACE_PARAMS v{};
        v.gpuUuid = uuid;
        v.rmCtrlFd = ctl;
        v.hClient = root;
        v.hVaSpace = vas;
        uv(uvm, UVM_REGISTER_GPU_VASPACE, v);
        bound = true;
        NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS gr{};
        gr.engineType = 1;
        tsg = alloc(dev, 0xa06c, &gr);
        NV_CTXSHARE_ALLOCATION_PARAMETERS cs{};
        cs.hVASpace = vas;
        cs.flags = 1;
        share = alloc(tsg, 0x9067, &cs);
        u32 fifo = allocate(2 * MiB, Kind::Pin, fifoVA).handle;
        allocate(2 * MiB, Kind::Pin, arenaVA);
        auto &error = allocate(4096, Kind::Notify);
        auto err = error.handle;
        errors = static_cast<NvNotification *>(error.cpu);
        memset(error.cpu, 0, 4096);
        auto um = allocate(2 * MiB, Kind::Pin, userVA).handle;
        auto *userd = (unsigned char *)userVA;
        put = (volatile u32 *)(userd + offsetof(Nvc96fControl_struct, GPPut));
        ring = (volatile u64 *)fifoVA;
        seq = (u64 *)arenaVA;
        NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS ch{};
        ch.hObjectError = err;
        ch.hObjectBuffer = fifo;
        ch.gpFifoOffset = fifoVA;
        ch.gpFifoEntries = slots;
        ch.hContextShare = share;
        ch.hUserdMemory[0] = um;
        channel = alloc(tsg, 0xc96f, &ch);
        compute = alloc(channel, 0xcec0);
        NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS t{};
        control(channel, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, t);
        token = t.workSubmitToken;
        NV2080_CTRL_GR_GET_CTX_BUFFER_SIZE_PARAMS size{};
        size.hChannel = channel;
        control(sub, NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_SIZE, size);
        if (!size.totalBufferSize || size.totalBufferSize > heap - ctxVA)
            die("context VA");
        reserve(ctxVA, size.totalBufferSize, PROT_NONE);
        ctx_size = size.totalBufferSize;
        UVM_REGISTER_CHANNEL_PARAMS reg{};
        reg.gpuUuid = uuid;
        reg.rmCtrlFd = ctl;
        reg.hClient = root;
        reg.hChannel = channel;
        reg.base = ctxVA;
        reg.length = size.totalBufferSize;
        uv(uvm, UVM_REGISTER_CHANNEL, reg);
        attached = true;
        NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule{};
        schedule.bEnable = 1;
        control(tsg, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, schedule);
        scheduled = true;
        if (*put)
            die("unexpected put");
    }
    void shutdown() noexcept {
        if (scheduled) {
            NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS s{};
            try {
                control(tsg, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, s);
            } catch (...) {
            }
        }
        if (attached) {
            UVM_UNREGISTER_CHANNEL_PARAMS r{root, channel, 0};
            detach(UVM_UNREGISTER_CHANNEL, r);
        }
        if (ctx_size)
            munmap((void *)ctxVA, ctx_size);
        release_object(channel, compute);
        release_object(tsg, channel);
        release_object(tsg, share);
        release_object(dev, tsg);
        while (!memory.empty())
            release(memory.rbegin()->first);
        if (bound) {
            UVM_UNREGISTER_GPU_VASPACE_PARAMS v{uuid, 0};
            detach(UVM_UNREGISTER_GPU_VASPACE, v);
        }
        if (registered) {
            UVM_UNREGISTER_GPU_PARAMS g{uuid, 0};
            detach(UVM_UNREGISTER_GPU, g);
        }
        release_object(dev, vas);
        if (usermap)
            munmap(usermap, 65536);
        release_object(sub, user);
        release_object(dev, sub);
        release_object(root, dev);
        release_object(0, root);
        for (int fd : {mm, uvm, gpu, ctl})
            if (fd >= 0)
                close(fd);
    }
};
} // namespace sf::gpu
