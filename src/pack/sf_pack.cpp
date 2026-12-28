// src/pack/sf_pack.cpp — Zero-Copy Grace-Blackwell UMA + 250 GB/s Device-Slab .basalt Loader

#include "sf_pack.hpp"

#include "sf_gpu.hpp"
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#ifdef SF_DIRECT
#include <barrier>
#endif
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <thread>
#include <utility>

namespace sf {

namespace {

// ---------------------------------------------------------------------------
// Ultra-Fast Minimal JSON DOM Parser (skips 750K-element gguf_kv tokenizer arrays in <1 ms!)
// ---------------------------------------------------------------------------
struct JVal {
    enum class Kind : uint8_t { Null, Bool, Int, Float, Str, Arr, Obj };
    Kind   kind = Kind::Null;
    bool   b    = false;
    int64_t i   = 0;
    double f    = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* get(std::string_view key) const {
        if (kind != Kind::Obj) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (kind == Kind::Int) return i;
        if (kind == Kind::Float) return static_cast<int64_t>(f);
        return def;
    }
    uint64_t as_u64(uint64_t def = 0) const {
        if (kind == Kind::Int && i >= 0) return static_cast<uint64_t>(i);
        if (kind == Kind::Float && f >= 0.0) return static_cast<uint64_t>(f);
        return def;
    }
    double as_f64(double def = 0.0) const {
        if (kind == Kind::Float) return f;
        if (kind == Kind::Int) return static_cast<double>(i);
        return def;
    }
};

struct FastJsonParser {
    const char* p   = nullptr;
    const char* end = nullptr;
    std::string err;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
    }

    bool fail(const char* msg) {
        if (err.empty()) err = msg;
        return false;
    }

    bool skip_string_raw() {
        if (p >= end || *p != '"') return fail("expected '\"'");
        ++p;
        while (p < end) {
            const char* q = static_cast<const char*>(std::memchr(p, '"', static_cast<size_t>(end - p)));
            if (!q) return fail("unterminated string");
            // Count preceding backslashes
            size_t bs = 0;
            const char* b = q;
            while (b > p && *(b - 1) == '\\') { ++bs; --b; }
            p = q + 1;
            if ((bs & 1) == 0) return true;
        }
        return fail("unterminated string");
    }

    // Fast-skip an arbitrary JSON value without heap allocations (used for huge gguf_kv.tokenizer.ggml.* arrays)
    bool skip_value(int depth = 0) {
        if (depth > 64) return fail("JSON nesting too deep");
        skip_ws();
        if (p >= end) return fail("unexpected EOF in JSON");
        char c = *p;
        if (c == '"') return skip_string_raw();
        if (c == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                skip_ws();
                if (!skip_string_raw()) return false;
                skip_ws();
                if (p >= end || *p != ':') return fail("expected ':'");
                ++p;
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return fail("expected ',' or '}'");
            }
        }
        // Primitive: true, false, null, number
        while (p < end && *p != ',' && *p != ']' && *p != '}' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') {
            ++p;
        }
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out.push_back(static_cast<char>(cp));
        else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& v) {
        if (end - p < 4) return fail("short \\u escape");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("bad \\u hex digit");
        }
        return true;
    }

    bool parse_string(std::string& out) {
        if (p >= end || *p != '"') return fail("expected string");
        ++p;
        out.clear();
        while (p < end) {
            const char* start = p;
            while (p < end && *p != '"' && *p != '\\') ++p;
            if (p > start) out.append(start, static_cast<size_t>(p - start));
            if (p >= end) break;
            char c = *p++;
            if (c == '"') return true;
            if (p >= end) break;
            char e = *p++;
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t lo = 0;
                        if (!parse_hex4(lo)) return false;
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return fail("invalid string escape");
            }
        }
        return fail("unterminated string");
    }

    bool parse_value(JVal& v, int depth = 0) {
        if (depth > 64) return fail("JSON nesting too deep");
        skip_ws();
        if (p >= end) return fail("unexpected EOF");
        char c = *p;
        if (c == '"') {
            v.kind = JVal::Kind::Str;
            return parse_string(v.s);
        }
        if (c == '{') {
            ++p;
            v.kind = JVal::Kind::Obj;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (p >= end || *p != ':') return fail("expected ':'");
                ++p;
                // Fast-skip massive tokenizer arrays inside gguf_kv (750K strings; tokenizer reads tokenizer/* sections!)
                if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
                    key == "tokenizer.ggml.token_type" || key == "license" || key == "sources") {
                    if (!skip_value(depth + 1)) return false;
                } else {
                    JVal child;
                    if (!parse_value(child, depth + 1)) return false;
                    v.obj.emplace_back(std::move(key), std::move(child));
                }
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p;
            v.kind = JVal::Kind::Arr;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JVal child;
                if (!parse_value(child, depth + 1)) return false;
                v.arr.push_back(std::move(child));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; v.kind = JVal::Kind::Bool; v.b = true; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; v.kind = JVal::Kind::Bool; v.b = false; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; v.kind = JVal::Kind::Null; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* a = p;
            if (*p == '-') ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            bool is_flt = false;
            if (p < end && *p == '.') { is_flt = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
            if (p < end && (*p == 'e' || *p == 'E')) {
                is_flt = true; ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (!is_flt) {
                int64_t iv = 0;
                auto res = std::from_chars(a, p, iv);
                if (res.ec == std::errc() && res.ptr == p) {
                    v.kind = JVal::Kind::Int;
                    v.i = iv;
                    return true;
                }
            }
            std::string tmp(a, static_cast<size_t>(p - a));
            v.kind = JVal::Kind::Float;
            v.f = std::strtod(tmp.c_str(), nullptr);
            return true;
        }
        return fail("unexpected token in JSON");
    }
};

TensorDType parse_dtype_str(std::string_view s, uint32_t raw_id, bool has_raw_id) {
    if (s == "F32" || s == "f32") return TensorDType::F32;
    if (s == "F16" || s == "f16") return TensorDType::F16;
    if (s == "BF16" || s == "bf16") return TensorDType::BF16;
    if (s == "Q8_0" || s == "q8_0") return TensorDType::Q8_0;
    if (s == "Q6_K" || s == "q6_k") return TensorDType::Q6_K;
    if (s == "Q4_K" || s == "q4_k") return TensorDType::Q4_K;
    if (s == "Q5_K" || s == "q5_k") return TensorDType::Q5_K;
    if (s == "Q4_0" || s == "q4_0") return TensorDType::Q4_0;
    if (s == "Q5_0" || s == "q5_0") return TensorDType::Q5_0;
    if (s == "Q5_1" || s == "q5_1") return TensorDType::Q5_1;
    if (s == "IQ4_NL" || s == "iq4_nl") return TensorDType::IQ4_NL;
    if (s == "IQ4_XS" || s == "iq4_xs") return TensorDType::IQ4_XS;
    if (s == "NVFP4" || s == "nvfp4") return TensorDType::NVFP4_BLOCKS;
    if (s == "NVFP4_PLANES" || s == "nvfp4_planes") return TensorDType::NVFP4_PLANES;
    if (s == "Q2_0" || s == "q2_0") return TensorDType::Q2_0;
    if (has_raw_id) return static_cast<TensorDType>(raw_id);
    return TensorDType::F32;
}

struct HotUploadRegion {
    uint64_t       file_offset = 0;
    const uint8_t* mmap_src    = nullptr;
    uint64_t       bytes       = 0;
    uint64_t       slab_offset = 0;
    const uint8_t* out_dev_ptr = nullptr;
};

// Both backends populate a single slab. Direct preads into the CPU alias.
// The CUDA reference path uses a double-buffered upload per worker.
bool alloc_and_upload_hot_regions(int fd, std::vector<HotUploadRegion>& regions,
                                  void*& out_slab_dev, size_t& out_slab_bytes, std::string& err) {
    out_slab_dev   = nullptr;
    out_slab_bytes = 0;
    if (regions.empty()) return true;

    constexpr uint64_t kAlign = kBasaltSectionAlign; // 2 MiB GPU large-page & TMA alignment
    uint64_t total_bytes = 0;
    for (auto& reg : regions) {
        if (reg.bytes == 0) continue;
        total_bytes = (total_bytes + kAlign - 1ULL) & ~(kAlign - 1ULL);
        reg.slab_offset = total_bytes;
        total_bytes += reg.bytes;
    }
    if (total_bytes == 0) return true;

    void* d_slab = nullptr;
    if (cudaMalloc(&d_slab, static_cast<size_t>(total_bytes)) != cudaSuccess || !d_slab) {
        (void)cudaGetLastError();
        err = "cudaMalloc failed for hot GPU weight slab (" + std::to_string(total_bytes >> 20) + " MiB)";
        return false;
    }

    for (auto& reg : regions) {
        if (reg.bytes > 0) {
            reg.out_dev_ptr = static_cast<const uint8_t*>(d_slab) + reg.slab_offset;
#ifdef POSIX_FADV_WILLNEED
            ::posix_fadvise(fd, static_cast<off_t>(reg.file_offset), static_cast<off_t>(reg.bytes), POSIX_FADV_WILLNEED);
#endif
        }
    }

    constexpr uint64_t kChunkBytes = 4ULL << 20; // 4 MiB DMA ring-buffer unit
    struct UploadJob {
        uint64_t file_off;
        uint8_t* dst_dev;
        size_t   len;
    };
    std::vector<UploadJob> jobs;
    jobs.reserve(static_cast<size_t>(total_bytes / kChunkBytes) + regions.size());
    for (const auto& reg : regions) {
        for (uint64_t off = 0; off < reg.bytes; off += kChunkBytes) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, reg.bytes - off));
            jobs.push_back(UploadJob{
                reg.file_offset + off,
                static_cast<uint8_t*>(d_slab) + reg.slab_offset + off,
                n
            });
        }
    }

    const unsigned hw_threads = std::max<unsigned>(1u, std::thread::hardware_concurrency());
    const unsigned n_threads  = static_cast<unsigned>(std::min<size_t>({20ULL, static_cast<size_t>(hw_threads), jobs.size()}));
#ifdef SF_DIRECT
    auto read_job = [fd](const UploadJob& job, uint8_t* dst) {
        for (size_t pos = 0; pos < job.len;) {
            auto rc = ::pread(fd, dst + pos, job.len - pos, static_cast<off_t>(job.file_off + pos));
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0) return false;
            pos += size_t(rc);
        }
        return true;
    };

    // On 620.85.02 a CPU mapping of a 31 GiB RM object alone took over 4 s.
    // The default Direct loader bounds the CPU mapping at 256 MiB. Each barrier
    // both publishes a full half and retires the GPU's previous read of the
    // other half. Keep participating after errors so no thread can be stranded.
    const char* stage = std::getenv("SF_DIRECT_STAGE_WEIGHTS");
    if ((!stage || std::strcmp(stage, "0") != 0) && total_bytes >= (256ULL << 20)) {
        constexpr size_t width = 32;
        constexpr size_t half = width * kChunkBytes;
        std::barrier ready(n_threads + 1);
        std::vector<std::jthread> workers;
        workers.reserve(n_threads);
        uint8_t* host = nullptr;
        void* alias = nullptr;
        if (cudaHostAlloc(&host, 2 * half, cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&alias, host, 0) == cudaSuccess) {
            std::atomic<bool> failed{false};
            const size_t rounds = (jobs.size() + width - 1) / width;
            auto worker = [&](size_t tid) {
                ready.arrive_and_wait();
                const size_t count = workers.size();
                for (size_t b = 0; b < rounds; ++b) {
                    for (size_t j = tid; j < width && b * width + j < jobs.size(); j += count) {
                        if (failed.load(std::memory_order_relaxed)) break;
                        if (!read_job(jobs[b * width + j], host + (b % 2) * half + j * kChunkBytes))
                            failed.store(true);
                    }
                    ready.arrive_and_wait();
                }
            };
            for (unsigned i = 0; i < n_threads; ++i) {
                try {
                    workers.emplace_back(worker, i);
                } catch (...) {
                    for (; i < n_threads; ++i) ready.arrive_and_drop();
                    break;
                }
            }
            if (workers.empty()) failed.store(true);
            ready.arrive_and_wait();
            uint64_t consumed = 0;
            for (size_t b = 0; b < rounds; ++b) {
                // Retire b-1 before the barrier lets readers refill it.
                if (consumed && gpu::wait_ticket(consumed) != cudaSuccess) failed.store(true);
                ready.arrive_and_wait();
                if (failed.load()) continue;
                const size_t end = std::min(jobs.size(), (b+1)*width);
                for (size_t i = b*width; i < end;) {
                    const auto& job = jobs[i];
                    auto* src = static_cast<uint8_t*>(alias) + (b%2)*half + (i%width)*kChunkBytes;
                    size_t bytes = job.len;
                    ++i;
                    while (i < end && jobs[i-1].len == kChunkBytes && jobs[i].dst_dev == job.dst_dev + bytes)
                        bytes += jobs[i++].len;
                    if (cudaMemcpyAsync(job.dst_dev, src, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                        failed.store(true);
                        break;
                    }
                }
                if (gpu::kick(&consumed) != cudaSuccess) failed.store(true);
            }
            workers.clear();
            if (cudaFreeHost(host) != cudaSuccess || failed.load()) {
                cudaFree(d_slab);
                err = "Staged weight upload failed";
                return false;
            }
            out_slab_dev = d_slab;
            out_slab_bytes = total_bytes;
            return true;
        }
        if (host) cudaFreeHost(host);
        (void)cudaGetLastError();
    }

    // Workers only access the CPU alias of a fresh slab. Published weight
    // pointers are relative to the independently reserved GPU address.
    if (auto* host = static_cast<uint8_t*>(gpu::upload_mapping(d_slab, total_bytes))) {
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        auto worker = [&] {
            while (!failed.load(std::memory_order_relaxed)) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                auto& job = jobs[i];
                auto* dst = host + (job.dst_dev - static_cast<uint8_t*>(d_slab));
                if (!read_job(job, dst)) failed.store(true);
            }
        };
        {
            std::vector<std::jthread> workers;
            for (unsigned i = 1; i < n_threads; ++i) {
                try { workers.emplace_back(worker); }
                catch (const std::system_error&) { break; }
            }
            worker();
        }
        if (gpu::finish_upload(d_slab) != cudaSuccess) {
            cudaFree(d_slab);
            err = "Failed to unmap weight upload alias";
            return false;
        }
        if (!failed.load()) {
            out_slab_dev = d_slab;
            out_slab_bytes = total_bytes;
            return true;
        }
    } else {
        (void)cudaGetLastError();
    }
#else
    const size_t pool_bytes   = static_cast<size_t>(n_threads) * 2ULL * static_cast<size_t>(kChunkBytes);

    void* h_pool = nullptr;
    if (cudaHostAlloc(&h_pool, pool_bytes, cudaHostAllocWriteCombined) == cudaSuccess && h_pool != nullptr) {
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);

        std::atomic<size_t> next_job{0};
        std::atomic<bool>   all_ok{true};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);

        for (unsigned ti = 0; ti < n_threads; ++ti) {
            workers.emplace_back([&, ti, cur_dev]() {
                if (cudaSetDevice(cur_dev) != cudaSuccess) { all_ok.store(false); return; }
                cudaStream_t st = nullptr;
                if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
                    all_ok.store(false);
                    return;
                }
                cudaEvent_t ev[2] = {nullptr, nullptr};
                if (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
                    if (ev[0]) cudaEventDestroy(ev[0]);
                    cudaStreamDestroy(st);
                    all_ok.store(false);
                    return;
                }

                uint8_t* stage[2] = {
                    static_cast<uint8_t*>(h_pool) + (static_cast<size_t>(ti) * 2ULL + 0ULL) * static_cast<size_t>(kChunkBytes),
                    static_cast<uint8_t*>(h_pool) + (static_cast<size_t>(ti) * 2ULL + 1ULL) * static_cast<size_t>(kChunkBytes)
                };

                int slot = 0;
                for (;;) {
                    if (!all_ok.load(std::memory_order_relaxed)) break;
                    const size_t jid = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (jid >= jobs.size()) break;
                    const UploadJob& jb = jobs[jid];

                    if (cudaEventSynchronize(ev[slot]) != cudaSuccess) {
                        all_ok.store(false);
                        break;
                    }

                    size_t   rem = jb.len;
                    uint64_t cur = jb.file_off;
                    uint8_t* dst = stage[slot];
                    while (rem > 0) {
                        const ssize_t r = ::pread(fd, dst, rem, static_cast<off_t>(cur));
                        if (r <= 0) {
                            all_ok.store(false);
                            break;
                        }
                        dst += static_cast<size_t>(r);
                        cur += static_cast<uint64_t>(r);
                        rem -= static_cast<size_t>(r);
                    }
                    if (!all_ok.load(std::memory_order_relaxed)) break;

                    if (cudaMemcpyAsync(jb.dst_dev, stage[slot], jb.len, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaEventRecord(ev[slot], st) != cudaSuccess) {
                        all_ok.store(false);
                        break;
                    }
                    slot ^= 1;
                }

                if (cudaStreamSynchronize(st) != cudaSuccess) all_ok.store(false);
                cudaEventDestroy(ev[0]);
                cudaEventDestroy(ev[1]);
                cudaStreamDestroy(st);
            });
        }
        for (auto& th : workers) th.join();
        cudaFreeHost(h_pool);

        if (all_ok.load()) {
            out_slab_dev   = d_slab;
            out_slab_bytes = static_cast<size_t>(total_bytes);
            return true;
        }
    } else {
        (void)cudaGetLastError();
    }

#endif
    // Fallback: synchronous cudaMemcpy from mmap
    for (const auto& reg : regions) {
        if (reg.bytes == 0) continue;
        if (cudaMemcpy(static_cast<uint8_t*>(d_slab) + reg.slab_offset, reg.mmap_src,
                       static_cast<size_t>(reg.bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(d_slab);
            (void)cudaGetLastError();
            err = "Failed to upload hot GPU weight slab";
            return false;
        }
    }
    out_slab_dev   = d_slab;
    out_slab_bytes = static_cast<size_t>(total_bytes);
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// BasaltPack Lifecycle
// ---------------------------------------------------------------------------

BasaltPack::~BasaltPack() {
    close();
}

BasaltPack::BasaltPack(BasaltPack&& o) noexcept {
    *this = std::move(o);
}

BasaltPack& BasaltPack::operator=(BasaltPack&& o) noexcept {
    if (this == &o) return *this;
    close();
    path_            = std::move(o.path_);
    fd_              = std::exchange(o.fd_, -1);
    mmap_base_       = std::exchange(o.mmap_base_, nullptr);
    file_bytes_      = std::exchange(o.file_bytes_, 0);
    version_         = std::exchange(o.version_, 0);
    gpu_mapped_      = std::exchange(o.gpu_mapped_, false);
    arch_            = std::move(o.arch_);
    chat_protocol_   = std::move(o.chat_protocol_);
    sections_        = std::move(o.sections_);
    section_idx_     = std::move(o.section_idx_);
    gguf_tensors_    = std::move(o.gguf_tensors_);
    dflash2_tensors_ = std::move(o.dflash2_tensors_);
    hc8_tensors_     = std::move(o.hc8_tensors_);
    mtp_tensors_     = std::move(o.mtp_tensors_);
    expert_layers_   = std::move(o.expert_layers_);
    reg_spans_       = std::move(o.reg_spans_);
    return *this;
}

void BasaltPack::close() {
    for (const auto& sp : reg_spans_) {
        if (sp.alloc_kind == 2 && sp.aligned_host != nullptr) {
            cudaFreeHost(sp.aligned_host);
        } else if (sp.alloc_kind == 1 && sp.aligned_dev != nullptr) {
            cudaFree(sp.aligned_dev);
        } else if (sp.alloc_kind == 0 && sp.aligned_host != nullptr) {
            cudaHostUnregister(sp.aligned_host);
            ::munmap(sp.aligned_host, sp.aligned_len);
        }
    }
    reg_spans_.clear();

    if (mmap_base_ != nullptr && file_bytes_ > 0) {
#ifdef SF_DIRECT
        if (gpu_mapped_) gpu::file_mapping(mmap_base_, file_bytes_, false);
#endif
        munmap(mmap_base_, static_cast<size_t>(file_bytes_));
    }
    mmap_base_  = nullptr;
    file_bytes_ = 0;

    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }

    version_       = 0;
    gpu_mapped_    = false;
    arch_.clear();
    chat_protocol_.clear();
    sections_.clear();
    section_idx_.clear();
    gguf_tensors_.clear();
    dflash2_tensors_.clear();
    hc8_tensors_.clear();
    mtp_tensors_.clear();
    expert_layers_.clear();
}

bool BasaltPack::register_section_gpu(SectionView& sec, std::string& err) {
    if (sec.bytes == 0) {
        sec.dev_ptr = sec.host_ptr;
        return true;
    }
    // Check Grace-Blackwell hardware coherent unified page tables (ATS / SMMU)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        err = "CUDA device unavailable for GPU mapping";
        return false;
    }
    int pageable_ats = 0;
    cudaDeviceGetAttribute(&pageable_ats, cudaDevAttrPageableMemoryAccess, dev);
    if (pageable_ats != 0) {
        // Zero-copy Grace-Blackwell NVLink-C2C unified virtual addressing: GPU reads PROT_READ mmap directly!
        sec.dev_ptr = sec.host_ptr;
        return true;
    }

    // Fallback for discrete PCIe GPUs without hardware ATS: CoW private mapping + cudaHostRegisterMapped
    const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uint64_t aligned_off = sec.file_offset & ~(static_cast<uint64_t>(page_sz) - 1ULL);
    const uint64_t delta = sec.file_offset - aligned_off;
    const size_t aligned_len = static_cast<size_t>((sec.bytes + delta + page_sz - 1) & ~(static_cast<uint64_t>(page_sz) - 1ULL));

    void* cow = ::mmap(nullptr, aligned_len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd_, static_cast<off_t>(aligned_off));
    if (cow != MAP_FAILED) {
        if (cudaHostRegister(cow, aligned_len, cudaHostRegisterMapped) == cudaSuccess) {
            void* dptr = nullptr;
            if (cudaHostGetDevicePointer(&dptr, cow, 0) == cudaSuccess) {
                sec.dev_ptr = static_cast<const uint8_t*>(dptr) + delta;
                reg_spans_.push_back(RegisteredSpan{cow, aligned_len, dptr, 0});
                return true;
            }
            cudaHostUnregister(cow);
        }
        ::munmap(cow, aligned_len);
    }

    // Ultimate fallback: direct cudaMalloc ring-buffer upload
    std::vector<HotUploadRegion> regs(1);
    regs[0].file_offset = sec.file_offset;
    regs[0].mmap_src    = sec.host_ptr;
    regs[0].bytes       = sec.bytes;
    void*  d_buf        = nullptr;
    size_t slab_bytes   = 0;
    if (!alloc_and_upload_hot_regions(fd_, regs, d_buf, slab_bytes, err)) {
        return false;
    }
    reg_spans_.push_back(RegisteredSpan{nullptr, slab_bytes, d_buf, 1});
    sec.dev_ptr = regs[0].out_dev_ptr;
    return true;
}

bool BasaltPack::open(const std::string& path, std::string& err, const PackOpenOptions& opts) {
    close();
    path_ = path;

    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
        err = "Cannot open .basalt file: " + path;
        return false;
    }

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kBasaltHeaderBytes)) {
        err = "Invalid or truncated .basalt file (< 64 KiB header): " + path;
        close();
        return false;
    }
    const uint64_t actual_bytes = static_cast<uint64_t>(st.st_size);

    void* mapped = ::mmap(nullptr, static_cast<size_t>(actual_bytes), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        err = "mmap(PROT_READ) failed on " + path;
        close();
        return false;
    }
    mmap_base_  = static_cast<uint8_t*>(mapped);
    file_bytes_ = actual_bytes;

    // 1. Validate 64 KiB BASALTMF Header & Section Directory
    BasaltFileHeader hdr{};
    std::memcpy(&hdr, mmap_base_, sizeof(hdr));
    if (std::memcmp(hdr.magic, kBasaltMagic, 8) != 0) {
        err = "Bad magic (expected BASALTMF) in " + path;
        close();
        return false;
    }
    if (hdr.version != kBasaltVersionV2 && hdr.version != kBasaltVersionV3) {
        err = "Unsupported .basalt version " + std::to_string(hdr.version);
        close();
        return false;
    }
    if (hdr.part != 0 || hdr.extra_parts != 0) {
        err = "Multi-part .basalt archives are not supported in single-file UMA mode";
        close();
        return false;
    }
    if (hdr.file_bytes != actual_bytes) {
        err = "Header file_bytes (" + std::to_string(hdr.file_bytes) + ") != actual size (" + std::to_string(actual_bytes) + ")";
        close();
        return false;
    }
    if (hdr.n_sections == 0 || hdr.n_sections > kBasaltMaxSections ||
        sizeof(BasaltFileHeader) + static_cast<size_t>(hdr.n_sections) * sizeof(BasaltSectionEntry) > kBasaltHeaderBytes) {
        err = "Invalid section count in .basalt header: " + std::to_string(hdr.n_sections);
        close();
        return false;
    }
    version_ = hdr.version;

    sections_.reserve(hdr.n_sections);
    for (uint32_t i = 0; i < hdr.n_sections; ++i) {
        BasaltSectionEntry se{};
        std::memcpy(&se, mmap_base_ + sizeof(BasaltFileHeader) + static_cast<size_t>(i) * sizeof(BasaltSectionEntry), sizeof(se));

        SectionView sv;
        const size_t nlen = strnlen(se.name, sizeof(se.name));
        sv.name.assign(se.name, nlen);
        sv.file_offset = se.offset;
        sv.bytes       = se.bytes;
        std::memcpy(sv.sha256, se.sha256, 32);

        if (sv.name.empty()) {
            err = "Empty section name at index " + std::to_string(i);
            close();
            return false;
        }
        if (se.part != 0 || (sv.file_offset % kBasaltSectionAlign) != 0 ||
            sv.file_offset < kBasaltHeaderBytes || sv.file_offset > actual_bytes ||
            sv.bytes > actual_bytes - sv.file_offset) {
            err = "Misaligned or out-of-bounds section '" + sv.name + "'";
            close();
            return false;
        }
        if (section_idx_.count(sv.name)) {
            err = "Duplicate section '" + sv.name + "'";
            close();
            return false;
        }

        sv.host_ptr = mmap_base_ + sv.file_offset;
        sv.dev_ptr  = nullptr;

        // Advise hugepages for large weight sections (> 16 MiB)
        if (sv.bytes >= (16ULL << 20)) {
#ifdef MADV_HUGEPAGE
            ::madvise(const_cast<uint8_t*>(sv.host_ptr), static_cast<size_t>(sv.bytes), MADV_HUGEPAGE);
#endif
            if (opts.prefault_weights) {
                ::madvise(const_cast<uint8_t*>(sv.host_ptr), static_cast<size_t>(sv.bytes), MADV_WILLNEED);
            }
        }

        section_idx_[sv.name] = sections_.size();
        sections_.push_back(std::move(sv));
    }

    // Verify no overlapping sections
    {
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(sections_.size());
        for (const auto& s : sections_) spans.emplace_back(s.file_offset, s.bytes);
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].first < spans[i - 1].first + spans[i - 1].second) {
                err = "Overlapping sections detected in .basalt directory";
                close();
                return false;
            }
        }
    }

    // 2. Zero-Copy GPU Mapping of Sections (instantaneous via Grace-Blackwell ATS)
    if (opts.map_to_gpu) {
        for (auto& s : sections_) {
            const bool is_vis = (s.name.rfind("vision/", 0) == 0);
            const bool is_mtp = (s.name.rfind("mtp/", 0) == 0);
            const bool is_tok = (s.name.rfind("tokenizer/", 0) == 0);
            if (is_tok || s.name == "meta" || s.name == "dense.index" || s.name == "experts.layout" ||
                s.name == "mtp/dense.index" || (is_vis && !opts.include_vision) || (is_mtp && !opts.include_mtp)) {
                continue;
            }
            if (!register_section_gpu(s, err)) {
                close();
                return false;
            }
        }
#ifdef SF_DIRECT
        if (gpu::file_mapping(mmap_base_, file_bytes_, true) != cudaSuccess) {
            err = "Failed to record GPU-readable pack";
            close();
            return false;
        }
#endif
        gpu_mapped_ = true;
    }

    // 3. Parse `meta` JSON (gguf_kv, 902 gguf tensors, 81 dflash2 tensors)
    const SectionView* sec_meta = find_section("meta");
    if (!sec_meta) {
        err = "Missing required 'meta' section";
        close();
        return false;
    }
    JVal meta_root;
    {
        FastJsonParser jp{reinterpret_cast<const char*>(sec_meta->host_ptr),
                          reinterpret_cast<const char*>(sec_meta->host_ptr + sec_meta->bytes), {}};
        if (!jp.parse_value(meta_root) || meta_root.kind != JVal::Kind::Obj) {
            err = "Failed to parse 'meta' JSON: " + jp.err;
            close();
            return false;
        }
    }

    if (const JVal* kv = meta_root.get("gguf_kv")) {
        if (const JVal* a = kv->get("general.architecture"); a && a->kind == JVal::Kind::Str) arch_ = a->s;
        if (const JVal* cp = kv->get("tokenizer.chat_protocol"); cp && cp->kind == JVal::Kind::Str) chat_protocol_ = cp->s;
    }

    // Optional promotion of hot active sections into 250.4 GB/s native GPU large-page cudaMalloc slabs!
    // On Grace-Blackwell N1X, cudaMalloc slabs deliver 250.4 GB/s vs 126.9 GB/s on 4K host ATS pages (2.0x speedup!),
    // while keeping the 11.52 GB sparse PLE table on 0-ms zero-copy ATS!
    const uint8_t* gguf_hot_dev_slab = nullptr;
    uint64_t       gguf_hot_end      = 0;

    if (const JVal* jt = meta_root.get("tensors"); jt && jt->kind == JVal::Kind::Obj) {
        // Compute hot non-PLE prefix of `gguf` section
        uint64_t max_non_ple = 0;
        uint64_t ple_off     = std::numeric_limits<uint64_t>::max();
        for (const auto& [tname, tval] : jt->obj) {
            const JVal* jsec = tval.get("section");
            const std::string sname = (jsec && jsec->kind == JVal::Kind::Str) ? jsec->s : "gguf";
            if (sname != "gguf") continue;
            const uint64_t off = tval.get("offset") ? tval.get("offset")->as_u64() : 0;
            const uint64_t nb  = tval.get("bytes")  ? tval.get("bytes")->as_u64()  : 0;
            if (tname == "per_layer_token_embd.weight") {
                ple_off = off;
            } else {
                max_non_ple = std::max(max_non_ple, off + nb);
            }
        }

        if (opts.map_to_gpu && (opts.promote_dense_to_device || opts.promote_experts_to_device)) {
            // Pack all promoted sections into a single 2 MiB-aligned slab.
            struct PendingRegion {
                int      tag;       // 0 = gguf_hot, 1 = section index
                size_t   sec_idx;
                uint64_t file_off;
                const uint8_t* mmap_src;
                uint64_t bytes;
            };
            std::vector<PendingRegion> pending;

            if (opts.promote_dense_to_device) {
                const SectionView* sec_gg = find_section("gguf");
                bool promote_full_gguf = false;
                if (sec_gg && opts.promote_ple_to_device && std::getenv("SF_PLE_ON_HOST") == nullptr) {
                    size_t avail_b = 0;
                    if (FILE* mem = std::fopen("/proc/meminfo", "r")) {
                        char mline[256];
                        size_t kib = 0;
                        while (std::fgets(mline, sizeof(mline), mem)) {
                            if (std::sscanf(mline, "MemAvailable: %zu kB", &kib) == 1) {
                                avail_b = kib * 1024ULL;
                                break;
                            }
                        }
                        std::fclose(mem);
                    }
                    if (avail_b == 0) {
                        size_t free_b = 0, total_b = 0;
                        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) avail_b = free_b;
                    }
                    // On 128 GiB Spark N1X (~109 GiB available before load), promoting the full 13.56 GiB
                    // `gguf` section (including 10.73 GiB PLE) into 2-MiB GPU large pages eliminates 100%
                    // of runtime 4 KiB ATS page faults and turns `prime_ple()` into a 0-ns no-op!
                    if (avail_b >= (68ULL << 30)) {
                        promote_full_gguf = true;
                    }
                }
                if (sec_gg && promote_full_gguf && sec_gg->bytes > 0) {
                    pending.push_back(PendingRegion{0, 0, sec_gg->file_offset, sec_gg->host_ptr, sec_gg->bytes});
                } else if (sec_gg && max_non_ple > 0 && max_non_ple <= ple_off && max_non_ple <= sec_gg->bytes) {
                    pending.push_back(PendingRegion{0, 0, sec_gg->file_offset, sec_gg->host_ptr, max_non_ple});
                }
                // A cold MTP root touches unrelated Q2 expert pages. Put its
                // small dense and expert sections in the same large-page
                // upload as the target only when the drafter was requested.
                for (const char* sname : {"hc8", "dflash2", "mtp/dense", "mtp/experts"}) {
                    if (!opts.include_mtp && std::string_view(sname).starts_with("mtp/")) continue;
                    auto it = section_idx_.find(sname);
                    if (it != section_idx_.end() && sections_[it->second].bytes > 0) {
                        const SectionView& sv = sections_[it->second];
                        pending.push_back(PendingRegion{1, it->second, sv.file_offset, sv.host_ptr, sv.bytes});
                    }
                }
            }
            if (opts.promote_experts_to_device) {
                auto it = section_idx_.find("experts");
                if (it != section_idx_.end() && sections_[it->second].bytes > 0) {
                    const SectionView& sv = sections_[it->second];
                    pending.push_back(PendingRegion{1, it->second, sv.file_offset, sv.host_ptr, sv.bytes});
                }
            }

            if (!pending.empty()) {
                std::vector<HotUploadRegion> regs(pending.size());
                for (size_t i = 0; i < pending.size(); ++i) {
                    regs[i].file_offset = pending[i].file_off;
                    regs[i].mmap_src    = pending[i].mmap_src;
                    regs[i].bytes       = pending[i].bytes;
                }
                void*  d_slab     = nullptr;
                size_t slab_bytes = 0;
                std::string uerr;
                if (alloc_and_upload_hot_regions(fd_, regs, d_slab, slab_bytes, uerr)) {
                    reg_spans_.push_back(RegisteredSpan{nullptr, slab_bytes, d_slab, 1});
                    for (size_t i = 0; i < pending.size(); ++i) {
                        if (pending[i].tag == 0) {
                            gguf_hot_dev_slab = regs[i].out_dev_ptr;
                            gguf_hot_end      = pending[i].bytes;
                        } else {
                            sections_[pending[i].sec_idx].dev_ptr = regs[i].out_dev_ptr;
                        }
                    }
                }
            }
        }

        // Populate `gguf_tensors_`
        gguf_tensors_.reserve(jt->obj.size());
        for (const auto& [tname, tval] : jt->obj) {
            TensorMeta tm;
            tm.name = tname;
            const JVal* jsec = tval.get("section");
            tm.section = (jsec && jsec->kind == JVal::Kind::Str) ? jsec->s : "gguf";
            const SectionView* target_sec = find_section(tm.section);
            if (!target_sec) {
                err = "Tensor '" + tname + "' references missing section '" + tm.section + "'";
                close();
                return false;
            }
            const JVal* jtid = tval.get("type_id");
            const JVal* jty  = tval.get("type");
            tm.raw_type_id   = jtid ? static_cast<uint32_t>(jtid->as_u64()) : 0;
            tm.dtype         = parse_dtype_str((jty && jty->kind == JVal::Kind::Str) ? jty->s : "", tm.raw_type_id, jtid != nullptr);
            tm.rel_offset    = tval.get("offset") ? tval.get("offset")->as_u64() : 0;
            tm.bytes         = tval.get("bytes")  ? tval.get("bytes")->as_u64()  : 0;

            if (const JVal* jsh = tval.get("shape"); jsh && jsh->kind == JVal::Kind::Arr) {
                if (jsh->arr.empty() || jsh->arr.size() > 4) {
                    err = "Tensor '" + tname + "' has invalid shape rank";
                    close();
                    return false;
                }
                tm.n_dims = static_cast<int>(jsh->arr.size());
                for (int d = 0; d < tm.n_dims; ++d) tm.shape[d] = jsh->arr[static_cast<size_t>(d)].as_i64();
            }

            if (tm.rel_offset > target_sec->bytes || tm.bytes > target_sec->bytes - tm.rel_offset) {
                err = "Tensor '" + tname + "' out of bounds in section '" + tm.section + "'";
                close();
                return false;
            }
            tm.host_ptr = target_sec->host_ptr + tm.rel_offset;
            if (tm.section == "gguf" && gguf_hot_dev_slab != nullptr && tm.rel_offset + tm.bytes <= gguf_hot_end) {
                tm.dev_ptr = gguf_hot_dev_slab + tm.rel_offset;
            } else {
                tm.dev_ptr = target_sec->dev_ptr ? (target_sec->dev_ptr + tm.rel_offset) : nullptr;
            }
            gguf_tensors_.emplace(tm.name, std::move(tm));
        }
    }

    // 4. Parse `meta.dflash2.tensors` (81 tensors in `dflash2` section)
    if (const JVal* jdf = meta_root.get("dflash2"); jdf && jdf->kind == JVal::Kind::Obj) {
        const SectionView* sec_df = find_section("dflash2");
        const JVal* jdt = jdf->get("tensors");
        if (!sec_df || !jdt || jdt->kind != JVal::Kind::Obj) {
            err = "meta.dflash2 present but 'dflash2' section or tensor map missing";
            close();
            return false;
        }
        dflash2_tensors_.reserve(jdt->obj.size());
        for (const auto& [tname, tval] : jdt->obj) {
            TensorMeta tm;
            tm.name       = tname;
            tm.section    = "dflash2";
            const JVal* jty = tval.get("type");
            tm.dtype      = parse_dtype_str((jty && jty->kind == JVal::Kind::Str) ? jty->s : "BF16", 30, false);
            tm.rel_offset = tval.get("offset") ? tval.get("offset")->as_u64() : 0;
            tm.bytes      = tval.get("bytes")  ? tval.get("bytes")->as_u64()  : 0;
            if (const JVal* jsc = tval.get("scale"); jsc && (jsc->kind == JVal::Kind::Float || jsc->kind == JVal::Kind::Int)) {
                tm.scale     = static_cast<float>(jsc->as_f64(1.0));
                tm.has_scale = true;
            }
            if (const JVal* jsh = tval.get("shape"); jsh && jsh->kind == JVal::Kind::Arr) {
                if (jsh->arr.empty() || jsh->arr.size() > 4) {
                    err = "dflash2 tensor '" + tname + "' has invalid shape rank";
                    close();
                    return false;
                }
                tm.n_dims = static_cast<int>(jsh->arr.size());
                for (int d = 0; d < tm.n_dims; ++d) tm.shape[d] = jsh->arr[static_cast<size_t>(d)].as_i64();
            }
            if (tm.rel_offset > sec_df->bytes || tm.bytes > sec_df->bytes - tm.rel_offset) {
                err = "dflash2 tensor '" + tname + "' out of bounds";
                close();
                return false;
            }
            tm.host_ptr = sec_df->host_ptr + tm.rel_offset;
            tm.dev_ptr  = sec_df->dev_ptr ? (sec_df->dev_ptr + tm.rel_offset) : nullptr;
            dflash2_tensors_.emplace(tm.name, std::move(tm));
        }
    }

    // 5. Parse `hc8` Binary Table (`BASALTH8` v1, 250 entries)
    if (const SectionView* sec_hc8 = find_section("hc8")) {
        if (sec_hc8->bytes < sizeof(Hc8FileHeader)) {
            err = "hc8 section smaller than 16B header";
            close();
            return false;
        }
        Hc8FileHeader hh{};
        std::memcpy(&hh, sec_hc8->host_ptr, sizeof(hh));
        if (std::memcmp(hh.magic, kHc8Magic, 8) != 0 || hh.version != kHc8Version || hh.n_entries > 4096 ||
            sizeof(Hc8FileHeader) + static_cast<uint64_t>(hh.n_entries) * sizeof(Hc8FileEntry) > sec_hc8->bytes) {
            err = "Malformed BASALTH8 header in hc8 section";
            close();
            return false;
        }
        hc8_tensors_.reserve(hh.n_entries);
        for (uint32_t i = 0; i < hh.n_entries; ++i) {
            Hc8FileEntry he{};
            std::memcpy(&he, sec_hc8->host_ptr + sizeof(Hc8FileHeader) + static_cast<size_t>(i) * sizeof(Hc8FileEntry), sizeof(he));
            Hc8TensorView hv;
            hv.name.assign(he.name, strnlen(he.name, sizeof(he.name)));
            hv.rows       = he.rows;
            hv.cols       = he.cols;
            hv.srow       = he.srow;
            hv.rel_offset = he.offset;
            hv.bytes      = he.bytes;

            const uint64_t code_bytes  = static_cast<uint64_t>(hv.rows) * static_cast<uint64_t>(hv.cols);
            const uint64_t scale_bytes = static_cast<uint64_t>(hv.rows) * static_cast<uint64_t>(hv.srow) * 2ULL;
            if (hv.cols % 32 != 0 || hv.srow < hv.cols / 32 || code_bytes + scale_bytes != hv.bytes ||
                hv.rel_offset > sec_hc8->bytes || hv.bytes > sec_hc8->bytes - hv.rel_offset) {
                err = "Malformed or out-of-bounds hc8 entry '" + hv.name + "'";
                close();
                return false;
            }
            hv.host_codes  = reinterpret_cast<const int8_t*>(sec_hc8->host_ptr + hv.rel_offset);
            hv.host_scales = reinterpret_cast<const uint16_t*>(sec_hc8->host_ptr + hv.rel_offset + code_bytes);
            if (sec_hc8->dev_ptr) {
                hv.dev_codes  = reinterpret_cast<const int8_t*>(sec_hc8->dev_ptr + hv.rel_offset);
                hv.dev_scales = reinterpret_cast<const uint16_t*>(sec_hc8->dev_ptr + hv.rel_offset + code_bytes);
            }
            hc8_tensors_.emplace(hv.name, std::move(hv));
        }
    }

    // 6. Parse `experts.layout` (40 layers x 256 NVFP4 experts in `experts` section)
    if (const SectionView* sec_el = find_section("experts.layout")) {
        const SectionView* sec_exp = find_section("experts");
        if (!sec_exp) {
            err = "experts.layout present without 'experts' section";
            close();
            return false;
        }
        std::string txt(reinterpret_cast<const char*>(sec_el->host_ptr), static_cast<size_t>(sec_el->bytes));
        std::istringstream iss(txt);
        std::string line;
        int parsed_n_exp = kNumExperts;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                size_t p = line.find("(n_expert ");
                if (p != std::string::npos) {
                    parsed_n_exp = std::atoi(line.c_str() + p + 10);
                }
                continue;
            }
            std::istringstream ls(line);
            int l = -1, gu = 0, dt = 0;
            uint64_t off = 0, blob = 0;
            if (!(ls >> l >> gu >> dt >> off >> blob)) {
                err = "Malformed line in experts.layout: " + line;
                close();
                return false;
            }
            const uint64_t layer_sz = static_cast<uint64_t>(parsed_n_exp) * blob;
            if (l < 0 || off > sec_exp->bytes || layer_sz > sec_exp->bytes - off) {
                err = "Out-of-bounds layer " + std::to_string(l) + " in experts.layout";
                close();
                return false;
            }
            if (static_cast<size_t>(l) >= expert_layers_.size()) {
                expert_layers_.resize(static_cast<size_t>(l) + 1);
            }
            ExpertLayerLayout el;
            el.layer      = l;
            el.gu_type    = gu;
            el.d_type     = dt;
            el.n_experts  = parsed_n_exp;
            el.rel_offset = off;
            el.blob_bytes = blob;
            el.host_base  = sec_exp->host_ptr + off;
            el.dev_base   = sec_exp->dev_ptr ? (sec_exp->dev_ptr + off) : nullptr;
            expert_layers_[static_cast<size_t>(l)] = el;
        }
    }

    // 7. Parse `mtp/dense.index` (optional 29 tensors in `mtp/dense`)
    if (const SectionView* sec_mi = find_section("mtp/dense.index")) {
        const SectionView* sec_md = find_section("mtp/dense");
        if (sec_md) {
            std::string txt(reinterpret_cast<const char*>(sec_mi->host_ptr), static_cast<size_t>(sec_mi->bytes));
            std::istringstream iss(txt);
            std::string line;
            while (std::getline(iss, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream ls(line);
                std::string name, tystr;
                int64_t r = 0, c = 0;
                uint64_t off = 0, nb = 0;
                if (!(ls >> name >> tystr >> r >> c >> off >> nb)) continue;
                if (off > sec_md->bytes || nb > sec_md->bytes - off) {
                    err = "Out-of-bounds tensor '" + name + "' in mtp/dense.index";
                    close();
                    return false;
                }
                TensorMeta tm;
                tm.name       = name;
                tm.section    = "mtp/dense";
                tm.dtype      = parse_dtype_str(tystr, 0, false);
                tm.n_dims     = 2;
                tm.shape[0]   = r;
                tm.shape[1]   = c;
                tm.rel_offset = off;
                tm.bytes      = nb;
                tm.host_ptr   = sec_md->host_ptr + off;
                tm.dev_ptr    = sec_md->dev_ptr ? (sec_md->dev_ptr + off) : nullptr;
                mtp_tensors_.emplace(tm.name, std::move(tm));
            }
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Lookup Helpers
// ---------------------------------------------------------------------------

const SectionView* BasaltPack::find_section(std::string_view name) const {
    auto it = section_idx_.find(std::string(name));
    return it == section_idx_.end() ? nullptr : &sections_[it->second];
}

std::string_view BasaltPack::section_string(std::string_view name) const {
    const SectionView* s = find_section(name);
    if (!s || !s->host_ptr) return {};
    return std::string_view(reinterpret_cast<const char*>(s->host_ptr), static_cast<size_t>(s->bytes));
}

const TensorMeta* BasaltPack::find_gguf_tensor(const std::string& name) const {
    auto it = gguf_tensors_.find(name);
    return it == gguf_tensors_.end() ? nullptr : &it->second;
}

const TensorMeta* BasaltPack::find_dflash2_tensor(const std::string& name) const {
    auto it = dflash2_tensors_.find(name);
    return it == dflash2_tensors_.end() ? nullptr : &it->second;
}

const Hc8TensorView* BasaltPack::find_hc8_tensor(const std::string& name) const {
    auto it = hc8_tensors_.find(name);
    return it == hc8_tensors_.end() ? nullptr : &it->second;
}

const TensorMeta* BasaltPack::find_mtp_tensor(const std::string& name) const {
    auto it = mtp_tensors_.find(name);
    return it == mtp_tensors_.end() ? nullptr : &it->second;
}

} // namespace sf
