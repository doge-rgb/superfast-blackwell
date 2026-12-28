#include "tower.hpp"
#include "encoder_cpu.hpp"
#include "../frontend/digest.hpp"
#include <algorithm>
#include <cstdlib>
#include <list>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

namespace sf::vision {
void project(const float*, const uint16_t*, float*, int, int, int, cudaStream_t);
namespace {
void checked(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
struct Buffer {
    void* data = nullptr;
    ~Buffer() { if (data) cudaFree(data); }
    void allocate(size_t n) { checked(cudaMalloc(&data,n)); }
};
struct Products {
    const SectionView& section;
    cudaStream_t stream;
    Buffer weights, x, y;
};
thread_local Products* current = nullptr;

using Digest = std::array<unsigned char,32>;
struct FeatureKey {
    Digest model, patches;
    int w, h;
    bool operator==(const FeatureKey&) const = default;
};

// Never identify a pack by a mapping address, which can be reused on reload.
// Include the file generation in addition to the pack's section digests.
bool cache_identity(const BasaltPack& pack, const SectionView& projector, Digest& id) {
    const char* opt = std::getenv("SF_MEDIA_CACHE");
    if (!opt || std::string_view(opt) != "1") return false;
    struct stat st{};
    if (::stat(pack.path().c_str(), &st) || !S_ISREG(st.st_mode) ||
        uint64_t(st.st_size) != pack.file_bytes()) return false;
    auto present = [](const SectionView& s) {
        return std::any_of(std::begin(s.sha256), std::end(s.sha256), [](auto b){ return b != 0; });
    };
    const auto* model = pack.find_section("gguf");
    if (!model || !present(*model) || !present(projector)) return false;
    const uint64_t generation[] = {st.st_dev, st.st_ino, uint64_t(st.st_ctim.tv_sec),
                                   uint64_t(st.st_ctim.tv_nsec), pack.file_bytes()};
    std::string identity(reinterpret_cast<const char*>(generation), sizeof generation);
    for (const auto& sec : pack.sections()) {
        identity.append(sec.name).push_back('\0');
        identity.append(reinterpret_cast<const char*>(sec.sha256), sizeof sec.sha256);
        identity.append(reinterpret_cast<const char*>(&sec.bytes), sizeof sec.bytes);
    }
    id = sha256(identity);
    return true;
}

// Position-independent host features only. Do not pin an engine, stream or
// mmap, or carry a previous prompt's Span::start across a cache hit.
class FeatureCache {
    struct Entry { FeatureKey key; std::vector<float> rows; };
    static constexpr size_t limit = (64u << 20) / sizeof(float);
    std::list<Entry> entries;
    size_t floats = 0;
    std::mutex mutex;
public:
    bool get(const FeatureKey& key, std::vector<float>& rows) {
        std::lock_guard lock(mutex);
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->key != key) continue;
            rows = it->rows;
            entries.splice(entries.begin(), entries, it);
            return true;
        }
        return false;
    }
    void put(const FeatureKey& key, const std::vector<float>& rows) {
        if (rows.size() > limit) return;
        std::lock_guard lock(mutex);
        for (const auto& entry : entries) if (entry.key == key) return;
        while (entries.size() >= 32 || floats + rows.size() > limit) {
            floats -= entries.back().rows.size();
            entries.pop_back();
        }
        entries.push_front({key, rows});
        floats += rows.size();
    }
};
FeatureCache& features() {
    static FeatureCache cache;
    return cache;
}
}

// Called only on the engine thread. The CPU performs the spatial transforms,
// normalization and attention, the Direct queue runs the large BF16 products.
void gemm_bf16w(const float* x, const uint16_t* w, float* y, int m, int n, int k, int, bool) {
    auto& c = *current;
    size_t offset = reinterpret_cast<uintptr_t>(w) - reinterpret_cast<uintptr_t>(c.section.host_ptr);
    if (offset > c.section.bytes || size_t(n)*k*2 > c.section.bytes-offset ||
        n%8 || k%16 || n>4608 || k>4608) throw std::runtime_error("invalid vision projection");
    auto* weights = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(c.weights.data)+offset);
    checked(cudaMemcpyAsync(c.x.data,x,size_t(m)*k*4,cudaMemcpyHostToDevice,c.stream));
    project(static_cast<float*>(c.x.data),weights,static_cast<float*>(c.y.data),m,n,k,c.stream);
    checked(cudaMemcpyAsync(y,c.y.data,size_t(m)*n*4,cudaMemcpyDeviceToHost,c.stream));
    checked(cudaStreamSynchronize(c.stream));
}

bool encode(const BasaltPack& pack,const std::vector<VisionFrame>& frames,cudaStream_t stream,
            std::vector<Span>& out,std::string& err) {
    try {
        const auto* sec=pack.find_section("vision/mmproj");
        if(!sec || !sec->host_ptr) throw std::runtime_error("missing vision/mmproj");
        size_t max_patches=0;
        for(const auto& f:frames) {
            if(f.w<=0||f.h<=0||f.w%32||f.h%32||f.start<0||f.patches.size()!=size_t(f.w)*f.h*3)
                throw std::runtime_error("invalid vision frame");
            max_patches=std::max(max_patches,f.patches.size()/768);
        }
        FeatureKey key{};
        const bool cache = cache_identity(pack,*sec,key.model);
        Mmproj mp;
        CpuEncoder vit;
        Products ctx{*sec,stream,{},{},{}};
        for(const auto& f:frames) {
            Span& span=out.emplace_back();
            span.start=f.start;
            if(cache) {
                key.w=f.w;
                key.h=f.h;
                key.patches=sha256({reinterpret_cast<const char*>(f.patches.data()),
                                    f.patches.size()*sizeof(float)});
                if(features().get(key,span.rows)) continue;
            }
            if(!ctx.weights.data) {
                if(!mp.open(sec->host_ptr,sec->bytes,err)||!vit.init(mp,12,true,false,err)) return false;
                if(mp.hp().proj!=2048) throw std::runtime_error("unexpected vision output width");
                ctx.weights.allocate(sec->bytes);
                ctx.x.allocate(max_patches*4608*4);
                ctx.y.allocate(max_patches*4608*4);
                checked(cudaMemcpyAsync(ctx.weights.data,sec->host_ptr,sec->bytes,cudaMemcpyHostToDevice,stream));
                current=&ctx;
            }
            if(!vit.encode(f.patches,{f.w,f.h},span.rows)||span.rows.size()!=size_t(f.w/32)*(f.h/32)*2048)
                throw std::runtime_error("vision encoder failed");
            if(cache) features().put(key,span.rows);
        }
        current=nullptr;
        return true;
    } catch(const std::exception& e) {current=nullptr;err=e.what();return false;}
}
}
