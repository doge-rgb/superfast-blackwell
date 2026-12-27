#pragma once
// include/sf_pack.hpp — Zero-Copy UMA .basalt (BASALTMF v2/v3) Reader & Device Mapper

#include "sf_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sf {

#pragma pack(push, 1)
struct BasaltFileHeader {
    char     magic[8];       // "BASALTMF"
    uint32_t version;        // 2 or 3
    uint32_t n_sections;     // 18 in Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt
    uint64_t file_bytes;
    uint8_t  part;           // 0
    uint8_t  extra_parts;    // 0
    uint8_t  reserved[6];
    uint8_t  pack_id[32];
};
static_assert(sizeof(BasaltFileHeader) == 64, "BasaltFileHeader must be 64 bytes");

struct BasaltSectionEntry {
    char     name[64];       // NUL-terminated UTF-8
    uint64_t offset;         // 2 MiB aligned
    uint64_t bytes;
    uint8_t  sha256[32];
    uint8_t  part;           // 0
    uint8_t  reserved[15];
};
static_assert(sizeof(BasaltSectionEntry) == 128, "BasaltSectionEntry must be 128 bytes");

struct Hc8FileHeader {
    char     magic[8];       // "BASALTH8"
    uint32_t version;        // 1
    uint32_t n_entries;      // 250
};
static_assert(sizeof(Hc8FileHeader) == 16, "Hc8FileHeader must be 16 bytes");

struct Hc8FileEntry {
    char     name[128];
    uint32_t rows;
    uint32_t cols;
    uint32_t srow;           // fp16 scale stride per row (>= cols / 32)
    uint32_t reserved;
    uint64_t offset;         // relative to start of hc8 section
    uint64_t bytes;          // rows * cols + rows * srow * 2
};
static_assert(sizeof(Hc8FileEntry) == 160, "Hc8FileEntry must be 160 bytes");
#pragma pack(pop)

// Describes a section inside the memory-mapped .basalt file
struct SectionView {
    std::string    name;
    uint64_t       file_offset = 0;
    uint64_t       bytes       = 0;
    uint8_t        sha256[32]  = {};
    const uint8_t* host_ptr    = nullptr;
    const uint8_t* dev_ptr     = nullptr;   // zero-copy GPU unified-memory pointer (when GPU mapping enabled)
};

// Describes a tensor inside `gguf` (via meta.tensors) or `dflash2` (via meta.dflash2.tensors) or `mtp/dense`
struct TensorMeta {
    std::string          name;
    std::string          section;       // "gguf", "dflash2", "hc8", "mtp/dense", etc.
    TensorDType          dtype          = TensorDType::F32;
    uint32_t             raw_type_id    = 0;
    int                  n_dims         = 0;
    int64_t              shape[4]       = {1, 1, 1, 1}; // shape as recorded in meta JSON: GGUF uses [ne0(cols), ne1(rows)]; dflash2 uses [rows, cols]
    uint64_t             rel_offset     = 0;            // byte offset within `section`
    uint64_t             bytes          = 0;
    float                scale          = 1.0f;         // global FP32 tensor scale (for dflash2 NVFP4_PLANES)
    bool                 has_scale      = false;
    const uint8_t*       host_ptr       = nullptr;
    const uint8_t*       dev_ptr        = nullptr;

    int64_t numel() const noexcept {
        int64_t n = 1;
        for (int i = 0; i < n_dims; ++i) n *= shape[i];
        return n_dims > 0 ? n : 0;
    }
};

// Describes one INT8 Hyper-Connection matrix in the `hc8` section
struct Hc8TensorView {
    std::string     name;
    uint32_t        rows       = 0;
    uint32_t        cols       = 0;
    uint32_t        srow       = 0;       // scale elements per row (fp16, 1 per 32 cols; note srow=256 EVEN for rows=8192,cols=256? No: srow=8 for cols=256, 256 for cols=8192)
    uint64_t        rel_offset = 0;
    uint64_t        bytes      = 0;
    const int8_t*   host_codes = nullptr; // [rows, cols]
    const uint16_t* host_scales= nullptr; // [rows, srow] fp16 bits, at codes + rows*cols
    const int8_t*   dev_codes  = nullptr;
    const uint16_t* dev_scales = nullptr;
};

// Describes one layer's routed experts in the `experts` section
struct ExpertLayerLayout {
    int            layer       = 0;
    int            gu_type     = 40;      // 40 = NVFP4_BLOCKS
    int            d_type      = 40;
    int            n_experts   = kNumExperts;
    uint64_t       rel_offset  = 0;       // byte offset in `experts` section
    uint64_t       blob_bytes  = kExpertBlobBytes; // 1,769,488 B per expert
    const uint8_t* host_base   = nullptr;
    const uint8_t* dev_base    = nullptr;

    const uint8_t* host_expert(int e) const noexcept { return host_base + (uint64_t)e * blob_bytes; }
    const uint8_t* dev_expert(int e)  const noexcept { return dev_base  + (uint64_t)e * blob_bytes; }
};

struct PackOpenOptions {
    bool map_to_gpu                = true;  // Enable GPU unified-memory visibility (Grace-Blackwell ATS zero-copy + device slabs)
    bool promote_dense_to_device   = true;  // Promote hot dense/head/hc8/dflash2 (3.63 GB) to 250 GB/s GPU large-page cudaMalloc slabs
    bool promote_experts_to_device = true;  // Promote 18.12 GB NVFP4 experts to 250 GB/s GPU large-page cudaMalloc slab
    bool promote_ple_to_device     = true;  // Auto-promote 10.73 GiB PLE table to 2 MiB GPU slab when UMA headroom >= 68 GiB (0 page faults!)
    bool prefault_weights          = false; // Optional MADV_WILLNEED / parallel touch on zero-copy sections
    bool include_vision            = false; // Map vision/mmproj to GPU only if requested
    bool include_mtp               = true;  // Map mtp/* sections to GPU
};

class BasaltPack {
public:
    BasaltPack() = default;
    ~BasaltPack();

    BasaltPack(const BasaltPack&) = delete;
    BasaltPack& operator=(const BasaltPack&) = delete;
    BasaltPack(BasaltPack&&) noexcept;
    BasaltPack& operator=(BasaltPack&&) noexcept;

    // Opens, validates, memory-maps, parses all indices/JSON metadata, and zero-copy registers for GPU
    bool open(const std::string& path, std::string& err, const PackOpenOptions& opts = {});
    void close();

    bool is_open() const noexcept { return mmap_base_ != nullptr; }
    const std::string& path() const noexcept { return path_; }
    uint64_t file_bytes() const noexcept { return file_bytes_; }
    uint32_t version() const noexcept { return version_; }
    bool gpu_mapped() const noexcept { return gpu_mapped_; }

    // Section access
    const std::vector<SectionView>& sections() const noexcept { return sections_; }
    const SectionView* find_section(std::string_view name) const;
    std::string_view section_string(std::string_view name) const;

    // GGUF virtual tensor directory (902 tensors in `gguf` section)
    const std::unordered_map<std::string, TensorMeta>& gguf_tensors() const noexcept { return gguf_tensors_; }
    const TensorMeta* find_gguf_tensor(const std::string& name) const;

    // DFlash2 tensor directory (81 tensors in `dflash2` section)
    bool has_dflash2() const noexcept { return !dflash2_tensors_.empty(); }
    const std::unordered_map<std::string, TensorMeta>& dflash2_tensors() const noexcept { return dflash2_tensors_; }
    const TensorMeta* find_dflash2_tensor(const std::string& name) const;

    // HC8 Hyper-Connection INT8 table (250 entries in `hc8` section)
    const std::unordered_map<std::string, Hc8TensorView>& hc8_tensors() const noexcept { return hc8_tensors_; }
    const Hc8TensorView* find_hc8_tensor(const std::string& name) const;

    // MTP dense tensors (`mtp/dense.index` -> 29 tensors in `mtp/dense`)
    const std::unordered_map<std::string, TensorMeta>& mtp_tensors() const noexcept { return mtp_tensors_; }
    const TensorMeta* find_mtp_tensor(const std::string& name) const;

    // Routed experts layout (`experts.layout` -> 40 layers x 256 experts in `experts`)
    const std::vector<ExpertLayerLayout>& expert_layers() const noexcept { return expert_layers_; }

    // Key scalar/string metadata from `meta.gguf_kv`
    const std::string& architecture() const noexcept { return arch_; }
    const std::string& chat_protocol() const noexcept { return chat_protocol_; }

private:
    struct RegisteredSpan {
        void*  aligned_host  = nullptr;
        size_t aligned_len   = 0;
        void*  aligned_dev   = nullptr;
        int    alloc_kind    = 0; // 0 = cudaHostRegister, 1 = cudaMalloc, 2 = cudaHostAlloc (Mapped|WriteCombined)
    };

    std::string   path_;
    int           fd_          = -1;
    uint8_t*      mmap_base_   = nullptr;
    uint64_t      file_bytes_  = 0;
    uint32_t      version_     = 0;
    bool          gpu_mapped_  = false;

    std::string   arch_;
    std::string   chat_protocol_;

    std::vector<SectionView>                        sections_;
    std::unordered_map<std::string, size_t>         section_idx_;
    std::unordered_map<std::string, TensorMeta>     gguf_tensors_;
    std::unordered_map<std::string, TensorMeta>     dflash2_tensors_;
    std::unordered_map<std::string, Hc8TensorView>  hc8_tensors_;
    std::unordered_map<std::string, TensorMeta>     mtp_tensors_;
    std::vector<ExpertLayerLayout>                  expert_layers_;
    std::vector<RegisteredSpan>                     reg_spans_;

    bool register_section_gpu(SectionView& sec, std::string& err);
};

} // namespace sf
