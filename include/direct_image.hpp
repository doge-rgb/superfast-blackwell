#pragma once
#include <cstddef>
#include <cstdint>

namespace sf::direct {
// Offsets are relative to the immutable sm_121a image, never host or GPU VAs.
struct Param {
    std::uint16_t offset, size;
    std::uint8_t space;
};
struct Kernel {
    const char* name;
    std::uint32_t offset, size;
    std::uint32_t regs, smem, barriers, mbarriers, max_threads;
    std::uint32_t cbuf2_offset, cbuf2_size, cbuf3_offset, cbuf3_size;
    std::uint32_t arg_size;
    const Param* params;
    std::uint32_t count;
};

extern const Kernel kernels[];
extern const std::size_t kernel_count;
extern "C" const unsigned char image[] asm("sf_direct_image");
extern const std::size_t image_size;
const Kernel* lookup(const char* name) noexcept;
} // namespace sf::direct
