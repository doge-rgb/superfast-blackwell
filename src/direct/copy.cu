// Device-only. Rows may have different strides and arbitrary tail lengths.
extern "C" __global__ void sf_copy_bytes(unsigned char *dst, const unsigned char *src, unsigned long dp,
                                         unsigned long sp, unsigned long width, unsigned long height,
                                         unsigned value) {
    const unsigned long tid = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long step = (unsigned long)gridDim.x * blockDim.x;
    for (unsigned long r = blockIdx.y; r < height; r += gridDim.y) {
        auto d = dst + r * dp;
        auto s = src ? src + r * sp : nullptr;
        unsigned long start = 0;
        if (!(((unsigned long)d | (unsigned long)s) & 15)) {
            unsigned w = (value & 255) * 0x01010101u;
            for (auto i = tid; i < width / 16; i += step)
                ((uint4 *)d)[i] = s ? ((const uint4 *)s)[i] : make_uint4(w, w, w, w);
            start = width / 16 * 16;
        }
        for (auto i = start + tid; i < width; i += step)
            d[i] = s ? s[i] : (unsigned char)value;
    }
}
