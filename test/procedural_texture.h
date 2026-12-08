#pragma once
// procedural_texture.h — the texture both fragment hosts bind for --texture N
// (IP1 T1.2, T1.4): N x N RGBA8, row 0 first (v = 0). The Vulkan host uploads
// these bytes as VK_FORMAT_R8G8B8A8_UNORM; the RISC-V host binds the same
// bytes with bind_texture_rgba8 (4 bytes per texel, decoded as byte / 255 in
// the sampler, as UNORM is), so both sample the same texels from the same
// memory footprint.
// Integer arithmetic only, so every compiler produces the same bytes.
//   R  horizontal ramp, G  vertical ramp  (smooth: filtering is exact-ish)
//   B  hashed noise                        (high frequency: stresses the filter)
#include <cstdint>
#include <vector>

inline std::vector<uint8_t> procedural_texture_rgba8(int n) {
    std::vector<uint8_t> d((size_t)n * n * 4);
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            uint32_t h = (uint32_t)x * 0x9E3779B1u ^ (uint32_t)y * 0x85EBCA77u;
            h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
            uint8_t* p = &d[((size_t)y * n + x) * 4];
            p[0] = (uint8_t)((x * 256) / n);
            p[1] = (uint8_t)((y * 256) / n);
            p[2] = (uint8_t)(h & 0xFF);
            p[3] = 255;
        }
    return d;
}

// The same N x N texels as a vec4 storage buffer (--ssbo N, IP1 T1.4 STREAM
// over SSBO): 4 floats per element, byte / 255, row-major. Both hosts bind
// exactly these floats.
inline std::vector<float> procedural_buffer_vec4(int n) {
    const std::vector<uint8_t> b = procedural_texture_rgba8(n);
    std::vector<float> f(b.size());
    for (size_t i = 0; i < b.size(); ++i) f[i] = b[i] / 255.0f;
    return f;
}
