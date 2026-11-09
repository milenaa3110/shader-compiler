// tex_inline.cpp — Inline sampler/image runtime compiled to LLVM bitcode and
// linked into shader IR before optimization. Every entry point is
// always_inline so the math is embedded directly at the call site.
//
// Each intrinsic takes an `int slot` (the sampler/image binding) so distinct
// textures/images read distinct data. Sampled textures live in g_tex (with a
// `depth` for cube faces / array layers / 3D slices); storage images live in the
// mutable g_img table.

#include "tex_inline.h"

#include <cmath>

// The two texels a linear filter blends along one axis of n texels, and the
// weight of the second, as Vulkan defines VK_FILTER_LINEAR: texel centres sit
// at (i + 0.5) / n, so the sample point in texel space is u * n - 0.5. With
// `repeat` (VK_SAMPLER_ADDRESS_MODE_REPEAT, what every Vulkan host here uses)
// the neighbours wrap around the edge; otherwise they clamp to it
// (CLAMP_TO_EDGE, which Vulkan applies to cube faces whatever the sampler).
static inline void lin_axis(float u, int n, bool repeat, int& i0, int& i1, float& t) {
    if (repeat) u -= std::floor(u);
    float x = u * n - 0.5f;
    float f = std::floor(x);
    t = x - f;
    i0 = (int)f;
    i1 = i0 + 1;
    if (repeat) {
        if (i0 < 0) i0 += n;          // x in [-0.5, n - 0.5): i0 >= -1, i1 <= n
        if (i1 >= n) i1 -= n;
    } else {
        if (i0 < 0) i0 = 0; else if (i0 > n - 1) i0 = n - 1;
        if (i1 < 0) i1 = 0; else if (i1 > n - 1) i1 = n - 1;
    }
}

// Bilinear fetch within slice `slice` of a sampled slot. Slices are contiguous
// w*h*4-float planes (cube face / array layer / volume slice).
static inline void tex_slice(int slot, int slice, float u, float v, float* out, bool repeat = true) {
    const TexSlot& t = g_tex[(unsigned)slot > 7u ? 0 : slot];
    if (!t.data) { out[0] = out[1] = out[2] = out[3] = 0.f; return; }
    if (slice < 0) slice = 0;
    if (slice > t.depth - 1) slice = t.depth - 1;

    int x0, x1, y0, y1;
    float tx, ty;
    lin_axis(u, t.w, repeat, x0, x1, tx);
    lin_axis(v, t.h, repeat, y0, y1, ty);
    float w00 = (1.f - tx) * (1.f - ty), w10 = tx * (1.f - ty);
    float w01 = (1.f - tx) * ty,         w11 = tx * ty;

    if (t.format == TEX_RGBA8) {
        // One 32-bit word per texel; the bytes are blended, then scaled by
        // 1/255 once (UNORM). vec_math's __vtex2d_sample does the same, so
        // scalar and packet agree; against byte/255 floats the result differs
        // only in the last bits.
        const unsigned char* base =
            reinterpret_cast<const unsigned char*>(t.data) + (long)slice * t.w * t.h * 4;
        const unsigned char* p00 = base + (y0 * t.w + x0) * 4;
        const unsigned char* p10 = base + (y0 * t.w + x1) * 4;
        const unsigned char* p01 = base + (y1 * t.w + x0) * 4;
        const unsigned char* p11 = base + (y1 * t.w + x1) * 4;
        for (int c = 0; c < 4; ++c)
            out[c] = ((float)p00[c]*w00 + (float)p10[c]*w10 + (float)p01[c]*w01 + (float)p11[c]*w11)
                     * (1.f / 255.f);
        return;
    }
    const float* base = t.data + (long)slice * t.w * t.h * 4;
    const float* p00 = base + (y0 * t.w + x0) * 4;
    const float* p10 = base + (y0 * t.w + x1) * 4;
    const float* p01 = base + (y1 * t.w + x0) * 4;
    const float* p11 = base + (y1 * t.w + x1) * 4;
    for (int c = 0; c < 4; ++c)
        out[c] = p00[c]*w00 + p10[c]*w10 + p01[c]*w01 + p11[c]*w11;
}

// Legacy 2D lookup (kept for any external caller): slice 0 of the slot.
extern "C" __attribute__((always_inline))
void __tex_lookup(int slot, float u, float v, float* out) {
    tex_slice(slot, 0, u, v, out);
}

extern "C" __attribute__((always_inline))
void __tex2d_sample(void* /*sampler*/, int slot, float u, float v, float* out) {
    tex_slice(slot, 0, u, v, out);
}

extern "C" __attribute__((always_inline))
void __tex2d_sample_lod(void* /*sampler*/, int slot, float u, float v,
                        float /*lod*/, float* out) {
    // Base level: no mip pyramid is bound (a per-level TexSlot is a follow-up).
    tex_slice(slot, 0, u, v, out);
}

extern "C" __attribute__((always_inline))
void __texcube_sample(void* /*sampler*/, int slot, float x, float y, float z,
                      float* out) {
    // GL cube-face order: 0=+X 1=-X 2=+Y 3=-Y 4=+Z 5=-Z. Pick the major axis,
    // project onto that face's (s,t), then sample the face's slice.
    float ax = std::fabs(x), ay = std::fabs(y), az = std::fabs(z);
    int face; float s, t, ma;
    if (ax >= ay && ax >= az) {
        ma = ax; if (x > 0.f) { face = 0; s = -z; t = -y; } else { face = 1; s = z;  t = -y; }
    } else if (ay >= az) {
        ma = ay; if (y > 0.f) { face = 2; s =  x; t =  z; } else { face = 3; s = x;  t = -z; }
    } else {
        ma = az; if (z > 0.f) { face = 4; s =  x; t = -y; } else { face = 5; s = -x; t = -y; }
    }
    if (ma == 0.f) ma = 1e-8f;
    tex_slice(slot, face, 0.5f * (s / ma) + 0.5f, 0.5f * (t / ma) + 0.5f, out, /*repeat=*/false);
}

extern "C" __attribute__((always_inline))
void __tex3d_sample(void* /*sampler*/, int slot, float u, float v, float w,
                    float* out) {
    // Trilinear: bilinear on the two bracketing depth slices, lerp by w.
    const TexSlot& t = g_tex[(unsigned)slot > 7u ? 0 : slot];
    int D = t.depth < 1 ? 1 : t.depth;
    int z0, z1;
    float tz;
    lin_axis(w, D, /*repeat=*/true, z0, z1, tz);
    float a[4], b[4];
    tex_slice(slot, z0, u, v, a);
    tex_slice(slot, z1, u, v, b);
    for (int c = 0; c < 4; ++c) out[c] = a[c] * (1.f - tz) + b[c] * tz;
}

extern "C" __attribute__((always_inline))
void __tex2darray_sample(void* /*sampler*/, int slot, float u, float v,
                         float layer, float* out) {
    // Nearest layer, bilinear within it.
    tex_slice(slot, (int)(layer + 0.5f), u, v, out);
}

// Explicit-LOD variants for the vec3 samplers. LOD clamps to the base level for
// now (no mip pyramid is bound); they exist so textureLod dispatches correctly by
// type instead of mis-sampling a cube/3D/array as 2D.
extern "C" __attribute__((always_inline))
void __texcube_sample_lod(void* s, int slot, float x, float y, float z,
                          float /*lod*/, float* out) {
    __texcube_sample(s, slot, x, y, z, out);
}
extern "C" __attribute__((always_inline))
void __tex3d_sample_lod(void* s, int slot, float u, float v, float w,
                        float /*lod*/, float* out) {
    __tex3d_sample(s, slot, u, v, w, out);
}
extern "C" __attribute__((always_inline))
void __tex2darray_sample_lod(void* s, int slot, float u, float v, float layer,
                             float /*lod*/, float* out) {
    __tex2darray_sample(s, slot, u, v, layer, out);
}

extern "C" __attribute__((always_inline))
void __image2d_load(void* /*image*/, int slot, int x, int y, float* out) {
    const ImgSlot& im = g_img[(unsigned)slot > 7u ? 0 : slot];
    if (!im.data || x < 0 || y < 0 || x >= im.w || y >= im.h) {
        out[0] = out[1] = out[2] = out[3] = 0.f; return;
    }
    const float* p = im.data + (y * im.w + x) * 4;
    for (int c = 0; c < 4; ++c) out[c] = p[c];
}

extern "C" __attribute__((always_inline))
void __image2d_store(void* /*image*/, int slot, int x, int y, float* val) {
    ImgSlot& im = g_img[(unsigned)slot > 7u ? 0 : slot];
    if (!im.data || x < 0 || y < 0 || x >= im.w || y >= im.h) return;
    float* p = im.data + (y * im.w + x) * 4;
    for (int c = 0; c < 4; ++c) p[c] = val[c];
}

extern "C" __attribute__((always_inline))
void __imagebuffer_load(void* /*image*/, int slot, int i, float* out) {
    const ImgSlot& im = g_img[(unsigned)slot > 7u ? 0 : slot];
    if (!im.data || i < 0 || i >= im.w) {
        out[0] = out[1] = out[2] = out[3] = 0.f; return;
    }
    const float* p = im.data + i * 4;
    for (int c = 0; c < 4; ++c) out[c] = p[c];
}

extern "C" __attribute__((always_inline))
void __imagebuffer_store(void* /*image*/, int slot, int i, float* val) {
    ImgSlot& im = g_img[(unsigned)slot > 7u ? 0 : slot];
    if (!im.data || i < 0 || i >= im.w) return;
    float* p = im.data + i * 4;
    for (int c = 0; c < 4; ++c) p[c] = val[c];
}
