#pragma once
#include "pipeline_runtime.h"
#include "pipeline_abi.h"
#include "tex_inline.h"
#include "../common/packet_width.h"

#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif

PipelinePhaseTimes pipeline_last_phases;

// Global texture / storage-image slots accessed by always_inline shader routines
TexSlot g_tex[8] = {};
ImgSlot g_img[8] = {};

// Hardware RVV vector length in bits (VLEN) via the vlenb CSR (vlenb = VLEN/8).
// Returns 0 on non-RISC-V or no-V builds so x86 host builds compile.
unsigned get_vlen_bits() {
#if defined(__riscv) && defined(__riscv_v)
    unsigned long vlenb;
    __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    return (unsigned)(vlenb * 8UL);
#else
    return 0;
#endif
}

void bind_texture(int slot, const float* data, int width, int height) {
    if (slot >= 0 && slot <= 7) {
        g_tex[slot] = {data, width, height, 1};
    }
}

// Bind a 2D RGBA8 UNORM texture (4 bytes per texel, value = byte / 255), the
// GPU's VK_FORMAT_R8G8B8A8_UNORM layout: a quarter of the RGBA32F footprint.
void bind_texture_rgba8(int slot, const unsigned char* data, int width, int height) {
    if (slot >= 0 && slot <= 7) {
        g_tex[slot] = {reinterpret_cast<const float*>(data), width, height, 1, TEX_RGBA8};
    }
}

// Bind a layered sampled texture: a cube map (depth = 6 faces, GL face order),
// a 2D array (depth = layers), or a 3D volume (depth = slices). Slices are
// contiguous width*height*4-float planes.
void bind_texture_layered(int slot, const float* data, int width, int height,
                          int depth) {
    if (slot >= 0 && slot <= 7) {
        g_tex[slot] = {data, width, height, depth};
    }
}

// Bind a read/write storage image (image2D: width*height; imageBuffer: width*1).
void bind_image(int slot, float* data, int width, int height) {
    if (slot >= 0 && slot <= 7) {
        g_img[slot] = {data, width, height};
    }
}

static inline float edgeFunc(float ax, float ay, float bx, float by, float px, float py) {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
}

static inline float clamp01(float v) {
    return v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
}

static constexpr int MAX_VARYINGS = PIPELINE_MAX_VARYINGS;
static constexpr int MAX_FS_OUT   = PIPELINE_MAX_FS_OUT;
// SPMD lane count — single source of truth in packet_width.h; MUST equal the
// packetizer's kW (checked by the build-width guard at host startup).
static constexpr int PACKET_W     = SHADER_PACKET_WIDTH;

extern "C" __attribute__((weak)) void fs_packet(const float* vary_soa, const float* frag_soa, float* out_soa, int* live_out);
extern "C" __attribute__((weak)) void vs_packet(const float* in_soa, int vid_base, int iid, float* out_soa);

// Defined (= 1) only by a fragment shader that uses `discard` (see
// emit_trampolines.h): fs_invoke then writes the live flag (1.f / 0.f) into
// flat_out[fs_output_floats], and fs_packet's live_out already carries it.
// For such a shader depth and colour are written only for live fragments,
// after shading (late depth write), so a discarded fragment neither shows
// nor hides what is behind it. Without discard the symbol stays undefined
// (weak, address 0) and the early depth write below is unchanged.
extern "C" __attribute__((weak)) const int fs_has_discard;

// Build-width marker emitted into the compiled shader (.rv) by irgen_riscv. A
// STRONG reference so the linker pulls in the shader's linkonce_odr definition
// (a weak ref lets it be discarded → the check silently no-ops). Every host that
// links this runtime also links a shader that defines it, so it always resolves.
extern "C" const int __shader_packet_width;

// Abort before running packet code if the shader was built for a different lane
// count than the runtime — the SoA stride would disagree and silently corrupt
// every pixel. A loud failure beats garbage output.
static void check_packet_width() {
    if (__shader_packet_width != PACKET_W) {
        std::fprintf(stderr,
            "[pipeline] FATAL: SPMD packet-width mismatch — shader built for %d "
            "lanes, runtime for %d. Rebuild both with the same "
            "-DSHADER_PACKET_WIDTH.\n",
            __shader_packet_width, PACKET_W);
        std::abort();
    }
}

// Print the detected VLEN and the compiled packet width, warning on a suboptimal
// or mismatched pairing. Called from the RISC-V host startup banners.
void report_vector_config() {
    const bool requested = std::getenv("SHADER_PACKET") != nullptr;
    std::fprintf(stderr, "[pipeline] mode=%s VS=%s FS=%s packet_width=%d fallback=%s\n",
        requested ? "packet" : "scalar", requested && vs_packet ? "packet" : "scalar",
        requested && fs_packet ? "packet" : "scalar", PACKET_W,
        !requested ? "none" : (!vs_packet && !fs_packet) ? "all-scalar" :
        (!vs_packet || !fs_packet) ? "mixed" : "none");
    unsigned vlen = get_vlen_bits();
    if (vlen == 0) {
        std::fprintf(stderr, "[pipeline] packet width=%d lanes (VLEN unknown — non-V build)\n",
                     PACKET_W);
        return;
    }
    unsigned optimal = vlen / 32;  // f32 lanes that fill one vector register
    const char* note = (PACKET_W == (int)optimal) ? "match"
                     : (PACKET_W < (int)optimal)  ? "leaves lanes idle"
                                                  : "wider than one register (LMUL>1), still correct";
    std::fprintf(stderr, "[pipeline] VLEN=%u bits, packet width=%d lanes (optimal %u) [%s]\n",
                 vlen, PACKET_W, optimal, note);
}

void render_pipeline(const PipelineDesc& desc, unsigned char* rgb_out) {
    using clk = std::chrono::steady_clock;
    const auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_start = clk::now();
    const int W = desc.width;
    const int H = desc.height;
    const int NV = desc.vert_count;

    const int vtot     = vs_total_floats;
    const int ninput   = vs_input_floats;
    const int ninput_d = vs_input_doubles;

    // The interpolation loops below are bounded by the shader-supplied counts,
    // while the scratch buffers they write into are fixed-size — clamp rather
    // than smash the stack if a shader slips past the emitter's check.
    int nvar = vs_varying_floats;
    if (nvar > MAX_VARYINGS) {
        std::fprintf(stderr,
                     "[pipeline] shader declares %d varying floats, capacity is %d "
                     "— clamping (output will be wrong)\n",
                     nvar, MAX_VARYINGS);
        nvar = MAX_VARYINGS;
    }
    if (fs_output_floats > MAX_FS_OUT) {
        std::fprintf(stderr,
                     "[pipeline] shader declares %d fragment output floats, "
                     "capacity is %d\n",
                     fs_output_floats, MAX_FS_OUT);
    }

    const bool indexed   = (desc.indices != nullptr);
    const int triCount   = indexed ? (desc.index_count / 3) : (NV / 3);
    const int firstIndex = indexed ? desc.first_index : 0;
    const CullMode cull  = desc.cull;

    // Vertex Shader Execution Pass. The post-VS buffer persists across calls
    // like zbuf (and like a GPU driver's buffers): every slot is rewritten
    // below, and allocating and freeing it per frame cost grid1024 ~55 ms of
    // unmapping after the last phase plus page faults inside `vertex`.
    static std::vector<float> vsout;
    vsout.resize((size_t)vtot * NV);
    const bool vsPacketMode = (vs_packet != nullptr) && (std::getenv("SHADER_PACKET") != nullptr);
    if (vsPacketMode) check_packet_width();

    if (vsPacketMode) {
        #pragma omp parallel for schedule(static)
        for (int v0 = 0; v0 < NV; v0 += PACKET_W) {
            const int n = std::min(PACKET_W, NV - v0);
            std::vector<float> in_soa((size_t)ninput * PACKET_W);
            std::vector<float> out_soa((size_t)vtot * PACKET_W);
            for (int l = 0; l < PACKET_W; ++l) {
                int v = (l < n) ? v0 + l : v0;
                const float* vin = (ninput > 0 && desc.vbuf) ? desc.vbuf + (size_t)v * ninput : nullptr;
                for (int k = 0; k < ninput; ++k) in_soa[(size_t)k * PACKET_W + l] = vin ? vin[k] : 0.f;
            }
            vs_packet(in_soa.data(), v0, 0, out_soa.data());
            for (int l = 0; l < n; ++l) {
                float* dst = vsout.data() + (size_t)(v0 + l) * vtot;
                for (int c = 0; c < vtot; ++c) dst[c] = out_soa[(size_t)c * PACKET_W + l];
            }
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int v = 0; v < NV; ++v) {
            float* vin = (ninput > 0 && desc.vbuf) ? const_cast<float*>(desc.vbuf + v * ninput) : nullptr;
            double* vin_d = (ninput_d > 0 && desc.vbuf_d) ? const_cast<double*>(desc.vbuf_d + v * ninput_d) : nullptr;
            vs_invoke(v, 0, vin, vin_d, vsout.data() + v * vtot);
        }
    }

    const auto t_vertex = clk::now();

    // Persistent Scratch Depth Buffer setup
    static std::vector<float> zbuf;
    if (desc.clear) {
        std::memset(rgb_out, 0, W * H * 3);
        zbuf.assign(W * H, 1.f);
    } else if ((int)zbuf.size() != W * H) {
        zbuf.assign(W * H, 1.f);
    }
    const auto t_clear = clk::now();

    // Tile-Based Binning Configuration
    constexpr int TILE = 32;
    const int TILES_X = (W + TILE - 1) / TILE;
    const int TILES_Y = (H + TILE - 1) / TILE;
    const int NUM_TILES = TILES_X * TILES_Y;

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif

    struct TriSetup {
        float sx0, sy0, sx1, sy1, sx2, sy2;
        float iw0, iw1, iw2;
        float nzw0, nzw1, nzw2;
        float invArea;
        int16_t minX, maxX, minY, maxY;
        int32_t i0, i1, i2;
    };

    static std::vector<std::vector<TriSetup>>             threadSetups;
    static std::vector<std::vector<std::vector<int32_t>>> threadBins;
    threadSetups.resize(max_threads);
    threadBins.resize(max_threads);
    for (int tid = 0; tid < max_threads; ++tid) {
        threadSetups[tid].clear();
        threadBins[tid].resize(NUM_TILES);
        for (auto& bin : threadBins[tid]) bin.clear();
    }

    // Triangle Setup & Conservative Binning 
    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& mySetups = threadSetups[tid];
        auto& myBins   = threadBins[tid];
        mySetups.reserve(triCount / std::max(1, max_threads) / 2 + 64);

        #pragma omp for schedule(static)
        for (int tri = 0; tri < triCount; ++tri) {
            int32_t i0, i1, i2;
            if (indexed) {
                int base = firstIndex + tri * 3;
                i0 = (int32_t)desc.indices[base + 0];
                i1 = (int32_t)desc.indices[base + 1];
                i2 = (int32_t)desc.indices[base + 2];
            } else {
                i0 = tri * 3 + 0; i1 = tri * 3 + 1; i2 = tri * 3 + 2;
            }
            const float* v0 = vsout.data() + (size_t)i0 * vtot;
            const float* v1 = vsout.data() + (size_t)i1 * vtot;
            const float* v2 = vsout.data() + (size_t)i2 * vtot;

            float w0 = v0[3], w1 = v1[3], w2 = v2[3];
            if (w0 <= 0.f || w1 <= 0.f || w2 <= 0.f) continue;

            float iw0 = 1.f/w0, iw1 = 1.f/w1, iw2 = 1.f/w2;
            float nx0 = v0[0]*iw0, ny0 = v0[1]*iw0, nz0 = v0[2]*iw0;
            float nx1 = v1[0]*iw1, ny1 = v1[1]*iw1, nz1 = v1[2]*iw1;
            float nx2 = v2[0]*iw2, ny2 = v2[1]*iw2, nz2 = v2[2]*iw2;

            float sx0 = ( nx0 + 1.f) * 0.5f * W;
            float sy0 = (-ny0 + 1.f) * 0.5f * H;
            float sx1 = ( nx1 + 1.f) * 0.5f * W;
            float sy1 = (-ny1 + 1.f) * 0.5f * H;
            float sx2 = ( nx2 + 1.f) * 0.5f * W;
            float sy2 = (-ny2 + 1.f) * 0.5f * H;

            float ssMinX = std::min({sx0, sx1, sx2});
            float ssMaxX = std::max({sx0, sx1, sx2});
            float ssMinY = std::min({sy0, sy1, sy2});
            float ssMaxY = std::max({sy0, sy1, sy2});
            if (ssMaxX < 0.f || ssMinX >= (float)W || ssMaxY < 0.f || ssMinY >= (float)H) continue;

            // Face culling is pipeline state chosen by the host (desc.cull),
            // as in Vulkan: a positive area is counter-clockwise in the
            // framebuffer, i.e. a front face. A kept back face is set up with
            // vertices 1 and 2 swapped, which is the same triangle with
            // positive area, so the rasterizer below needs no other change.
            // Degenerate triangles are always dropped.
            float triArea = edgeFunc(sx0, sy0, sx1, sy1, sx2, sy2);
            if (std::fabs(triArea) < 1e-6f) continue;
            const bool frontFacing = triArea > 0.f;
            if ((cull == CullMode::Back && !frontFacing) || (cull == CullMode::Front && frontFacing)) continue;
            if (!frontFacing) {
                std::swap(sx1, sx2); std::swap(sy1, sy2);
                std::swap(iw1, iw2); std::swap(nz1, nz2); std::swap(i1, i2);
                triArea = -triArea;
            }

            int minX = std::max(0,   (int)std::floor(ssMinX));
            int maxX = std::min(W-1, (int)std::ceil (ssMaxX));
            int minY = std::max(0,   (int)std::floor(ssMinY));
            int maxY = std::min(H-1, (int)std::ceil (ssMaxY));

            TriSetup s;
            s.sx0 = sx0; s.sy0 = sy0; s.sx1 = sx1; s.sy1 = sy1; s.sx2 = sx2; s.sy2 = sy2;
            s.iw0 = iw0; s.iw1 = iw1; s.iw2 = iw2;
            s.nzw0 = nz0 * iw0; s.nzw1 = nz1 * iw1; s.nzw2 = nz2 * iw2;
            s.invArea = 1.f / triArea;
            s.minX = (int16_t)minX; s.maxX = (int16_t)maxX; s.minY = (int16_t)minY; s.maxY = (int16_t)maxY;
            s.i0 = i0; s.i1 = i1; s.i2 = i2;

            int32_t sidx = (int32_t)mySetups.size();
            mySetups.push_back(s);

            int t_minX = minX / TILE; int t_maxX = maxX / TILE;
            int t_minY = minY / TILE; int t_maxY = maxY / TILE;
            if (t_maxX > TILES_X - 1) t_maxX = TILES_X - 1;
            if (t_maxY > TILES_Y - 1) t_maxY = TILES_Y - 1;

            for (int ty = t_minY; ty <= t_maxY; ++ty) {
                int row = ty * TILES_X;
                for (int tx = t_minX; tx <= t_maxX; ++tx)
                    myBins[row + tx].push_back(sidx);
            }
        }
    }

    // Parallel Per-Tile Rasterization & Fragment Execution
#ifdef SHADER_PACKET_BENCH
    // Benchmark-only selection holds VS execution fixed and captures real FS batches.
    extern bool packet_bench_enabled;
    extern bool packet_bench_capture;
    extern void packet_bench_record(int, int, const float*, const float*);
    const bool packetMode = (fs_packet != nullptr) && packet_bench_enabled;
#else
    const bool packetMode = (fs_packet != nullptr) && (std::getenv("SHADER_PACKET") != nullptr);
#endif
    if (packetMode) check_packet_width();
    const bool lateDepth = &fs_has_discard != nullptr;
    const auto t_setup = clk::now();

    #pragma omp parallel
    {
        float t_interp[MAX_VARYINGS];
        float t_fsout[MAX_FS_OUT];
        double t_fsout_d[MAX_FS_OUT];
        float t_fragcoord[4];

        int   b_pidx[PACKET_W];
        float b_vary[MAX_VARYINGS * PACKET_W];
        float b_frag[4 * PACKET_W];
        int   bn = 0;

        auto writePixel = [&](int pidx, float r, float g, float b) {
            unsigned char* p = rgb_out + pidx * 3;
            p[0] = (unsigned char)(clamp01(r) * 255.f + 0.5f);
            p[1] = (unsigned char)(clamp01(g) * 255.f + 0.5f);
            p[2] = (unsigned char)(clamp01(b) * 255.f + 0.5f);
        };

        auto flush = [&]() {
            if (bn == 0) return;
            float osoa[MAX_FS_OUT * PACKET_W];
            int   live[PACKET_W];
            for (int l = bn; l < PACKET_W; ++l) {
                b_pidx[l] = b_pidx[0];
                for (int k = 0; k < nvar; ++k) b_vary[k * PACKET_W + l] = b_vary[k * PACKET_W];
                for (int c = 0; c < 4; ++c)    b_frag[c * PACKET_W + l] = b_frag[c * PACKET_W];
            }
#ifdef SHADER_PACKET_BENCH
            if (packet_bench_capture) packet_bench_record(bn, nvar, b_vary, b_frag);
#endif
            fs_packet(b_vary, b_frag, osoa, live);
            for (int l = 0; l < bn; ++l) {
                if (!live[l]) continue;
                if (lateDepth) {
                    // Depth was only tested when the fragment was queued; the
                    // same pixel can be queued twice in one batch, so test
                    // again in queue order before writing.
                    const int p = b_pidx[l];
                    const float z = b_frag[2 * PACKET_W + l];
                    if (z >= zbuf[p]) continue;
                    zbuf[p] = z;
                }
                writePixel(b_pidx[l], osoa[0 * PACKET_W + l], osoa[1 * PACKET_W + l], osoa[2 * PACKET_W + l]);
            }
            bn = 0;
        };

        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < NUM_TILES; ++t) {
            int tx_lo = (t % TILES_X) * TILE;
            int ty_lo = (t / TILES_X) * TILE;
            int tx_hi = std::min(tx_lo + TILE, W);
            int ty_hi = std::min(ty_lo + TILE, H);

            for (int tid = 0; tid < max_threads; ++tid) {
                const auto& mySetups = threadSetups[tid];
                const auto& bin      = threadBins[tid][t];

                for (int32_t sidx : bin) {
                    const TriSetup& s = mySetups[sidx];

                    int minX = std::max((int)s.minX, tx_lo); int maxX = std::min((int)s.maxX, tx_hi - 1);
                    int minY = std::max((int)s.minY, ty_lo); int maxY = std::min((int)s.maxY, ty_hi - 1);
                    if (minX > maxX || minY > maxY) continue;

                    const float* v0 = vsout.data() + (size_t)s.i0 * vtot;
                    const float* v1 = vsout.data() + (size_t)s.i1 * vtot;
                    const float* v2 = vsout.data() + (size_t)s.i2 * vtot;

                    float v0w[MAX_VARYINGS], v1w[MAX_VARYINGS], v2w[MAX_VARYINGS];
                    for (int k = 0; k < nvar; ++k) {
                        v0w[k] = v0[4+k] * s.iw0; v1w[k] = v1[4+k] * s.iw1; v2w[k] = v2[4+k] * s.iw2;
                    }

                    const float step_e0 = s.sy2 - s.sy1;   const float step_e1 = s.sy0 - s.sy2;   const float step_e2 = s.sy1 - s.sy0;
                    const float ystep_e0 = -(s.sx2 - s.sx1); const float ystep_e1 = -(s.sx0 - s.sx2); const float ystep_e2 = -(s.sx1 - s.sx0);
                    
                    const float e0_base = edgeFunc(s.sx1, s.sy1, s.sx2, s.sy2, minX + 0.5f, minY + 0.5f);
                    const float e1_base = edgeFunc(s.sx2, s.sy2, s.sx0, s.sy0, minX + 0.5f, minY + 0.5f);
                    const float e2_base = edgeFunc(s.sx0, s.sy0, s.sx1, s.sy1, minX + 0.5f, minY + 0.5f);

                    for (int py = minY; py <= maxY; ++py) {
                        float pcy = py + 0.5f; float dy = (float)(py - minY);
                        float e0 = e0_base + dy * ystep_e0;
                        float e1 = e1_base + dy * ystep_e1;
                        float e2 = e2_base + dy * ystep_e2;

                        for (int px = minX; px <= maxX; ++px, e0 += step_e0, e1 += step_e1, e2 += step_e2) {
                            if (e0 < 0.f || e1 < 0.f || e2 < 0.f) continue;

                            float b0 = e0 * s.invArea; float b1 = e1 * s.invArea; float b2 = 1.f - b0 - b1;
                            float iz = b0*s.iw0 + b1*s.iw1 + b2*s.iw2;
                            float inv_iz = 1.f / iz;
                            float z = (b0*s.nzw0 + b1*s.nzw1 + b2*s.nzw2) * inv_iz;
                            z = z * 0.5f + 0.5f;

                            int pidx = py * W + px;
                            if (z >= zbuf[pidx]) continue;
                            if (!lateDepth) zbuf[pidx] = z;

                            if (packetMode) {
                                b_pidx[bn] = pidx;
                                for (int k = 0; k < nvar; ++k) b_vary[k * PACKET_W + bn] = (b0*v0w[k] + b1*v1w[k] + b2*v2w[k]) * inv_iz;
                                b_frag[0 * PACKET_W + bn] = px + 0.5f;
                                b_frag[1 * PACKET_W + bn] = (float)H - pcy;
                                b_frag[2 * PACKET_W + bn] = z;
                                b_frag[3 * PACKET_W + bn] = iz;
                                if (++bn == PACKET_W) flush();
                            } else {
                                for (int k = 0; k < nvar; ++k) t_interp[k] = (b0*v0w[k] + b1*v1w[k] + b2*v2w[k]) * inv_iz;
                                t_fragcoord[0] = px + 0.5f; t_fragcoord[1] = (float)H - pcy; t_fragcoord[2] = z; t_fragcoord[3] = iz;
                                fs_invoke(t_fragcoord, t_interp, t_fsout, t_fsout_d);
                                if (lateDepth) {
                                    if (t_fsout[fs_output_floats] == 0.f) continue;  // discarded
                                    zbuf[pidx] = z;
                                }
                                writePixel(pidx, t_fsout[0], t_fsout[1], t_fsout[2]);
                            }
                        }
                    }
                }
            }
            if (packetMode) flush();
        }
    }
    const auto t_raster = clk::now();
    pipeline_last_phases = {ms(t_start, t_vertex), ms(t_vertex, t_clear),
                            ms(t_clear, t_setup), ms(t_setup, t_raster)};
}
