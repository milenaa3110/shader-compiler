// rv_host_fragment.cpp — generic RISC-V animation benchmark host.
// Compile with -DANIM_NAME="mandelbrot" -DNFRAMES=60 etc.
// The shader object file (built from irgen_riscv) is linked in.
// Compile with -fopenmp to parallelize pixel rendering across CPU cores.
//
// Usage (from Makefile):
//   riscv64-linux-gnu-g++ -O3 -fopenmp -DANIM_NAME="mandelbrot" -DNFRAMES=60 \
//       -Isrc/runtime rv_host_fragment.cpp src/runtime/pipeline_runtime.cpp \
//       mandelbrot_riscv.o -o mandelbrot.rv
//   OMP_NUM_THREADS=8 qemu-riscv64-static -L /usr/riscv64-linux-gnu ./mandelbrot.rv

#include "../benchmark_options.h"
#include "../procedural_texture.h"
#include "../../src/runtime/pipeline_runtime.h"
#include "../../src/runtime/pipeline_abi.h"
#include "../../src/common/error_utils.h"

#include <vector>
#include <iostream>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// uTime uniform (defined in the FS LLVM module)
extern "C" float uTime;
// Storage buffer of the IP1 SSBO STREAM shaders (`buffer vec4 sdata[]`): the
// shader module declares it external, so the host defines it. Unused (and
// harmless) for every other fragment shader.
extern "C" { void* sdata = nullptr; }

#ifndef ANIM_NAME
#define ANIM_NAME "anim"
#endif
#ifndef NFRAMES
#define NFRAMES 300
#endif
#ifndef WIDTH
#define WIDTH 256
#endif
#ifndef HEIGHT
#define HEIGHT 256
#endif
#ifndef FPS
#define FPS 30
#endif
#ifndef VERT_COUNT
#define VERT_COUNT 6
#endif

int main(int argc, char** argv) {
    BenchmarkWallTime wallTime;
    BenchmarkOptions options(argc, argv);
    report_vector_config();
    // Compile-time defaults, overridable per run (--size, --frames, --verts).
    const int W = options.width ? options.width : WIDTH;
    const int H = options.height ? options.height : HEIGHT;
    const int nframes = options.frames ? options.frames : NFRAMES;
    const int nverts = options.verts ? options.verts : VERT_COUNT;
    std::printf("[" ANIM_NAME "] %dx%d, %d frames, %d vertices\n", W, H, nframes, nverts);
    // --texture N: slot 0 gets the same bytes the Vulkan host uploads, in the
    // same RGBA8 UNORM layout (4 bytes per texel, not floats), sampled linear +
    // repeat as the Vulkan sampler does.
    std::vector<uint8_t> texels;
    if (options.texture) {
        const int n = options.texture;
        texels = procedural_texture_rgba8(n);
        bind_texture_rgba8(0, texels.data(), n, n);
        std::printf("[" ANIM_NAME "] texture %dx%d RGBA8 bound to slot 0\n", n, n);
    }
    // --ssbo N: the same floats the Vulkan host uploads as its storage buffer.
    std::vector<float> sbuf;
    if (options.ssbo) {
        const int n = options.ssbo;
        sbuf = procedural_buffer_vec4(n);
        sdata = sbuf.data();
        std::printf("[" ANIM_NAME "] ssbo %dx%d vec4 (%zu bytes) bound as sdata\n", n, n,
                    sbuf.size() * sizeof(float));
    }
    mkdir("result", 0755);
    std::vector<unsigned char> img((size_t)W * H * 3);
    // desc.cull stays CullMode::None, as the Vulkan fragment host
    // (CULL_MODE_NONE): terrain's triangles are clockwise on screen.
    PipelineDesc desc{W, H, /*vert_count=*/nverts,
                       /*vbuf=*/nullptr, /*indices=*/nullptr, /*index_count=*/0};
    double total_ms = 0.0;

    // ffmpeg pipe opened lazily on the first frame — if the process is killed
    // before any frame is rendered, no empty MP4 file is left on disk.
    char ff_cmd[512];
    std::snprintf(ff_cmd, sizeof(ff_cmd),
        "ffmpeg -y -f rawvideo -pixel_format rgb24 -video_size %dx%d "
        "-framerate %d -i pipe:0 "
        "-c:v libx264 -pix_fmt yuv420p -crf 20 result/" ANIM_NAME "_rv.mp4 2>/dev/null",
        W, H, FPS);
    FILE* ffpipe = nullptr;

    for (int frame = 0; frame < nframes; ++frame) {
        uTime = frame / (float)FPS;

        auto t0 = std::chrono::high_resolution_clock::now();
        render_pipeline(desc, img.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_ms += ms;

        if (options.video && !ffpipe) {
            ffpipe = popen(ff_cmd, "w");
            if (!ffpipe) { logError("Cannot open ffmpeg pipe"); return 1; }
        }
        if (ffpipe) std::fwrite(img.data(), 1, (size_t)W * H * 3, ffpipe);
        const PipelinePhaseTimes& ph = pipeline_last_phases;
        std::cout << "[" ANIM_NAME "] frame " << frame
                  << " t=" << uTime << "  " << ms << " ms  phases vertex " << ph.vertex_ms
                  << " clear " << ph.clear_ms << " setup " << ph.setup_ms
                  << " raster " << ph.raster_ms << "\n";
    }

    if (ffpipe) pclose(ffpipe);

    double avg = total_ms / nframes;
    std::cout << "[" ANIM_NAME "] RISC-V avg: " << avg << " ms/frame  ("
              << (1000.0 / avg) << " fps simulated)\n";
    if (options.video) std::cout << "[" ANIM_NAME "] MP4: result/" ANIM_NAME "_rv.mp4\n";

    return 0;
}
