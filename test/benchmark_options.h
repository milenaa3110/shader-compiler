#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Strip named options before the hosts interpret their legacy positional args.
// --size WxH, --frames N and --verts N override a host's compile-time
// WIDTH/HEIGHT, NFRAMES and VERT_COUNT (0 = not given, keep the default), so
// one binary can be measured at several resolutions (IP1 benchmarks).
// --readback (Vulkan fragment host): copy every frame back to host memory, as
// --video does, without encoding it — the cost a CPU consumer of the image pays.
// --texture N (fragment hosts): bind procedural_texture.h's N x N texture to
// sampler slot / binding 0 (linear filter, repeat), the same bytes on both.
// --ssbo N (fragment hosts): bind an N x N array of vec4 (16 B each, the
// texture's bytes / 255, procedural_buffer_vec4) as the storage buffer at
// binding 0 — the RISC-V host's `sdata` global, the shader's `sdata[]`.
struct BenchmarkOptions {
    bool video = false;
    bool bench = false;
    bool readback = false;
    int texture = 0;
    int ssbo = 0;
    int width = 0, height = 0, frames = 0, verts = 0;
    BenchmarkOptions(int& argc, char** argv) {
        int dst = 1;
        auto positive = [&](int& i, const char* what) {
            char* end = nullptr;
            long v = (++i < argc) ? std::strtol(argv[i], &end, 10) : 0;
            if (i >= argc || *end || v <= 0) {
                std::fprintf(stderr, "%s requires a positive integer\n", what);
                std::exit(2);
            }
            return (int)v;
        };
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--size")) {
                if (++i == argc || std::sscanf(argv[i], "%dx%d", &width, &height) != 2 || width <= 0 || height <= 0) {
                    std::fprintf(stderr, "--size requires WxH, e.g. 1024x1024\n");
                    std::exit(2);
                }
            }
            else if (!std::strcmp(argv[i], "--frames")) frames = positive(i, "--frames");
            else if (!std::strcmp(argv[i], "--verts")) verts = positive(i, "--verts");
            else if (!std::strcmp(argv[i], "--texture")) texture = positive(i, "--texture");
            else if (!std::strcmp(argv[i], "--ssbo")) ssbo = positive(i, "--ssbo");
            else if (!std::strcmp(argv[i], "--video")) video = true;
            else if (!std::strcmp(argv[i], "--no-video")) video = false;
            else if (!std::strcmp(argv[i], "--bench")) bench = true;
            else if (!std::strcmp(argv[i], "--readback")) readback = true;
            else if (!std::strcmp(argv[i], "--packet-mode")) {
                if (++i == argc || (std::strcmp(argv[i], "scalar") && std::strcmp(argv[i], "packet"))) {
                    std::fprintf(stderr, "--packet-mode requires scalar or packet\n");
                    std::exit(2);
                }
                if (!std::strcmp(argv[i], "packet")) setenv("SHADER_PACKET", "1", 1);
                else unsetenv("SHADER_PACKET");
            } else if (!std::strncmp(argv[i], "--", 2)) {
                std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
                std::exit(2);
            } else argv[dst++] = argv[i];
        }
        argc = dst;
        argv[dst] = nullptr;
        std::printf("Video: %s\n", video ? "enabled" : "disabled");
    }
};

struct BenchmarkWallTime {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~BenchmarkWallTime() {
        std::printf("Host wall total: %.6f ms\n", std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count());
    }
};
