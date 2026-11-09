# GLSL Compiler — RISC-V + Vulkan SPIR-V

A research compiler for a GLSL-inspired language in which shaders are compiled to two targets:
- **RISC-V LLVM IR** — run on CPU via QEMU, parallelised with OpenMP, with optional RVV (RISC-V Vector Extension) auto-vectorisation
- **Vulkan SPIR-V** — run on GPU via the Vulkan API (LavaPipe software renderer or real GPU)

The primary goal is that GPU and CPU execution of the same shader logic is compared, GPU dispatch overhead is measured, OpenMP thread scaling is observed, and RVV vectorisation is demonstrated.

---

## Project structure

```
.
├── src/
│   ├── frontend/       Language front-end
│   │   ├── lexer/        Tokeniser
│   │   ├── parser/       Recursive-descent parser → AST
│   │   ├── sema/         Semantic analysis
│   │   └── ast/          AST node definitions + codegen
│   ├── codegen/        IR generation back-end
│   │   ├── codegen_state/  Codegen context and symbol table
│   │   ├── helpers/        call_helpers, assignment_helpers, utils
│   │   └── emit/           irgen_riscv entry point, trampoline + packet emitters
│   ├── mlir/           shader dialect, AST → MLIR builder, lowerings to LLVM and SPIR-V
│   ├── runtime/        Software rasterizer (pipeline_runtime.cpp/h, pipeline_abi.h, tex_inline)
│   └── common/         error_utils helpers
├── test/
│   ├── assets/         3D mesh data (cube, Stanford bunny, textured jeep, high-poly teddy, Mixamo boss)
│   ├── rv_host/        RISC-V benchmark hosts (cross-compiled, run under QEMU)
│   │   ├── rv_host_fragment.cpp      generic animation host
│   │   ├── rv_host_compute.cpp       Game of Life CPU host
│   │   ├── rv_host_compute_blur.cpp  Gaussian blur CPU host
│   │   └── rv_host_mesh.cpp          indexed mesh CPU host
│   ├── vk_host/        Vulkan host programs (run on the host, driving the GPU)
│   │   ├── vk_host_fragment.cpp      offscreen animation renderer
│   │   ├── vk_host_compute.cpp       Game of Life Vulkan host
│   │   ├── vk_host_compute_blur.cpp  Gaussian blur Vulkan host
│   │   ├── vk_host_texture.cpp       texture sampling Vulkan host
│   │   ├── vk_host_mesh.cpp          indexed mesh Vulkan host
│   │   ├── mesh_data.h               Vertex/Mesh structs (shared with rv_host)
│   │   ├── icosphere.h               procedural icosphere generator
│   │   └── obj_loader.h              Wavefront OBJ parser
│   ├── script/         Shell scripts (benchmarks, tests)
│   └── shaders/
│       ├── animations/   Fragment + vertex + compute shader sources (.src, .comp)
│       ├── pipeline/     Pipeline test shaders
│       └── compiler_tests/  Compiler unit test shaders
└── build/
    ├── riscv/          irgen_riscv binary, .ll / .o / .rv intermediates
    ├── spirv/          irgen_spirv_mlir binary, Vulkan hosts, .spv bytecode
    └── llvm/           tex_inline.bc, vec_math.bc, compiler object files
```

---

## Dependencies

```bash
# LLVM 22 + MLIR from apt.llvm.org (Ubuntu 24.04; 26.04 ships the same major)
wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | sudo tee /etc/apt/trusted.gpg.d/apt.llvm.org.asc >/dev/null
echo "deb http://apt.llvm.org/noble/ llvm-toolchain-noble-22 main" | sudo tee /etc/apt/sources.list.d/llvm-22.list
sudo apt update
sudo apt install llvm-22-dev llvm-22-tools clang-22 libpolly-22-dev libmlir-22-dev mlir-22-tools

# RISC-V cross-compiler and QEMU user-mode emulation
sudo apt install gcc-riscv64-linux-gnu g++-riscv64-linux-gnu qemu-user-static

# Vulkan (GPU tests, uses LavaPipe software renderer if no GPU)
sudo apt install libvulkan-dev glslang-tools mesa-vulkan-drivers

# ffmpeg (MP4 output)
sudo apt install ffmpeg
```

---

## Build

CMake is used by the project. `build/` is populated by a one-time configure, after which any incremental rebuild is `cmake --build build`:

```bash
# First-time configure with optimization enabled
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

# Build everything: build/{riscv/irgen_riscv, spirv/irgen_spirv_mlir,
#                          spirv/spirv_vulkan_*}
cmake --build build -j$(nproc)

# Or a single CMake target — names match the file basenames
cmake --build build --target irgen_spirv_mlir
cmake --build build --target mandelbrot.frag.spv
cmake --build build --target mandelbrot.rv
cmake --build build --target all-vk           # compile every Vulkan animation
cmake --build build --target benchmark-fragment

# Clean
rm -rf build result
```

LLVM 22 with MLIR 22, libfmt, Vulkan, the RISC-V cross compiler (`riscv64-linux-gnu-g++`), and `qemu-riscv64-static` are discovered during configuration. Each is auto-detected — only LLVM (with MLIR), fmt and Vulkan are strictly required. If several LLVM majors are installed, point CMake at the one to use (`-DLLVM_DIR=/usr/lib/llvm-22/lib/cmake/llvm`); every tool (opt, llc, llvm-link, clang++, FileCheck) is then taken from that same major, and the major is recorded in `build/packet_width.env` as `LLVM_VER` for the scripts.

---

## How a shader becomes a video

```
shader_fs.src
  │
  ├─ irgen_riscv → vs.ll + fs.ll → llvm-link → opt -O3 → llc → .o
  │                                                                              │
  │                                             rv_host_fragment.cpp + pipeline_runtime.cpp
  │                                                                              │
  │                                                          riscv64 ELF (.rv)
  │                                                                              │
  │                                                      QEMU + OpenMP → frames → MP4
  │
  └─ irgen_spirv_mlir → shader dialect (MLIR) → spirv dialect → .spv
                                                    │
                              vk_host_fragment + Vulkan API (LavaPipe) → frames → MP4
```

`sin(x)` and `cos(x)` on the same argument stay two calls (`sinf`, `cosf`) on the scalar path; an earlier custom pass (`sincos_opt`) fused such pairs into one `sincosf(x, &s, &c)` call, but measured no benefit on any test and was removed.

---

## CMake targets

All targets are invoked via `cmake --build build --target <name>`. The naming pattern:

- **`vk-<shader>` / `rv-<shader>`** — one animation is rendered on the GPU (Vulkan) or
  CPU (RISC-V via QEMU) → `result/<shader>.mp4`. Every one is built by `all-vk` / `all-rv`.
- **`vk-mesh*` / `rv-mesh*`** — the indexed-mesh demo (procedural icosphere or a
  Wavefront OBJ: bunny, jeep, teddy, boss). The same `mesh_vs.src` + `mesh_fs.src` are
  used for both backends; for textured OBJs one `usemtl` range is drawn at a time with
  the matching `map_Kd` bound, sampled through the `llvm-link`'d bilinear sampler in
  `tex_inline.cpp`. The RISC-V rasterizer is two-pass tile-based, so the 1.5M-tri teddy
  is handled without a per-triangle barrier. Rendered at 768×768.
- **`benchmark-*` / `cpu-scaling`** — GPU-vs-CPU benchmarks (fragment, vertex,
  mesh, compute, compute-blur, diverge) and the OpenMP/RVV scaling analysis.
- **`check`** — compiler unit tests (all test shaders are compiled, IR is validated with `llvm-as`).

The full target list, benchmark options, and what each measures are given in **[TESTING.md](TESTING.md)**.

---

## Language specification

### Types
- **Scalars**: `float`, `double`, `int`, `uint`, `bool`
- **Vectors**: `vec2`, `vec3`, `vec4`
- **Matrices**: `mat2x2` through `mat4x4`
- **Structs**: user-defined `struct`
- **Arrays**: local and uniform

### Operators
- Arithmetic: `+`, `-`, `*`, `/`, unary `-` — on scalars and vectors
- Relational: `<`, `<=`, `>`, `>=`, `==`, `!=` — via `fcmp` / `icmp`
- Logical: `&&`, `||`, `!` — with short-circuit evaluation via conditional branches and phi nodes

### Control flow
`if` / `else`, `while`, `for`, `break`, `return`. An explicit terminator is emitted for every basic block; `ret void` is added automatically to `void` functions without an explicit `return`.

### Built-in functions
`sin`, `cos`, `sqrt`, `floor`, `fract`, `dot`, `length`, `normalize`, `mix`, `clamp`, `min`, `max`, `mod`

### Swizzle
```glsl
vec3 v = c.xyz;       // read: shufflevector
vec2 p = v.xy;
vec3 rev = v.zyx;

v.xy = vec2(1.0, 2.0);  // write: insertelement chain
v.zyx = vec3(3.0, 2.0, 1.0);
```

### Uniforms
Declared with the `uniform` qualifier, emitted as LLVM `GlobalVariable` with `ExternalLinkage`:
```glsl
uniform float uTime;
uniform vec3  lightPos;
uniform mat4x4 MVP;
```

16-byte alignment is required for `vec3` uniforms — a `_pad` field must be added to host structs:
```cpp
struct Vec3Uniform { float x, y, z, _pad; };
```

---

## Compilation pipeline details

### RISC-V path

```bash
# 1. Compile shader to LLVM IR
./build/riscv/irgen_riscv < shader_fs.src          # → module.ll

# 2. Link vertex + fragment modules
llvm-link-22 vs.ll fs.ll -S -o combined.ll

# 3. Optimise
opt-22 -O3 --fp-contract=fast -S combined.ll -o opt.ll

# 4. Compile to RISC-V object
llc-22 -O3 --fp-contract=fast -filetype=obj \
       -mtriple=riscv64-unknown-linux-gnu -mattr=+m,+a,+f,+d,+v opt.ll -o shader.o

# 5. Link with host + rasterizer
riscv64-linux-gnu-g++ -O3 -static -fopenmp -Isrc/runtime \
    -DANIM_NAME='"mandelbrot"' -DNFRAMES=60 \
    test/rv_host/rv_host_fragment.cpp src/runtime/pipeline_runtime.cpp \
    shader.o -o mandelbrot.rv

# 6. Run under QEMU
OMP_NUM_THREADS=$(nproc) qemu-riscv64-static -L /usr/riscv64-linux-gnu ./mandelbrot.rv
```

### SPIR-V path

The SPIR-V path goes through MLIR: the AST is built into the `shader` dialect (the same IR the RISC-V path starts from), lowered by `convert-shader-to-spirv` (`src/mlir/ShaderToSPIRV.cpp`) together with MLIR's standard arith/math/scf/vector/func → spirv conversions, and serialized by MLIR's SPIR-V serializer. No glslang and no hand-written SPIR-V emitter (the earlier LLVM IR → SPIR-V walker was removed). The lowering:

- keeps structured control flow (`scf` → `spirv.mlir.selection` / `spirv.mlir.loop`), so no CFG recovery is needed;
- maps GLSL builtins to `GLSL.std.450` (`OpExtInst`) where MLIR 22 has them and expands the rest (step, smoothstep, refract, faceforward, matrix inverse and determinant);
- puts scalar/vector/matrix uniforms in one `PushConstant` `Block`, samplers and images in `UniformConstant` at set 0, SSBOs in `StorageBuffer`;
- converts `gl_Position` from the language's OpenGL clip convention to Vulkan's, so one vertex source serves both backends;
- lowers `discard` to a flag and a single `OpKill` before the entry point's return.

```bash
# 1. Compile shader → .spv (no glslang involved)
./build/spirv/irgen_spirv_mlir shader.frag.spv < shader_fs.src

# 2. Validate (optional)
spirv-val shader.frag.spv

# 3. Run via Vulkan host
./build/spirv/spirv_vulkan_host \
    build/spirv/quad.vert.spv shader.frag.spv mandelbrot 60 512 512
```

---

## Error handling

All errors are routed through the helpers in [error_utils.h](src/common/error_utils.h) (basic logger, no fmt dependency — safe for cross-compiled riscv64 sources) and [error_utils_fmt.h](src/common/error_utils_fmt.h) (`logErrorFmt` / `logErrorContext` are added; `fmt::fmt` must be linked). Every error message is written to `stderr` with a `[ERROR]` prefix; normal program output and benchmark results are carried on `stdout`.

Caught categories include:
- Syntax errors, type mismatches
- Invalid function calls, wrong argument counts
- Invalid swizzle or assignment targets
- Unknown struct fields
- Vulkan API failures (`Vulkan error <code> at <call>`)
- File / shader-load I/O failures

---

Benchmark details and test categories are covered in [TESTING.md](TESTING.md).
Source layout and design decisions are covered in [ARCHITECTURE.md](ARCHITECTURE.md).
