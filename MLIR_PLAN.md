# MLIR migration plan

Branch `mlir`. Baseline for the journal paper measurements is tag `paper-baseline`
(commit 5565399, built with LLVM 18); nothing on that tag changes.

Goal: replace the direct AST → LLVM IR code generator with AST → MLIR, and lower
that one IR two ways:

```
            ┌─ lower to llvm dialect ─► LLVM IR ─► (unchanged) opt -O3
            │                                      + tex_inline.bc + vec_math.bc ─► llc ─► RV64GCV
AST ─► MLIR ┤   (shader + arith + math + scf + vector + func + memref)
            │
            └─ lower to spirv dialect ─► spirv serializer ─► .spv
```

The shared IR moves one level up. The frontend (lexer, parser, sema, `glsl::Type`)
is untouched. The hand-rolled `emit_spirv_from_ir.h` is deleted at the end.

## 0. Toolchain: LLVM 22

The migration is done on LLVM 22 (apt.llvm.org packages for Ubuntu 24.04),
not 18, so the MLIR code is written once against the version the paper uses.
Everything LLVM-derived moves together: clang (for `tex_inline.bc`,
`vec_math.bc`, fuzzer), opt, llc, llvm-link, FileCheck, the `sincos_opt`
plugin, MLIR. The RISC-V cross gcc and QEMU stay Ubuntu packages.

Order: install 22 → port the existing code (small API fixes) → full test
suite → one quick benchmark on the board to get a "baseline on 22" → only then
start the MLIR work. The 18 vs 22 llc difference is worth one sentence in the
paper.

Board caveat: the Banana Pi runs its own toolchain (LLVM 17 per TESTING.md),
and `benchmark_pipeline.py` builds natively there. A "baseline on 22" therefore
means either LLVM 22 on the board (apt.llvm.org riscv64 availability is
unverified) or compiling the shader objects on the desktop with llc-22 and
shipping them, as the (since removed) `bench_sincos.py` did. Decide before measuring, and
record which in the results manifest.
**Decided 2026-11-08 (variant A):** shader objects, `.spv` files and the
statically linked RISC-V hosts are built on the desktop (WSL, LLVM 22 +
MLIR) and shipped with a manifest (sources, parameters, tool versions, git
hash); the board builds only the Vulkan hosts (they link its `libvulkan`)
and runs the measurements natively. No LLVM 22 / MLIR is needed on the board.

## 1. What exists today (survey, Nov 2026)

| Layer | Files | Lines | Fate |
|---|---|---|---|
| Lexer / parser / sema / types | `src/frontend/**` | ~4600 | **Keep as is.** Sema stamps `glsl::Type` on every expr; the MLIR builder consumes those types instead of re-resolving type-name strings. |
| AST codegen (LLVM IRBuilder) | `ast.cpp`, `codegen_state.cpp`, `helpers/*` | ~3400 | **Replace** with an MLIR builder of the same shape (one `emit*` per node kind). |
| Trampolines (RISC-V flat ABI) | `emit_trampolines.h` | 465 | **Keep.** Runs on an `llvm::Module`; the exported module must reproduce the same `vs_main`/`fs_main`/`cs_main` signatures and `VS_Output`/`FS_Output` named structs. |
| SPMD packetizer | `emit_fs_packet.h` | 1644 | **Keep in phase 1.** It walks the AST and emits `fs_packet` with IRBuilder into the current `llvm::Module`; point it at the exported module. Rewriting it as an MLIR `vector`-dialect pass is phase 2 (second paper). |
| SPIR-V emitter | `emit_spirv_from_ir.h` | 2302 | **Delete** once the spirv-dialect path passes every gate. |
| LLVM pass plugin, runtime, hosts | `passes/`, `runtime/`, `test/*_host` | — | Untouched. |

Current conventions the new path must preserve on the RISC-V side (the runtime,
the trampolines and all benchmark scripts depend on them):

- Entry functions are `vs_main(i32 vid, i32 iid, <inputs…>, ptr _out)`,
  `fs_main(<4 x float> fragcoord, <varyings…>, ptr _out)`,
  `cs_main(<3 x i32> ×4)`, all `void`, tagged with `!shader.stage`,
  `!shader.io.location`, `!shader.workgroup_size` metadata.
- Outputs are collected in named structs `VS_Output` / `FS_Output` written through `_out`.
- Uniforms are module globals named after the shader variable
  (`linkonce_odr`), with `!shader.binding` / `!shader.sampler.kind` metadata.
- Uniform arrays are external globals; SSBOs are external `ptr` globals.
- Matrices are `%glsl.matCxR = type { [C x <R x float>] }` (column-major).
  This wrapper exists only so the old SPIR-V emitter could tell a matrix from
  `vec4 a[4]`. On the LLVM side it may stay (SROA removes it) so the
  trampolines and `run_matrix_numeric.sh` keep working unchanged.
- Textures are runtime calls `__tex2d_sample`, `__texcube_sample`,
  `__tex3d_sample`, `__tex2darray_sample`, `*_lod`, `__image2d_load/store`,
  `__imagebuffer_load/store` (bodies in `tex_inline.cpp`, linked as bitcode).
- `__shader_packet_width` marker global, RVV function attributes, target triple
  and data layout are stamped in `main_lib_riscv.cpp` after codegen.

## 2. Dialect `shader`

Only what the standard dialects cannot express. Everything else is `arith`,
`math`, `scf`, `vector`, `func`, `memref`.

### Types

| Type | Purpose | LLVM lowering | SPIR-V lowering |
|---|---|---|---|
| `!shader.mat<C x R x f32>` | first-class matrix | `!llvm.struct<"glsl.matCxR", (array<C x vector<R x f32>>)>` | `!spirv.matrix<C x vector<R x f32>>` |
| `!shader.sampler<kind>` | `sampler2D`, `sampler3D`, `samplerCube`, `sampler2DArray` | `!llvm.ptr` | `!spirv.sampled_image<!spirv.image<…>>` |
| `!shader.image<kind>` | `image2D`, `imageBuffer` | `!llvm.ptr` | `!spirv.image<…, Sampled=2>` |
| `!shader.array<N x T>` | GLSL array value | `!llvm.array<N x T>` | `!spirv.array<N x T>` |
| `!shader.struct<"Name", T...>` | user struct | `!llvm.struct<"Name", (T...)>` | `!spirv.struct<(T...)>` |

Scalars and vectors use builtin `f32/f64/i32/i1` and `vector<N x T>`. `bool`
is `i1`; `uint` is `i32` with unsigned ops chosen by the builder (sema tells
us the signedness). Locals are 0-d `memref<T>` for every value type, which the
three dialect types allow by implementing `MemRefElementTypeInterface`.

### Ops

Module level:

- Entry points are plain `func.func` with the `shader.stage` attribute and,
  for compute, `shader.workgroup_size` (no dedicated entry op).
- `shader.input` / `shader.output` symbols: `{type, location?, builtin?}`.
  gl_* variables are these symbols with the `builtin` attribute, declared on
  first use; there is no separate builtin op.
- `shader.uniform` symbol: `{type, binding?}` (a uniform array is just a
  uniform of array type).
- `shader.storage_buffer`: `{elem type, binding, readonly}`.

Inside functions:

- Stage access: `shader.load_input`, `shader.store_output`,
  `shader.load_uniform`, `shader.ssbo_load/store`.
- `shader.discard`, `shader.barrier`.
- Matrix: `shader.mat.times_vec`, `vec_times_mat`, `times_mat`, `times_scalar`,
  `add`, `sub`, `comp_mult`, `transpose`, `inverse`, `determinant`,
  `outer_product`, `column` (extract), `insert_column`, `construct`.
- Texture: `shader.texture`, `shader.texture_lod`, `shader.image_load`,
  `shader.image_store`.
- GLSL builtins that are one GLSL.std.450 instruction but several arith/math
  ops: `dot`, `cross`, `length`, `normalize`, `mix`, `clamp`, `fract`, `mod`,
  `sign`, `step`, `smoothstep`, `reflect`, … Kept as ops so the SPIR-V side
  emits `spirv.GL.*` and the LLVM side expands them. `sin/cos/sqrt/floor/abs/
  exp/pow/min/max` map straight to `math`/`arith`.

### Control flow

`scf.if`, `scf.while` (for and while both become `scf.while`). `scf` has no
`break`, `continue` **or early `return`**, so the builder lowers all of them,
and `discard`, to predication flags (`memref<i1>`): a `ret` flag per function
that has a non-tail return or a discard, and `brk`/`cont` flags per loop whose
body contains them. Every statement that follows a possible abort in the same
block is wrapped in `scf.if (live)`, loop conditions test `&& !brk && !ret`,
the for-increment runs under `!brk && !ret`, and every function has exactly
one exit where outputs are stored and the return value is loaded. This works
with the stock `scf→cf` and `scf→spirv` conversions and is what `life_cs`,
`blur_cs` and `volume_cs` (`if (...) return;`) need. If the RISC-V numbers
regress against the LLVM 22 baseline, the fallback is a `shader.loop` region
op with `shader.break`/`shader.continue` terminators and a direct lowering to
`spirv.mlir.loop` and to `cf` blocks. Decide after measuring, not before.

`discard` is not a terminator in the builder: `shader.discard` is emitted and
the `ret` flag is set. On the SPIR-V side `spirv.Kill` *is* a terminator and
cannot live inside an scf.if, and MLIR 22 has no Demote, so the lowering
turns the discards into a flag and emits one `spirv.mlir.selection` at the
single exit whose taken block ends in `spirv.Kill` (to be validated with
spirv-val in step 5). On the LLVM side `shader.discard` becomes the existing
`__frag_discard` runtime call.

### Locals

`memref.alloca` per local (mirrors today's entry-block allocas) with
`memref.load/store`; MLIR `mem2reg` promotes them before lowering. Function
parameters with `out`/`inout` are passed as `memref<T>`. GLSL has no
recursion, so the `inline` pass runs first in both pipelines and removes those
memref parameters from every signature (the dialect implements
`DialectInlinerInterface` so the inliner accepts its ops). Notes for the
lowerings: in MLIR 22 `mem2reg` promotes only single-element memrefs (ours are
0-d, so aggregates are promoted as whole values; `sroa` first if that ever
changes), an uninitialised read becomes `ub.poison`, so both pipelines need
`convert-ub-to-llvm` / `convert-ub-to-spirv`; `memref.alloca →
spirv.Variable` only handles `#spirv.storage_class<Function>` with int, float
or vector elements, so any matrix/struct/array local that survives promotion
(dynamic indexing) needs its own pattern on the SPIR-V side and an
alloca+GEP expansion on the LLVM side.

### What MLIR 22's spirv dialect provides (checked against release/22.x)

Available as `spirv.GL.*`: Reflect, Length, Cross, Normalize, FMix, Fract,
FClamp, FMod (for `mod`), plus `spirv.MatrixTimesScalar/Vector/Matrix`,
`spirv.VectorTimesMatrix`, `spirv.Transpose` and the image ops
(`SampleImplicitLod`, `SampleExplicitLod`, `Read`, `Write`, `Fetch`).
Missing in 22: `Step` and `SmoothStep` (added for 23), `MatrixInverse`,
`Determinant` and `OuterProduct` (absent in 22 and 23). Those lower to arith
expansions, which is what the LLVM side does for everything anyway.

## 3. Lowering pipelines

RISC-V (`irgen_riscv`):

```
shader builder → inline, canonicalize, mem2reg (sroa if needed), canonicalize
  → shader-to-llvm (matrices, textures→runtime calls, stage I/O→params + _out struct,
                    uniforms→globals, builtins→arith/math/vector, discard→live flag)
  → convert-scf-to-cf, convert-math-to-llvm (NOT convert-math-to-libm: sin/cos
    must reach llc as llvm.sin/llvm.cos intrinsics — vec_math.bc matches the
    intrinsic form, a `sinf` call it would leave alone; the backend does not
    fuse same-argument pairs into sincosf here, see below), convert-arith/vector/func/memref/cf/ub-to-llvm
  → translateModuleToLLVMIR → existing trampolines + packetizer + metadata stamping
  → .ll (unchanged downstream: opt -O3, tex_inline.bc, vec_math.bc, llc)

The `sincos_opt` plugin is gone (removed 2026-11-07): fusing same-argument
sin+cos pairs into one `sincosf` call gained nothing on any test
(`bench_sincos.py` showed that, and was removed with it) and left an extra
alloca that cannot be removed. It was also nondeterministic: it iterated a
pointer-keyed `DenseMap`, so the order of its out-parameter allocas, and the
stack slots of the objects, varied from build to build (five runs on the
same input gave two or three different outputs). Every shader object is now
`opt -O3` → `llc` in both trees, and rebuilds are byte-identical. Note,
correcting an earlier assumption in this plan: the RISC-V backend does *not*
fuse the pairs itself in this configuration — `ocean`, `matrix`, `scene3d`
have 4 / 2 / 4 same-argument pairs in their optimised IR, and their objects
call `sinf` and `cosf` separately, with no `sincosf`.
```

SPIR-V (`irgen_spirv`):

```
shader builder → inline, canonicalize, mem2reg (sroa if needed), canonicalize
  → shader-to-spirv (entry point, interface vars with Location, push-constant
    block for scalar/vector/matrix uniforms with Offset/ColMajor/MatrixStride,
    sampled images with DescriptorSet/Binding, SSBO as StorageBuffer runtime
    array, matrices→spirv.MatrixTimes*, GL builtins→spirv.GL.* where 22 has
    them and arith expansions otherwise, discard→flag + Kill at the exit)
  → convert-arith/math/scf/func/memref/vector/ub-to-spirv
  → spirv-lower-abi-attrs, spirv-update-vce
  → spirv::serialize → .spv
```

## 4. Gates (definition of done)

Every item must hold before `emit_spirv_from_ir.h` is deleted or anything is
re-measured for the paper:

1. All shaders in `test/shaders/**` compile on both paths from the **same
   source**; `terrain_vs_vk.src` is deleted because it is no longer needed.
2. `spirv-val` passes for every `.spv` (`spirv_validate` test).
3. `run_matrix_numeric.sh`, `run_sampler_numeric.sh`, `run_packet_test.sh`,
   `run_reject_tests.sh`, `sema_test`, `lexer_test` pass.
4. `codegen_checks` (FileCheck) updated to the new IR shape where the shape
   legitimately changes; the *properties* they pin (short-circuit, PHI
   dominance, signedness, coercions) still hold.
5. Rendered frames agree across backends for every animation: the SPIR-V
   output on LavaPipe is compared with the RISC-V output from the same source
   (`test/script/compare_spirv_rv.sh`). The RISC-V frames are the reference;
   the old emitter's images are *not*, since validation of the new backend
   must not depend on the old implementation (it has gaps) — they are
   printed as a diagnostic only (`--diag-old`). Criterion, decided
   2026-11-06: every frame is judged on its own with a tolerance of 1 LSB per
   channel, and at most **0.05 % of a frame's pixels** may be outside it. The
   threshold is **provisional**: it comes from mandelbrot, whose set boundary
   flips a few pixels completely on a last-ulp float difference (FMA
   contraction on RISC-V); over all 300 frames its worst frame is 0.0214 %
   (median 0.0099 %, p99 0.0202 %), all other pixels identical. It is to be
   re-checked as more animations pass. The per-frame count, percentage and
   maximum delta are always reported. Mesh frames mask the background (the
   two hosts clear to different colours); edge pixels covered in only one
   render count as off and are reported separately. The PowerVR GPU is used
   for timing only.

   **Documented exception: `galaxy`** (2026-11-07; threshold unchanged).
   With the production RISC-V flags it has 177 px off per frame (0.0675 %),
   the same 177 isolated pixels in every frame. They are stars of the field
   `step(0.998, fract(sin(dx*127.3 + dy*311.7) * 43758.5))`, present in one
   render and absent in the other (88 vs 89, delta = 0.7·255): the hash is
   ill-conditioned (∂seed/∂dx ≈ 5.6·10⁶), so one ulp anywhere moves a star,
   and it does not depend on uTime. Stars extracted from each render were
   matched against a float32 reference with correctly rounded sin:

   | render | stars | = ref without FMA | = ref with FMA |
   |---|---|---|---|
   | Vulkan (LavaPipe) | 246 | 206 (84 %) | 162 (66 %) |
   | RISC-V, build flags (`--fp-contract=fast`) | 242 | 191 (79 %) | 237 (98 %) |
   | RISC-V, `--fp-contract=on` | 246 | 240 (98 %) | 191 (78 %) |
   | RISC-V, `--fp-contract=off` | 246 | 240 (98 %) | 191 (78 %) |

   `fp-contract=on` keeps the `llvm.fmuladd` of `vec_math.bc` fused (137
   FMA instructions vs 161) and only stops fusing the shader's own
   `fmul`+`fadd` (the shader IR has no `fmuladd` and no `contract` flags);
   `off` additionally unfuses vec_math and gives the identical image, so the
   sin implementation is not the cause. The difference is the shader-level
   FMA contraction of `dx*127.3 + dy*311.7` on RISC-V; with it removed the
   frame has 81 px off (0.0309 %, within the threshold), the rest attributed
   to LavaPipe (84 % match). The new SPIR-V is pixel-identical to the old
   emitter's (diagnostic). The build keeps `--fp-contract=fast` (it is what
   the performance numbers are measured with), the shader and the tolerance
   are not changed, and galaxy is reported with its numbers as a known
   numerical exception rather than a pass: `FRAME_SPIRV_EXCEPTIONS` in
   `test/script/frame_tests.sh` lists it with its reason; it is checked
   exactly like every other test and, missing the criterion, is reported as
   KNOWN-EXCEPTION (counted separately from PASS and FAIL; only FAIL fails
   the suite). Should it ever meet the criterion it is a PASS with a note
   that the exception may be obsolete.
6. RISC-V timings within noise of the LLVM 22 baseline on the same board for
   the benchmark suites (`benchmark_pipeline.py --rv-only`). Any regression is
   investigated before moving on.

## 5. Steps

0. **LLVM 22.** Install from apt.llvm.org, port, run the suite, quick board
   benchmark (see §0).
1. **Build integration.** *Done 2026-11-05.* `find_package(MLIR CONFIG)`
   next to LLVM, `include(AddMLIR)`, link the `MLIR` shared library.
   `test/mlir_smoke.cpp` builds a func/arith/math module, lowers it with
   `convert-math-to-llvm, convert-arith-to-llvm, convert-func-to-llvm,
   reconcile-unrealized-casts` and exports it with `translateModuleToLLVMIR`
   (llvm-as accepts it), and builds a `spirv.module` (Shader, GLSL450, GLCompute
   entry point) that `spirv::serialize` turns into a binary spirv-val accepts.
   ctest `mlir_smoke` runs both checks. Two API gotchas worth remembering:
   a `PassManager` must be anchored on `builtin.module` and the textual
   pipeline must *not* repeat that anchor, otherwise the passes silently run on
   nothing; and the builder-taking `ModuleOp::create(b, loc)` inserts at the
   builder's insertion point, so top-level modules use `ModuleOp::create(loc)`.
   Programmatic constructors available in 22 include
   `createConvertFuncToLLVMPass`, `createArithToLLVMConversionPass`,
   `createConvertMathToLLVMPass`, `createSCFToControlFlowPass`,
   `createFinalizeMemRefToLLVMConversionPass`, `createConvertVectorToLLVMPass`,
   `createConvertToLLVMPass`, and the SPIR-V side `createConvertFuncToSPIRVPass`,
   `createConvertArithToSPIRVPass`, `createConvertMathToSPIRVPass`,
   `createConvertMemRefToSPIRVPass`, `createConvertVectorToSPIRVPass`,
   `createConvertControlFlowToSPIRVPass`.
2. **Dialect skeleton.** *Done 2026-11-06.* `src/mlir/ShaderOps.td` defines
   the dialect, the enums (stage, builtin, sampler kind, image kind), the
   types (`!shader.mat<C x R x f32>`, `!shader.array<N x T>`,
   `!shader.struct<"Name", T...>`, `!shader.sampler<kind>`,
   `!shader.image<kind>`) and 42 ops; `ShaderDialect.cpp` holds the
   registration and the shape/index verifiers; `shader-opt` is mlir-opt with
   the dialect; `test/mlir/roundtrip.mlir` (FileCheck + print/parse/print
   stability) and `test/mlir/invalid.mlir` (--verify-diagnostics) run as ctest
   `shader_dialect`. Entry points are `func.func` with `shader.stage` /
   `shader.workgroup_size` attributes; gl_* builtins are `shader.input` /
   `shader.output` symbols with a `builtin` attribute, so there is no separate
   builtin op. Gotchas met on MLIR 22: `EnumAttr`'s default assembly format is
   the bare keyword, so `assemblyFormat = "`<` $value `>`"` has to be set to
   get `#shader.stage<vertex>`; an operand may not be named `$struct`; op
   formats print dialect types in stripped form unless wrapped in
   `qualified(type(...))`; `vector.splat` is gone, use `vector.broadcast`;
   `SameOperandsAndResultType` needs `InferTypeOpInterface.td`, and the
   generated op headers need `mlir/Bytecode/BytecodeOpInterface.h`;
   `mlir_tablegen` takes its include paths from the directory's
   `include_directories`, not from targets.
3. **Builder.** *Done 2026-11-06.* `src/mlir/ShaderBuilder.{h,cpp}` (1800
   lines) walks the sema-typed AST and emits `shader`/`arith`/`math`/`scf`/
   `memref`/`vector` IR; `irgen_mlir` is the driver (parse → sema → build →
   print). ctest `mlir_builder` runs it over all 76 accepted shader sources in
   `test/shaders/{animations,compiler_tests,pipeline,codegen_checks,
   packet_debug}` and re-parses the output with shader-opt; all pass. Covered:
   every expression/statement kind of the AST, constructors with GLSL
   flattening rules, all builtins the old generator knew (plus refract /
   faceforward / barrier), textures and images, SSBO, uniform arrays,
   swizzle/struct/array/matrix l-values as functional read-modify-write chains,
   out/inout parameters as memref, early return/break/continue/discard as
   flags, entry-point outputs as zero-initialised locals stored at the single
   exit. Build gotcha worth remembering: an executable that links libMLIR.so
   must be linked with `--export-dynamic` (as mlir-opt is), otherwise interface
   TypeIDs are duplicated and e.g. `memref<!shader.mat<...>>` is rejected as an
   invalid element type although the type implements the interface.
4. **LLVM lowering + RISC-V path first.** *Implemented 2026-11-06; not
   closed.* The first round of checks could not run (WSL was down) and was
   redone on 2026-11-06: ctest 21/21 in `build` and `build-mlir`,
   `run_tests.sh` 16/16 with the MLIR generator. Correction (2026-11-07):
   the scripts behind most ctest entries defaulted to `$ROOT/build`, so in
   `build-mlir` the tests `mlir_smoke`, `shader_dialect`, `mlir_builder`,
   `mlir_riscv`, `ir_checks`, `reject_tests`, `matrix_numeric`,
   `sampler_numeric` and `packet_test` had run `build/`'s tools (and
   `sampler_numeric*` its `tex_inline.bc`). Every script-driven test now gets
   its own tree's `BUILD_DIR` / `TEXBC` (and `IRGEN` for the old-generator
   tests); re-run: 21/21 in both trees. `compare_generators.sh`, with the
   explicit list of `test/script/frame_tests.sh`: 16/16 animations identical
   within 1 LSB in scalar and packet mode (`matrix` had been silently skipped
   before, `texlayer.rv` is no animation — its ctest `texlayer_rv` passes).
   Gate 6, the board timings, is pending. `src/mlir/ShaderToLLVM.cpp` is
   the `convert-shader-to-llvm` pass (type converter + ~45 patterns + a
   pre-pass that creates the uniform/SSBO globals and re-creates the entry
   point with the stage ABI); `buildShaderToLLVMPipeline` is the textual
   pipeline, reproducible with `shader-opt`. `irgen_riscv_mlir` is the drop-in
   replacement for `irgen_riscv` (same CLI, same ABI, same post-processing in
   `riscv_postprocess.cpp`: trampolines, the AST packetizer, target
   stamping), and CMake selects the generator with
   `-DSHADER_RISCV_IRGEN=irgen_riscv_mlir`; `build-mlir/` is such a tree.
   Passing: 76/76 sources (`mlir_riscv`), matrix_numeric / sampler_numeric /
   packet_test / ir_checks (CHECK-MLIR prefix) / run_tests.sh with the MLIR
   generator, and in `build-mlir` the runtime gates packet_runtime,
   texlayer_rv (QEMU render check), compare_backends, spirv_validate.
   `test/script/compare_generators.sh` renders the first frames of every
   animation with both generators under QEMU (scalar and packet) and compares
   them within 1 LSB. Found on the way: the packetizer emitted `fneg` on
   integer lanes (`int dy = -1`), rejected by the verifier on both paths; fixed
   in `emit_fs_packet.h`. MLIR 22 gotchas: `func.call` inlining is a dialect
   *extension* (`func::registerAllExtensions`), without it the inliner is a
   silent no-op; `mem2reg` treats a use inside an scf region as blocking, so it
   must run after `convert-scf-to-cf` (then it promotes everything, including
   the `llvm.alloca`s of aggregate locals); executables linking libMLIR.so
   need `--export-dynamic`. Not reused: the sincos_opt plugin (no measured
   benefit; since removed, see §3).
5. **SPIR-V lowering.** Start with `mandelbrot_fs.src` (no textures, no
   matrices), then `mesh_vs/fs` (sampler; despite the first draft of this
   plan it has no matrices), `texture_test_fs` (all sampler kinds), `life_cs`
   (SSBO, images), then matrices with `matdemo_vs` and `terrain_vs` (replaces
   `terrain_vs_vk`). Run gates 1, 2, 5.
   *In progress.* `src/mlir/ShaderToSPIRV.cpp` is the
   `convert-shader-to-spirv` pass (one dialect conversion with the stock
   *-to-spirv patterns plus the shader ones; locals as Function variables,
   since mem2reg cannot promote across scf regions); `irgen_spirv_mlir` is
   the drop-in for `irgen_spirv`. Interface kept from the old emitter because
   the hosts depend on it: Location by explicit layout or declaration order,
   one PushConstant Block for scalar/vector/matrix uniforms with the old
   offsets (vec3 = 16 bytes), samplers/images as UniformConstant at
   DescriptorSet 0 with one shared positional binding counter (explicit
   bindings do not advance it). Target SPIR-V 1.3 (Vulkan 1.1 hosts).
   MLIR 22 has no `Step`, `SmoothStep`, `Refract`, `FaceForward` in
   `spirv.GL`, so those are arith expansions. Matrices: products and
   transpose are the dedicated instructions (`MatrixTimesVector/Matrix/
   Scalar`, `VectorTimesMatrix`, `Transpose`), the rest per column, inverse
   and determinant by cofactor expansion (no `MatrixInverse`/`Determinant` in
   MLIR 22), same semantics as the LLVM side; arrays and structs are
   composite extract/insert/construct, a dynamic index goes through a
   Function variable + `AccessChain`. Bool-vector `vector.reduction`
   (`==`/`!=` on vectors and matrices) is an `OpLogicalAnd`/`Or` chain (MLIR
   22 has no `OpAll`/`OpAny`). Storage-image capabilities that
   `spirv-update-vce` does not deduce for format-less images are added by
   `shader-spirv-image-capabilities` (test: `test/mlir/spirv_image_caps.mlir`).
   SSBOs are `struct { T data[]; }` (Block, `ArrayStride` = element size,
   vec3 = 16) in the StorageBuffer class at DescriptorSet 0 with their own
   positional binding counter, as the old emitter (which used Uniform +
   BufferBlock on 1.0); `spirv-update-vce` settles on SPIR-V 1.0 +
   `SPV_KHR_storage_buffer_storage_class` (core in Vulkan 1.1). No
   NonWritable, see §8. Barriers: `barrier()` → `OpControlBarrier(Workgroup,
   Workgroup, AcquireRelease|WorkgroupMemory)`, `memoryBarrier()` /
   `groupMemoryBarrier()` → `OpMemoryBarrier` at Device / Workgroup scope
   (AcquireRelease|Uniform|Workgroup|ImageMemory); no rendering shader uses
   one, so `test/shaders/pipeline/barrier_cs.src` is a spirv-val fixture.
   Status 2026-11-07: 66 of the 78 sources (76 + matrix_ops + barrier_cs)
   pass spirv-val; not yet: `double` stage I/O (two codegen_checks) and the
   ten `compiler_tests` without `@entry`. Gate 5 (`compare_spirv_rv.sh`):
   every animation passes (4 frames) except `galaxy` (documented numerical
   exception, see gate 5), plus `mesh`, `matrix_ops`, and the compute tests
   `life` (all 1000 generations bit-identical) and `blur` (within 1 LSB).

   **discard (2026-11-07).** No shader had used it, and on RISC-V it never
   worked: both generators lowered it to a call of `__frag_discard`, which no
   runtime defines (link error), the rasterizer wrote depth before shading,
   and the packetizer's `live_` mask produced invalid IR (non-dominating
   use) for a discard inside a loop. Now, on the MLIR path:
   - RISC-V: a fragment shader with discard gets a trailing `i32 __live`
     member in `FS_Output` (1 on entry, 0 at a discard) and exports
     `fs_has_discard`; the trampoline (`emit_trampolines.h`) leaves that member
     out of the output layout and writes it as a float into
     `flat_out[fs_output_floats]`, so `fs_invoke`'s ABI is unchanged.
     `pipeline_runtime.cpp` keeps the early depth write unless
     `fs_has_discard` is defined (weak); with it, depth and colour are written
     after shading for live fragments only — scalar via the flat_out slot,
     packet via `live_out`, re-testing depth at flush in queue order (a pixel
     can be queued twice in one batch). The packetizer carries `live_`
     through an alloca across loops whose body contains a discard.
   - SPIR-V: `shader.discard` sets a Private bool; the entry function clears
     it on entry and, before its return, kills the invocation in one
     `spirv.mlir.selection` ending in `spirv.Kill` (a terminator cannot sit
     inside the selection an scf.if becomes).
   - Test: `test/shaders/pipeline/discard_mesh_fs.src` on the jeep through
     the mesh hosts (`discard_mesh` in `frame_tests.sh`, `discard_mesh.rv`
     only, MLIR generator only), discard after the output is computed, in a
     branch and in a loop, compared in scalar and packet mode: PASS, worst
     frame 0.0012 %. Injecting the old bug (depth written for discarded
     fragments) fails it at 0.199 %; on the bunny the same bug stayed under
     the threshold (0.0476 %), hence the jeep.
   - No change for shaders without discard: the shader objects of both trees
     are identical up to stack-slot offsets (the nondeterminism of the then still used `sincos_opt`,
     §8), and mesh / mandelbrot frames rendered with the runtime of `HEAD`
     and the new one are byte-identical in scalar and packet mode (mandelbrot:
     all 300 frames).

   **Uniform linkage (2026-11-07).** Uniforms were `linkonce_odr` in both
   generators; `llvm-link` only pulls in a linkonce definition that is
   referenced, so a uniform declared but unused by the shader vanished while
   the host still referenced it (`extern "C" float uTime`, also `uKd`,
   `width`/`height`, `uW`/`uH`) — an undefined symbol. All existing shaders
   happened to use them (mesh_fs's unused uTime survived via mesh_vs). Now
   `weak_odr`; shader objects identical up to stack-slot offsets.

   **Clip-space convention (2026-11-07).** The language uses OpenGL's clip
   space (y up, z in [-w, w]); the RISC-V rasterizer implements it. The
   SPIR-V backend now converts gl_Position at the vertex shader's output to
   Vulkan's, `(x, -y, (z + w) / 2, w)` (`glToVulkanClip`), so the same
   vertex source renders the same image on both backends with an ordinary
   viewport: `quad_vs.src` no longer flipped y by hand (and on 2026-11-08 was
   merged into `pipeline/scene_vs.src`, so the fragment animations now use
   one vertex source on both backends; the Vulkan target is still called
   `quad.vert.spv`), the mesh host's
   negative-height viewport is gone, and `terrain_vs_vk.src` is deleted (it
   differed from `terrain_vs.src` only in that last line — not in matrices,
   as an earlier version of this plan assumed). The new Vulkan terrain render
   is pixel-identical to the old `terrain_vs_vk` one. `SHADER_SPIRV_IRGEN`
   (default `irgen_spirv_mlir`) selects the SPIR-V generator; the old emitter
   does not convert, so its vertex shaders now render upside down — it is
   diagnostic only until it is deleted. `gl_FragCoord` is not converted
   (Vulkan's origin is upper-left, the rasterizer's lower-left); only
   regression shaders that are not rendered on both backends use it.

   **Face culling is host state (2026-11-07).** The RISC-V rasterizer used to
   cull back faces unconditionally. `PipelineDesc::cull` (None / Back /
   Front, front = counter-clockwise in the framebuffer, as the Vulkan hosts'
   `frontFace`) now carries it, default None like Vulkan; each RISC-V host
   sets what its Vulkan counterpart sets: the mesh host Back, the fragment,
   texture-layer, volume and packet-bench hosts None. A kept back face is set
   up with two vertices swapped. Frames of mandelbrot, matrix and mesh are
   byte-identical with the runtime of `HEAD` and the new one, scalar and
   packet.
   This fixed a real measurement error: **terrain's triangles are clockwise
   on screen, so the RISC-V rasterizer culled almost the whole terrain**
   (≈99.5 % of the frame black, with both generators), while the Vulkan host
   (CULL_MODE_NONE) drew it. The RISC-V side therefore ran the vertex shader
   but almost never the fragment shader. With the fragment host on None,
   terrain passes gate 5 as an ordinary test (scalar and packet, worst frame
   0.0008 %), with `terrain_vs.src` unchanged. **Every RISC-V terrain timing
   taken before 2026-11-07 (thesis, `paper-baseline`, board) is invalid and
   must not be used in the paper**; no such timing is among the stored board
   results under `build/bpi-f3-w8` (fragment suite: mandelbrot, julia).
   `test/shaders/pipeline/matrix_ops_fs.src` is a numeric test of all 17
   matrix ops (one op group per 128-px tile, built as `matrix_ops.rv` only —
   no run/benchmark targets, not in `ANIMATIONS_PROC`, not in `animations/`
   because `profile_bpi_packet.py` globs that directory): SPIR-V vs RISC-V
   0 px off; mutations of transpose, M/N, the dynamic column write and the
   mat4 determinant each fail exactly their own tile. MLIR 22 gotcha: the
   `func.func` conversion pattern is `populateBuiltinFuncToSPIRVPatterns`
   (SPIRVConversion.h), not part of `populateFuncToSPIRVPatterns`, which only
   covers call/return.
6. **Cleanup.** Delete `emit_spirv_from_ir.h`, `terrain_vs_vk.src`, the
   `glsl.mat` wrapper if nothing needs it, and update `ARCHITECTURE.md`,
   `readme.md`, `compare_backends.sh` (the "same LLVM IR" wording becomes
   "same MLIR").
   *Partly done 2026-11-08:* `emit_spirv_from_ir.h`, `main_lib_spirv.cpp`
   (`irgen_spirv`), the `SHADER_SPIRV_IRGEN` switch, the `spirv-headers`
   build dependency and `compare_spirv_rv.sh --diag-old` are gone;
   `irgen_spirv_mlir` is the only SPIR-V generator; `terrain_vs_vk.src` was
   deleted with the clip-space conversion; readme / ARCHITECTURE / TESTING
   describe the MLIR SPIR-V path; the `spirv-validate` target now validates
   its own tree's `SPV_DIR`. Still open: the `glsl.mat` wrapper and
   `compare_backends.sh` wording.
7. **Phase 2 (not this paper).** Packetizer as an MLIR pass on the `shader`
   IR using the `vector` dialect and masks; this is the point where the MLIR
   migration becomes a measurable contribution on its own.

## 6. Risks

- **`scf` has no break/continue.** Handled by predication flags; see §2.
  Measure against baseline early (step 4) because this is the only change that
  can alter RISC-V code quality.
- **GL op coverage in MLIR 22's `spirv.GL` set.** Checked, see §2: `step`,
  `smoothstep`, `inverse`, `determinant`, `outerProduct` are expanded to arith.
- **`discard`.** `spirv.Kill` is a terminator; the flag + Kill-at-exit scheme
  in §2 must be confirmed with spirv-val before the fragment shaders that use
  `discard` are counted as passing.
- **Dynamic indexing of aggregates.** `shader.array.extract` / `mat.column`
  with a non-constant index cannot become `extractvalue` /
  `OpCompositeExtract`; both lowerings need a memory-based expansion
  (alloca + GEP, OpVariable + OpAccessChain) for those cases.
- **Push constants vs uniform buffers.** Today scalar/vector uniforms are one
  push-constant block; keep that (hosts depend on it), add `Offset`
  decorations from the std430-style layout the hosts already assume.
- **Named struct identity.** `VS_Output`/`FS_Output` must come out of the LLVM
  export with those exact names; use `LLVM::LLVMStructType::getIdentified`.
- **Build time.** `libmlir-22-dev` is header-heavy; keep MLIR includes out of
  `compiler_common` headers that the fuzzer and `sema_test` compile.

## 7. Effort

Rough sizes of new code: dialect + TableGen ~600 lines, builder ~2500 lines
(it replaces 3400), LLVM lowering ~800, SPIR-V lowering ~1200, build + tests
~300. Realistic calendar time for one person working on this alongside the
paper text: six to ten weeks to pass all gates, with the RISC-V path usable
after roughly the first third.

## 8. Open items for the next iteration

- **`llc -mattr` does not follow `RV_MARCH`.** `RV_MARCH`/`RV_MABI` now drive
  every GCC/Clang command (`RV_ARCH_FLAGS`), but the shader objects are still
  compiled with a hard-coded `llc ... -mattr=+m,+a,+f,+d,+v`. With
  `-DRV_MARCH=rv64gc` the host side would drop RVV while the shader objects
  keep RVV instructions — a configuration that looks valid and produces
  incompatible objects. Fix with a separate `RV_LLC_MATTR` (or a function that
  derives the LLVM feature list from `RV_MARCH`; GCC `-march` and LLVM
  `-mattr` are different formats, so not a string copy). Since the packet
  path requires RVV, rejecting a configuration without `v` at configure time
  is an acceptable alternative.
- **SSBO access qualifier in the frontend.** `Parser::parseStorageBuffer`
  starts from `isReadOnly = true`, and `StorageBufferDeclAST` knows only
  readonly / writeonly, so a `buffer` without a qualifier (read-write, e.g.
  `test/shaders/pipeline/barrier_cs.src`) is marked readonly, and sema does
  not reject stores into a readonly buffer. Harmless so far (neither the old
  emitter nor the RISC-V side used the flag), but it means the flag cannot
  drive `NonWritable`/`NonReadable` on the SPIR-V side, which therefore
  emits neither. Fix: a three-state access (readonly / writeonly / read-write)
  in parser, AST and builder, and a sema error for a store into a readonly
  buffer (plus a test in `test/shaders/reject`).
- **discard with the old generator.** `irgen_riscv` still lowers discard to
  a call of the undefined `__frag_discard`; only the MLIR generator has the
  live-flag ABI. Fine while the old generator is only the comparison
  baseline; it goes away with it.
- **texture_test and gate 1 — decision deferred** (2026-11-08) until the set
  of experiments for the paper is chosen. The benchmark is two different
  sources by design (TMU vs ALU): `texture_test_fs.src` computes the marble
  texture with sin/cos on the CPU, `texture_test_gpu_fs.src` samples a
  prebuilt texture through the GPU's sampler. Both compile on both paths and
  pass spirv-val, but they are not the same source and their frames are not
  expected to agree, so they are not in gate 5. Options: keep it as a
  documented exception to "same source" (if it stays in the paper), or drop
  it from the suite (if it does not).
