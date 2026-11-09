cmake_minimum_required(VERSION 3.20)
project(GLSLCompiler LANGUAGES CXX VERSION 0.1)

# Toolchain
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # IDE / clangd

# Default warnings
add_compile_options(-Wall -Wextra)

# Pin LLVM tools to the same major version (default: LLVM 22) to avoid ABI drift.
# Explicit -DLLVM_DIR overrides the default search path.
find_package(LLVM 22 CONFIG QUIET)
if(NOT LLVM_FOUND)
    find_package(LLVM CONFIG REQUIRED)
endif()
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} (cmake dir: ${LLVM_CMAKE_DIR})")
list(APPEND CMAKE_MODULE_PATH ${LLVM_CMAKE_DIR})

# Versioned LLVM tool binaries — same major as the library we link.
find_program(LLVM_OPT_BIN  NAMES opt-${LLVM_VERSION_MAJOR} opt REQUIRED)
find_program(LLVM_LLC_BIN  NAMES llc-${LLVM_VERSION_MAJOR} llc REQUIRED)
find_program(LLVM_LINK_BIN NAMES llvm-link-${LLVM_VERSION_MAJOR} llvm-link REQUIRED)
# Surface the major version to the test/bench scripts (they default to 22 and
# honour $LLVM_VER); CMake writes it next to the packet width, see below.
set(LLVM_VER ${LLVM_VERSION_MAJOR})

# MLIR — same install prefix and exact version as the LLVM found above
# MLIRConfig.cmake itself insists on the EXACT LLVM version, so a mismatched
# pair cannot configure. AddMLIR provides the TableGen helpers the dialect
# definition uses. Ubuntu/apt.llvm.org ship MLIR as one shared library (target
# `MLIR`, libMLIR.so) next to libLLVM.so; link that rather than the ~300
# static pieces.
find_package(MLIR CONFIG REQUIRED
             HINTS ${LLVM_CMAKE_DIR}/../mlir ${LLVM_INSTALL_PREFIX}/lib/cmake/mlir)
message(STATUS "Found MLIR (cmake dir: ${MLIR_CMAKE_DIR})")
list(APPEND CMAKE_MODULE_PATH ${MLIR_CMAKE_DIR})
include(TableGen)
include(AddLLVM)
include(AddMLIR)
message(STATUS "  opt:       ${LLVM_OPT_BIN}")
message(STATUS "  llc:       ${LLVM_LLC_BIN}")
message(STATUS "  llvm-link: ${LLVM_LINK_BIN}")

find_package(fmt REQUIRED)
find_package(Vulkan REQUIRED)

# ── RISC-V target toolchain ──────────────────────────────────────────────────
# Two supported modes:
#   native — configured ON riscv64 hardware (e.g. Banana Pi F3). The system
#            compiler IS the RISC-V compiler, .rv binaries are executed directly,
#            and no QEMU or /usr/riscv64-linux-gnu sysroot is involved.
#   cross  — configured on another host. Needs riscv64-linux-gnu-g++, and QEMU
#            to run anything that was built.
# The plain `g++` fallback is valid ONLY natively. Accepting it on an x86 host
# would silently pick the host compiler for every rv-* target and then fail deep
# inside an unrelated custom command on -march=rv64gcv.
if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^riscv64$")
    set(RISCV_NATIVE TRUE)
    # System g++ FIRST natively. riscv64-linux-gnu-g++ may also be installed here
    # (the cross package targets the same arch), but it builds against the
    # /usr/riscv64-linux-gnu sysroot rather than the running system's. Preferring
    # it would also disagree with bench_common.sh, which uses plain g++ natively —
    # and those scripts compile pipeline_runtime.cpp against CMake-built shader
    # objects, so both must go through the same toolchain.
    find_program(CROSS_CXX_BIN NAMES g++ c++ riscv64-linux-gnu-g++)
else()
    set(RISCV_NATIVE FALSE)
    find_program(CROSS_CXX_BIN NAMES riscv64-linux-gnu-g++)
endif()
if(CROSS_CXX_BIN AND RISCV_NATIVE)
    message(STATUS "  RISC-V target: native (${CROSS_CXX_BIN})")
elseif(CROSS_CXX_BIN)
    message(STATUS "  RISC-V target: cross (${CROSS_CXX_BIN})")
else()
    message(STATUS "  RISC-V target: no compiler found (rv-* targets disabled)")
endif()

# clang is used to compile `src/runtime/tex_inline.cpp` to RV LLVM bitcode for
# linking into shader modules (eliminates the per-fragment cross-TU call to
# the bilinear sampler). Required when CROSS_CXX_BIN is set.
find_program(CLANG_CXX_BIN NAMES clang++-${LLVM_VERSION_MAJOR} clang++)
if(CROSS_CXX_BIN AND NOT CLANG_CXX_BIN)
    message(FATAL_ERROR
        "clang++ not found but RISC-V cross-compile is enabled.\n"
        "Install clang-${LLVM_VERSION_MAJOR} (the LLVM version found above) so\n"
        "tex_inline.cpp can be compiled to bitcode for the shader-IR link step.")
endif()
if(CLANG_CXX_BIN)
    message(STATUS "  clang++:   ${CLANG_CXX_BIN}")
endif()
# How a built .rv binary is launched. Natively it is executed as-is; only a
# cross build needs the emulator and its sysroot. RISCV_SIM is prepended to every
# rv-* run target, so an empty value means "run it directly".
#
# Deliberately NOT a cache variable. It is derived from RISCV_NATIVE/QEMU_RISCV,
# and `set(... CACHE ...)` is a no-op once the entry exists — so a build tree
# first configured while QEMU was installed would keep prepending that emulator
# path forever, even after this file learned to detect native hardware, and the
# STATUS line below would cheerfully report "native" while the run targets tried
# to exec something else. unset() clears the entry left behind by older configures.
find_program(QEMU_RISCV    NAMES qemu-riscv64-static qemu-riscv64)
unset(RISCV_SIM CACHE)
if(RISCV_NATIVE)
    set(RISCV_SIM "")
    message(STATUS "  RISC-V execution: native (no emulator)")
elseif(QEMU_RISCV)
    set(RISCV_SIM "${QEMU_RISCV}" "-L" "/usr/riscv64-linux-gnu")
    message(STATUS "  RISC-V execution: ${QEMU_RISCV} (emulated)")
else()
    set(RISCV_SIM "")
    message(STATUS "  RISC-V execution: qemu-riscv64 not found (rv-* run targets will skip)")
endif()
# Whether a built .rv can be executed at all. With a cross compiler but no
# emulator RISCV_SIM is empty, and an rv-* run target would try to exec the
# RISC-V binary on the host; add_benchmark_run_target drops rv-* targets
# unless this holds (the .rv binaries themselves are still built).
if(RISCV_NATIVE OR QEMU_RISCV)
    set(RISCV_CAN_RUN TRUE)
else()
    set(RISCV_CAN_RUN FALSE)
endif()

# ── RISC-V arch/ABI flags for the target compiler ────────────────────────────
# The V extension is not optional here: pipeline_runtime.cpp and the compiled
# shader object exchange `<4 x float>` in v-registers (see __tex2d_sample), so
# host and shader must agree on it. A toolchain that rejects rv64gcv would build
# an ABI-incompatible runtime, so this is checked at configure time rather than
# left to fail — or worse, silently mismatch — much later in the build.
set(RV_MARCH "rv64gcv" CACHE STRING "-march for the RISC-V target compiler")
set(RV_MABI  "lp64d"   CACHE STRING "-mabi for the RISC-V target compiler")
set(RV_ARCH_FLAGS -march=${RV_MARCH} -mabi=${RV_MABI})
if(CROSS_CXX_BIN)
    set(_rv_probe_src ${CMAKE_BINARY_DIR}/_rv_arch_probe.cpp)
    set(_rv_probe_obj ${CMAKE_BINARY_DIR}/_rv_arch_probe.o)
    file(WRITE ${_rv_probe_src} "int main(){return 0;}\n")
    execute_process(
        COMMAND ${CROSS_CXX_BIN} ${RV_ARCH_FLAGS} -c ${_rv_probe_src} -o ${_rv_probe_obj}
        RESULT_VARIABLE _rv_arch_rc ERROR_VARIABLE _rv_arch_err OUTPUT_QUIET)
    file(REMOVE ${_rv_probe_src} ${_rv_probe_obj})
    if(NOT _rv_arch_rc EQUAL 0)
        message(FATAL_ERROR
            "${CROSS_CXX_BIN} rejects '-march=${RV_MARCH} -mabi=${RV_MABI}':\n"
            "${_rv_arch_err}\n"
            "On native RISC-V hardware this usually means the system GCC predates\n"
            "RVV 1.0 support — install a newer g++ (GCC 13+), or point the build at\n"
            "one with -DCMAKE_PREFIX_PATH / -DCROSS_CXX_BIN=/path/to/g++.\n"
            "Overriding with -DRV_MARCH=rv64gc drops the V extension: the packet\n"
            "path is then lowered to scalar code and the vector-return ABI shared\n"
            "with the shader object no longer holds.")
    endif()
    message(STATUS "  RISC-V arch flags: ${RV_MARCH} / ${RV_MABI}")
endif()

# ── SPMD packet width (f32 lanes) — adapts to the target RVV VLEN ────────────
# "auto": VLEN/32 on a native RISC-V build (probe the vlenb CSR at configure),
# else 4 (QEMU user-mode defaults to VLEN=128). An integer overrides. Baked into
# the emitted .rv IR (kW) and the runtime (PACKET_W); a startup guard aborts on a
# mismatch. Both MUST agree or the SoA stride disagrees and the output is wrong.
set(SHADER_PACKET_WIDTH "auto" CACHE STRING
    "SPMD f32 lane count: 'auto' = VLEN/32 on native RISC-V else 4, or an integer.")
if(SHADER_PACKET_WIDTH STREQUAL "auto")
    set(_PKT_W 4)
    if(RISCV_NATIVE AND CROSS_CXX_BIN)
        file(WRITE ${CMAKE_BINARY_DIR}/_vlenb_probe.cpp
"#include <cstdio>\nint main(){unsigned long v;__asm__ volatile(\"csrr %0, vlenb\":\"=r\"(v));printf(\"%lu\\n\",v*8);return 0;}\n")
        execute_process(
            COMMAND ${CROSS_CXX_BIN} -O2 ${RV_ARCH_FLAGS}
                    ${CMAKE_BINARY_DIR}/_vlenb_probe.cpp -o ${CMAKE_BINARY_DIR}/_vlenb_probe
            RESULT_VARIABLE _probe_cc)
        if(_probe_cc EQUAL 0)
            execute_process(COMMAND ${CMAKE_BINARY_DIR}/_vlenb_probe
                            OUTPUT_VARIABLE _vlen OUTPUT_STRIP_TRAILING_WHITESPACE
                            RESULT_VARIABLE _probe_run)
            if(_probe_run EQUAL 0 AND _vlen GREATER 0)
                math(EXPR _PKT_W "${_vlen} / 32")
            endif()
        endif()
        file(REMOVE ${CMAKE_BINARY_DIR}/_vlenb_probe.cpp ${CMAKE_BINARY_DIR}/_vlenb_probe)
    endif()
else()
    set(_PKT_W ${SHADER_PACKET_WIDTH})
endif()
if(NOT _PKT_W MATCHES "^(4|8|16)$")
    message(FATAL_ERROR "SHADER_PACKET_WIDTH resolved to '${_PKT_W}' — must be 4, 8, or 16.")
endif()
math(EXPR _PKT_VLEN "${_PKT_W} * 32")
message(STATUS "  SPMD packet width: ${_PKT_W} lanes (target VLEN ${_PKT_VLEN} bits)")
# Surface the width to bench scripts that cross-compile pipeline_runtime.cpp
# outside CMake (they source packet_width.env via bench_common.sh).
file(WRITE ${CMAKE_BINARY_DIR}/packet_width.env
     "SHADER_PACKET_WIDTH=${_PKT_W}\nLLVM_VER=${LLVM_VER}\n")

include(ProcessorCount)
ProcessorCount(NTHREADS)
if(NTHREADS EQUAL 0)
    set(NTHREADS 4)
endif()

# Output subdirs under the build tree. Bench scripts hard-code these as
# build/riscv, build/spirv, build/llvm — keep in sync if changed.
set(RISCV_DIR ${CMAKE_BINARY_DIR}/riscv)
set(SPV_DIR   ${CMAKE_BINARY_DIR}/spirv)
set(LLVM_DIR_ ${CMAKE_BINARY_DIR}/llvm)
file(MAKE_DIRECTORY ${RISCV_DIR} ${SPV_DIR} ${LLVM_DIR_})

# Build-time directory creation: `clean` removes these dirs (see
# ADDITIONAL_CLEAN_FILES below), and CMake only runs file(MAKE_DIRECTORY ...)
# at configure time — so we need a build-time hook to recreate them.
# Every target that writes here depends on _output_dirs.
set(_OUTPUT_DIRS_STAMP ${CMAKE_BINARY_DIR}/.output_dirs.stamp)
add_custom_command(
    OUTPUT ${_OUTPUT_DIRS_STAMP}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${RISCV_DIR} ${SPV_DIR} ${LLVM_DIR_}
    COMMAND ${CMAKE_COMMAND} -E touch ${_OUTPUT_DIRS_STAMP}
    VERBATIM)
add_custom_target(_output_dirs DEPENDS ${_OUTPUT_DIRS_STAMP})

# ─────────────────────────────────────────────────────────────────────────────
# Shared compiler library — the lexer/parser/AST/codegen, used by all 3 tools
# ─────────────────────────────────────────────────────────────────────────────
add_library(compiler_common STATIC
    src/frontend/lexer/lexer.cpp
    src/frontend/parser/parser.cpp
    src/frontend/sema/sema.cpp
    src/frontend/ast/ast.cpp
    src/frontend/ast/ast_context.cpp
    src/codegen/codegen_state/codegen_state.cpp
    src/codegen/helpers/call_helpers.cpp
    src/codegen/helpers/assignment_helpers.cpp
)
target_include_directories(compiler_common PUBLIC
    ${CMAKE_SOURCE_DIR}
    ${LLVM_INCLUDE_DIRS}
)
target_compile_definitions(compiler_common PUBLIC ${LLVM_DEFINITIONS})
# The apt.llvm.org / Ubuntu packages ship LLVM as one shared library
# (libLLVM-<ver>.so, CMake target `LLVM`); link it directly.
target_link_libraries(compiler_common PUBLIC LLVM fmt::fmt)
set_property(TARGET compiler_common PROPERTY POSITION_INDEPENDENT_CODE ON)

# ─────────────────────────────────────────────────────────────────────────────
# Standalone lexer unit test — links only lexer.cpp (no LLVM, no parser).
# The buffer-backed Lexer is the one cleanly unit-isolatable component.
# ─────────────────────────────────────────────────────────────────────────────
add_executable(lexer_test test/lexer_test.cpp src/frontend/lexer/lexer.cpp)
target_include_directories(lexer_test PRIVATE ${CMAKE_SOURCE_DIR}/src/frontend)
set_target_properties(lexer_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
enable_testing()
add_test(NAME lexer_test COMMAND lexer_test)

# ─────────────────────────────────────────────────────────────────────────────
# Sema type-stamp test — links compiler_common (parser + sema + AST) and checks
# that SemanticAnalyzer stamps the expected glsl::Type on expression nodes.
# ─────────────────────────────────────────────────────────────────────────────
add_executable(sema_test test/sema_test.cpp)
target_link_libraries(sema_test PRIVATE compiler_common)
target_include_directories(sema_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
set_target_properties(sema_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME sema_test COMMAND sema_test)

# ─────────────────────────────────────────────────────────────────────────────
# MLIR build-integration smoke - Links the MLIR shared
# library and exercises both exits the migration depends on: the to-llvm
# conversions + translateModuleToLLVMIR, and spirv::serialize. The ctest
# wrapper validates the outputs with llvm-as and spirv-val.
# ─────────────────────────────────────────────────────────────────────────────
# Script-driven tests get the paths of THIS build tree. The scripts default
# to $ROOT/build, so without these a ctest run in any other tree (build-mlir)
# silently tested build/'s tools and tex_inline.bc. Tests that exercise the
# old generator also get its path here, since IRGEN defaults to build/ too.
set(_TREE_ENV "BUILD_DIR=${CMAKE_BINARY_DIR}" "TEXBC=${LLVM_DIR_}/tex_inline.bc")
set(_OLD_IRGEN "IRGEN=${RISCV_DIR}/irgen_riscv")

add_executable(mlir_smoke test/mlir_smoke.cpp)
target_include_directories(mlir_smoke PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
target_compile_definitions(mlir_smoke PRIVATE ${LLVM_DEFINITIONS})
target_link_libraries(mlir_smoke PRIVATE MLIR LLVM)
target_link_options(mlir_smoke PRIVATE -Wl,--export-dynamic)  # see src/mlir/CMakeLists.txt
set_target_properties(mlir_smoke PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME mlir_smoke
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_mlir_smoke.sh --no-build)
set_tests_properties(mlir_smoke PROPERTIES ENVIRONMENT "LLVM_VER=${LLVM_VER};${_TREE_ENV}")

# ─────────────────────────────────────────────────────────────────────────────
# The `shader` dialect (MLIR_PLAN.md step 2): TableGen + verifiers in
# src/mlir, the shader-opt tool, and the test/mlir/*.mlir regression files
# (round-trip + FileCheck, and --verify-diagnostics for the invalid cases).
# mlir-tblgen is taken from the same LLVM install as the libraries.
# ─────────────────────────────────────────────────────────────────────────────
set(MLIR_TABLEGEN_EXE ${LLVM_TOOLS_BINARY_DIR}/mlir-tblgen)
add_subdirectory(src/mlir)
# FileCheck gates shader_dialect / ir_checks_mlir here and ir_checks below, so
# it is looked up before its first use. (FILECHECK_EXE is a cache variable:
# found later, it would only take effect from the second configure of a fresh
# tree, and the first one would silently register none of these tests.)
find_program(FILECHECK_EXE NAMES FileCheck-${LLVM_VERSION_MAJOR} FileCheck)
if(FILECHECK_EXE)
    add_test(NAME shader_dialect
             COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_mlir_dialect_tests.sh --no-build)
    set_tests_properties(shader_dialect PROPERTIES
        ENVIRONMENT "FILECHECK=${FILECHECK_EXE};LLVM_VER=${LLVM_VER};${_TREE_ENV}")
endif()
# Step 3: every accepted shader source builds as a verified shader-dialect
# module through irgen_mlir and re-parses through shader-opt.
add_test(NAME mlir_builder
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_mlir_builder_tests.sh --no-build)
set_tests_properties(mlir_builder PROPERTIES ENVIRONMENT "${_TREE_ENV}")
# Step 4: the same sources through irgen_riscv_mlir produce llvm-as-clean IR
# with the runtime's entry symbols, and the executable numeric gates pass with
# the MLIR generator substituted for irgen_riscv.
add_test(NAME mlir_riscv
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_mlir_riscv_tests.sh --no-build)
set_tests_properties(mlir_riscv PROPERTIES ENVIRONMENT "LLVM_VER=${LLVM_VER};${_TREE_ENV}")
# Step 5: the same sources through irgen_spirv_mlir pass spirv-val (vulkan1.1);
# every source has an @entry (compiler_tests included).
find_program(SPIRV_VAL_FOR_MLIR NAMES spirv-val)
if(SPIRV_VAL_FOR_MLIR)
    add_test(NAME mlir_spirv
             COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_mlir_spirv_tests.sh --no-build)
    set_tests_properties(mlir_spirv PROPERTIES ENVIRONMENT "SPIRV_VAL=${SPIRV_VAL_FOR_MLIR};${_TREE_ENV}")
endif()
add_test(NAME matrix_numeric_mlir
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_matrix_numeric.sh)
set_tests_properties(matrix_numeric_mlir PROPERTIES
    ENVIRONMENT "LLVM_VER=${LLVM_VER};IRGEN=${RISCV_DIR}/irgen_riscv_mlir;${_TREE_ENV}")
add_test(NAME sampler_numeric_mlir
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_sampler_numeric.sh)
set_tests_properties(sampler_numeric_mlir PROPERTIES
    ENVIRONMENT "LLVM_VER=${LLVM_VER};IRGEN=${RISCV_DIR}/irgen_riscv_mlir;${_TREE_ENV}")
add_test(NAME packet_test_mlir
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_packet_test.sh)
set_tests_properties(packet_test_mlir PROPERTIES
    ENVIRONMENT "IRGEN=${RISCV_DIR}/irgen_riscv_mlir;${_TREE_ENV}")
if(FILECHECK_EXE)
    # The same property tests with their CHECK-MLIR expectations: most fold to
    # constants on the MLIR path (inline + mem2reg), which pins the semantics
    # (postfix value, short-circuit result, inout write-back) even harder.
    add_test(NAME ir_checks_mlir
             COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_ir_checks.sh --no-build)
    set_tests_properties(ir_checks_mlir PROPERTIES ENVIRONMENT
        "FILECHECK=${FILECHECK_EXE};LLVM_VER=${LLVM_VER};IRGEN=${RISCV_DIR}/irgen_riscv_mlir;CHECK_PREFIX=CHECK-MLIR;${_TREE_ENV}")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# IR-shape regression tests (FileCheck). Validity (llvm-as in run_tests.sh) can't
# catch *where* an instruction lands — these pin properties that can silently
# regress: && / || short-circuit, and a ternary's widening cast sitting in the
# arm block (PHI dominance). Each test/shaders/codegen_checks/*.src carries its
# own `# CHECK:` directives. Opt-in on FileCheck being installed; runs the
# already-built irgen_riscv (so it must be in the default build, which it is).
# FILECHECK_EXE is looked up above, before the MLIR tests that also need it.
# ─────────────────────────────────────────────────────────────────────────────
if(FILECHECK_EXE)
    add_test(NAME ir_checks
             COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_ir_checks.sh --no-build)
    set_tests_properties(ir_checks PROPERTIES
        ENVIRONMENT "FILECHECK=${FILECHECK_EXE};LLVM_VER=${LLVM_VER};${_OLD_IRGEN};${_TREE_ENV}")
else()
    message(STATUS "FileCheck not found — skipping ir_checks regression test")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Shaders that must be REJECTED, and with which diagnostic. run_tests.sh only
# proves valid shaders compile — nothing proved invalid ones are caught, which
# is how a unary minus on a struct came to abort the compiler and how mat4*ivec4
# came to emit ill-typed IR. Each test/shaders/reject/*.src carries its own
# `# EXPECT-ERROR:` directives. Runs the already-built irgen_riscv.
# ─────────────────────────────────────────────────────────────────────────────
add_test(NAME reject_tests
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_reject_tests.sh --no-build)
set_tests_properties(reject_tests PROPERTIES ENVIRONMENT "${_OLD_IRGEN};${_TREE_ENV}")

# ─────────────────────────────────────────────────────────────────────────────
# Executable matrix arithmetic tests. FileCheck pins IR shape and llvm-as proves
# it is well-formed, but neither computes anything — a transposed multiply or a
# mat3 column read at the wrong stride passes both. This links the emitted IR
# with a C++ driver and checks numbers. Needs clang-${LLVM_VERSION_MAJOR}; skipped if absent.
# ─────────────────────────────────────────────────────────────────────────────
add_test(NAME matrix_numeric
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_matrix_numeric.sh)
set_tests_properties(matrix_numeric PROPERTIES ENVIRONMENT "LLVM_VER=${LLVM_VER};${_OLD_IRGEN};${_TREE_ENV}")

# Executable sampler/image test: binds real cube-face / 3D-slice / array-layer /
# storage-image data and checks the runtime samples it (not a placeholder slice).
add_test(NAME sampler_numeric
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_sampler_numeric.sh)
set_tests_properties(sampler_numeric PROPERTIES ENVIRONMENT "LLVM_VER=${LLVM_VER};${_OLD_IRGEN};${_TREE_ENV}")

# ─────────────────────────────────────────────────────────────────────────────
# Route B Phase 1: SPMD `fs_packet` packetizer regression (emit-only — checks the
# packetizer produces the right width-agnostic vectorized IR shape). Runs the
# already-built irgen_riscv; no runtime/toolchain needed.
# ─────────────────────────────────────────────────────────────────────────────
add_test(NAME packet_test
         COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_packet_test.sh)
set_tests_properties(packet_test PROPERTIES ENVIRONMENT "${_OLD_IRGEN};${_TREE_ENV}")

# Packet-width RUNTIME gate: links pipeline_runtime.cpp and runs under QEMU to
# check the VLEN banner + the build-width guard (a shader/runtime width mismatch
# must abort loudly, not corrupt the SoA silently). Drives a target so the shader
# object it needs is built first; the script self-skips if cross-cc/QEMU absent.
# ─────────────────────────────────────────────────────────────────────────────
add_custom_target(packet-runtime
    COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_packet_runtime.sh
    DEPENDS mandelbrot_rv.o
    USES_TERMINAL)
add_test(NAME packet_runtime
         COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target packet-runtime)

# ─────────────────────────────────────────────────────────────────────────────
# Static SPIR-V vs RISC-V backend comparison (test/script/compare_backends.sh).
# The test drives the `compare-backends` target, which first builds the .spv and
# _rv.o artifacts it reads, then prints the per-shader table — so it is
# self-contained. Needs python3 (the SPIR-V opcode counter); skipped if absent.
# ─────────────────────────────────────────────────────────────────────────────
find_program(PYTHON3_EXE NAMES python3)
if(PYTHON3_EXE AND UNIX)
    add_test(NAME packet_benchmark_harness
        COMMAND ${PYTHON3_EXE} ${CMAKE_SOURCE_DIR}/test/script/test_packet_benchmark.py)
    set_tests_properties(packet_benchmark_harness PROPERTIES TIMEOUT 180)
    add_test(NAME benchmark_modes
        COMMAND ${PYTHON3_EXE} ${CMAKE_SOURCE_DIR}/test/script/test_benchmark_modes.py)
    set_tests_properties(benchmark_modes PROPERTIES TIMEOUT 60)
endif()
if(PYTHON3_EXE)
    add_test(NAME compare_backends
             COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target compare-backends)
else()
    message(STATUS "python3 not found — skipping compare_backends test")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# SPIR-V validation. The emitter fails silently by design (unsupported types
# return id 0, unhandled constants become OpConstantNull, the binary-op switch
# defaults to FAdd), so a malformed module reaches disk with a zero exit code —
# nothing else in the suite would notice. Drives the `spirv-validate` target,
# which builds the .spv it reads, so it is self-contained. Needs spirv-val.
# ─────────────────────────────────────────────────────────────────────────────
find_program(SPIRV_VAL_EXE NAMES spirv-val)
if(SPIRV_VAL_EXE)
    add_test(NAME spirv_validate
             COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target spirv-validate)
else()
    message(STATUS "spirv-val not found — skipping spirv_validate test")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Parser fuzzer (libFuzzer). Opt-in: requires clang with -fsanitize=fuzzer.
# Built only when CMAKE_CXX_COMPILER is clang and ENABLE_FUZZER is ON.
# Use a SEPARATE build tree: CMake cannot switch the compiler in an existing
# cache, and reconfiguring the normal build with clang + sanitizers would
# rebuild every shader object and invalidate whatever is in benchmark-results.
#   cmake -B build-fuzz -DENABLE_FUZZER=ON -DCMAKE_CXX_COMPILER=clang++-22
#   cmake --build build-fuzz --target parser_fuzz
#   ./build-fuzz/parser_fuzz -max_total_time=30
# Build-isolated from compiler_common so we get a clean instrumented build
# (libFuzzer doesn't mix with non-instrumented TUs in the same binary).
# ─────────────────────────────────────────────────────────────────────────────
option(ENABLE_FUZZER "Build libFuzzer-based parser fuzzer (requires clang)" OFF)
if(ENABLE_FUZZER)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR
            "ENABLE_FUZZER=ON requires Clang (have ${CMAKE_CXX_COMPILER_ID}). "
            "Re-run cmake with -DCMAKE_CXX_COMPILER=clang++-${LLVM_VERSION_MAJOR}")
    endif()
    add_executable(parser_fuzz
        test/fuzz/parser_fuzz.cpp
        src/frontend/lexer/lexer.cpp
        src/frontend/parser/parser.cpp
        src/frontend/sema/sema.cpp
        src/frontend/ast/ast.cpp
        src/frontend/ast/ast_context.cpp
        src/codegen/codegen_state/codegen_state.cpp
        src/codegen/helpers/call_helpers.cpp
        src/codegen/helpers/assignment_helpers.cpp
    )
    target_include_directories(parser_fuzz PRIVATE
        ${CMAKE_SOURCE_DIR} ${LLVM_INCLUDE_DIRS})
    target_compile_definitions(parser_fuzz PRIVATE ${LLVM_DEFINITIONS})
    target_compile_options(parser_fuzz PRIVATE
        -fsanitize=fuzzer,address,undefined -g -O1 -fno-omit-frame-pointer)
    target_link_options(parser_fuzz PRIVATE
        -fsanitize=fuzzer,address,undefined)
    target_link_libraries(parser_fuzz PRIVATE LLVM fmt::fmt)
    set_target_properties(parser_fuzz PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    message(STATUS "  parser_fuzz: enabled (clang ${CMAKE_CXX_COMPILER_VERSION})")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Compiler tool binaries
# ─────────────────────────────────────────────────────────────────────────────
add_executable(irgen_riscv src/codegen/emit/main_lib_riscv.cpp)
target_link_libraries(irgen_riscv PRIVATE compiler_common)
target_include_directories(irgen_riscv PRIVATE ${CMAKE_SOURCE_DIR}/src)
# Bakes kW into the emitted .rv IR — must match the runtime's PACKET_W.
target_compile_definitions(irgen_riscv PRIVATE SHADER_PACKET_WIDTH=${_PKT_W})
set_target_properties(irgen_riscv PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${RISCV_DIR})
add_dependencies(irgen_riscv _output_dirs)

# Which generator the RISC-V shader targets use (MLIR_PLAN.md step 4).
#   irgen_riscv       — the AST → LLVM IR generator the paper baseline uses
#   irgen_riscv_mlir  — AST → shader dialect → LLVM IR (src/mlir)
# Both emit the same ABI, so everything after the .ll is shared. The choice
# is a cache entry so a build tree can be flipped with -DSHADER_RISCV_IRGEN=…
# and rebuilt; the bench scripts record the generator in their manifests.
set(SHADER_RISCV_IRGEN "irgen_riscv" CACHE STRING
    "RISC-V shader IR generator target: irgen_riscv or irgen_riscv_mlir")
set_property(CACHE SHADER_RISCV_IRGEN PROPERTY STRINGS irgen_riscv irgen_riscv_mlir)
set(RV_IRGEN ${SHADER_RISCV_IRGEN})
message(STATUS "  RISC-V IR generator: ${RV_IRGEN}")

# The SPIR-V shader targets use irgen_spirv_mlir (AST → shader dialect →
# spirv dialect, src/mlir; MLIR_PLAN.md step 5). The old hand-written
# LLVM IR → SPIR-V emitter (irgen_spirv) was deleted on 2026-11-08.
set(SPV_IRGEN irgen_spirv_mlir)
unset(SHADER_SPIRV_IRGEN CACHE)  # the former generator switch

# ─────────────────────────────────────────────────────────────────────────────
# Vulkan host binaries (renderers + benchmark hosts)
# ─────────────────────────────────────────────────────────────────────────────
function(add_vulkan_host name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE Vulkan::Vulkan fmt::fmt)
    target_compile_options(${name} PRIVATE -O2 -Wno-missing-field-initializers)
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${SPV_DIR})
    add_dependencies(${name} _output_dirs)
endfunction()

add_vulkan_host(spirv_vulkan_host         test/vk_host/vk_host_fragment.cpp)
add_vulkan_host(spirv_vulkan_compute_host test/vk_host/vk_host_compute_blur.cpp)
add_vulkan_host(spirv_vulkan_life_host    test/vk_host/vk_host_compute.cpp)
add_vulkan_host(spirv_vulkan_mesh_host    test/vk_host/vk_host_mesh.cpp)
add_vulkan_host(spirv_vulkan_texture_host test/vk_host/vk_host_texture.cpp)
add_vulkan_host(spirv_vulkan_volume_host  test/vk_host/vk_host_volume.cpp)
add_vulkan_host(spirv_vulkan_volume_cs_host test/vk_host/vk_host_volume_cs.cpp)

# GPU Vulkan under WSL2. The NVIDIA WSL driver projects only CUDA/D3D12 into
# Linux — there is no native Vulkan ICD and no /dev/nvidia*, so vkEnumerate‑
# PhysicalDevices sees lavapipe (CPU) and nothing else. Mesa's Dozen driver
# implements Vulkan over D3D12, which is what WSL does expose via /dev/dxg.
# Point DZN_ICD at its manifest to make the vk-* run targets use the real GPU:
#   cmake -B build -DDZN_ICD=/opt/mesa-dzn/share/vulkan/icd.d/dzn_icd.x86_64.json
# Left empty, the run targets use whatever the loader picks by default.
set(DZN_ICD "" CACHE FILEPATH
    "dzn_icd.x86_64.json enabling GPU Vulkan over D3D12 (WSL2)")
if(DZN_ICD)
    set(VK_RUN_ENV ${CMAKE_COMMAND} -E env
        "VK_ICD_FILENAMES=${DZN_ICD}" "LD_LIBRARY_PATH=/usr/lib/wsl/lib")
    message(STATUS "  Vulkan ICD override: ${DZN_ICD}")
else()
    set(VK_RUN_ENV "")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Shader compilation: helper functions
# ─────────────────────────────────────────────────────────────────────────────
set(ANIM_SHADER_DIR ${CMAKE_SOURCE_DIR}/test/shaders/animations)
set(PIPELINE_DIR    ${CMAKE_SOURCE_DIR}/src/runtime)
set(RV_HOST_SRC     ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_fragment.cpp)
set(SCENE_VS_SRC    ${CMAKE_SOURCE_DIR}/test/shaders/pipeline/scene_vs.src)

# tex_inline.bc — bilinear sampler compiled to RV LLVM bitcode for linking
# into shader modules. With both functions marked `always_inline`, opt -O3
# substitutes the body at every fragment-shader call site, eliminating the
# per-fragment cross-TU function-call overhead.
if(CLANG_CXX_BIN)
    set(TEX_INLINE_SRC ${PIPELINE_DIR}/tex_inline.cpp)
    set(TEX_INLINE_BC  ${LLVM_DIR_}/tex_inline.bc)
    add_custom_command(
        OUTPUT  ${TEX_INLINE_BC}
        COMMAND ${CLANG_CXX_BIN} -O1 -emit-llvm -c -std=c++20
                --target=riscv64-linux-gnu
                ${RV_ARCH_FLAGS}
                -I${PIPELINE_DIR}
                ${TEX_INLINE_SRC}
                -o ${TEX_INLINE_BC}
        DEPENDS ${TEX_INLINE_SRC} ${PIPELINE_DIR}/tex_inline.h _output_dirs
        COMMENT "[bc]  tex_inline.bc"
        VERBATIM)
    add_custom_target(tex_inline.bc DEPENDS ${TEX_INLINE_BC})

    # vec_math.bc — vector sin/cos as plain arithmetic. RVV has no vector libm,
    # so llvm.sin.vNf32 is scalarized by llc into W separate sinf calls: the
    # packet path then issues exactly as many libm calls as the scalar path and
    # pays the pack/unpack on top. Linked in the same way as tex_inline.bc, but
    # it MUST also get -DSHADER_PACKET_WIDTH — its vector width has to match the
    # emitter's kW, whereas tex_inline works on scalars and does not care.
    set(VEC_MATH_SRC ${PIPELINE_DIR}/vec_math.cpp)
    set(VEC_MATH_BC  ${LLVM_DIR_}/vec_math.bc)
    add_custom_command(
        OUTPUT  ${VEC_MATH_BC}
        COMMAND ${CLANG_CXX_BIN} -O1 -emit-llvm -c -std=c++20
                --target=riscv64-linux-gnu
                ${RV_ARCH_FLAGS}
                -DSHADER_PACKET_WIDTH=${_PKT_W}
                -I${PIPELINE_DIR}
                ${VEC_MATH_SRC}
                -o ${VEC_MATH_BC}
        DEPENDS ${VEC_MATH_SRC} ${PIPELINE_DIR}/vec_math.h
                ${CMAKE_SOURCE_DIR}/src/common/packet_width.h _output_dirs
        COMMENT "[bc]  vec_math.bc (width ${_PKT_W})"
        VERBATIM)
    add_custom_target(vec_math.bc DEPENDS ${VEC_MATH_BC})

    # Everything llvm-link'd into a shader module before opt -O3. One list so a
    # future addition touches this line rather than all six link sites.
    set(SHADER_BC ${TEX_INLINE_BC} ${VEC_MATH_BC})
endif()

# Compile a vertex shader (.src → .vert.spv) with the SPIR-V generator (SPV_IRGEN).
function(spv_compile_vertex name srcfile)
    set(out ${SPV_DIR}/${name}.vert.spv)
    add_custom_command(
        OUTPUT  ${out}
        COMMAND $<TARGET_FILE:${SPV_IRGEN}> ${out} < ${srcfile}
        DEPENDS ${srcfile} ${SPV_IRGEN}
        COMMENT "[spv] ${name}.vert.spv"
        VERBATIM)
    add_custom_target(${name}.vert.spv DEPENDS ${out})
    set_property(GLOBAL APPEND PROPERTY SPV_MODULES ${name}.vert.spv)
endfunction()

# Compile a fragment shader (.src → .frag.spv).
function(spv_compile_fragment name srcfile)
    set(out ${SPV_DIR}/${name}.frag.spv)
    add_custom_command(
        OUTPUT  ${out}
        COMMAND $<TARGET_FILE:${SPV_IRGEN}> ${out} < ${srcfile}
        DEPENDS ${srcfile} ${SPV_IRGEN}
        COMMENT "[spv] ${name}.frag.spv"
        VERBATIM)
    add_custom_target(${name}.frag.spv DEPENDS ${out})
    set_property(GLOBAL APPEND PROPERTY SPV_MODULES ${name}.frag.spv)
endfunction()

# Compile a compute shader (.src → .comp.spv).
function(spv_compile_compute name srcfile)
    set(out ${SPV_DIR}/${name}.comp.spv)
    add_custom_command(
        OUTPUT  ${out}
        COMMAND $<TARGET_FILE:${SPV_IRGEN}> ${out} < ${srcfile}
        DEPENDS ${srcfile} ${SPV_IRGEN}
        COMMENT "[spv] ${name}.comp.spv"
        VERBATIM)
    add_custom_target(${name}.comp.spv DEPENDS ${out})
    set_property(GLOBAL APPEND PROPERTY SPV_MODULES ${name}.comp.spv)
endfunction()

# RISC-V single-shader path (used for the per-anim VS+FS pipeline).
# Produces:
#   ${RISCV_DIR}/<name>_rv.ll
#   ${RISCV_DIR}/<name>_rv.o   (after opt -O3 + llc with RVV)
#   ${RISCV_DIR}/<name>.rv     (cross-compiled host binary)
# The fragment source is ${ANIM_SHADER_DIR}/<name>_fs.src unless a second
# argument gives its path (used for test shaders that must not live among the
# animations, which some board scripts glob).
function(rv_compile_animation name)
    if(ARGC GREATER 1)
        set(srcfile ${ARGV1})
    else()
        set(srcfile ${ANIM_SHADER_DIR}/${name}_fs.src)
    endif()
    set(ll       ${RISCV_DIR}/${name}_rv.ll)
    set(vsll     ${RISCV_DIR}/${name}_vs_rv.ll)
    set(fsll     ${RISCV_DIR}/${name}_fs_rv.ll)
    set(optll    ${RISCV_DIR}/${name}_rv.opt.ll)
    set(obj      ${RISCV_DIR}/${name}_rv.o)
    set(rvbin    ${RISCV_DIR}/${name}.rv)

    add_custom_command(
        OUTPUT  ${ll}
        BYPRODUCTS ${vsll} ${fsll}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${vsll} < ${SCENE_VS_SRC}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${fsll} < ${srcfile}
        # Link in tex_inline.bc so calls to __tex2d_sample / __tex_lookup get
        # inlined by opt -O3 (both are marked always_inline). Harmless for
        # shaders that don't sample textures: bodies get DCE'd.
        COMMAND ${LLVM_LINK_BIN} ${vsll} ${fsll} ${SHADER_BC} -S -o ${ll}
        DEPENDS ${srcfile} ${SCENE_VS_SRC} ${RV_IRGEN} ${SHADER_BC}
        COMMENT "[rv]  ${name}_rv.ll"
        VERBATIM)
    add_custom_target(${name}_rv.ll DEPENDS ${ll})

    add_custom_command(
        OUTPUT  ${obj}
        BYPRODUCTS ${optll}
        COMMAND ${LLVM_OPT_BIN} -O3 --fp-contract=fast -S
                ${ll} -o ${optll}
        COMMAND ${LLVM_LLC_BIN} -O3 --fp-contract=fast -filetype=obj
                -relocation-model=pic -mtriple=riscv64-unknown-linux-gnu
                -mattr=+m,+a,+f,+d,+v ${optll} -o ${obj}
        DEPENDS ${ll}
        COMMENT "[rv]  ${name}_rv.o (opt + llc)"
        VERBATIM)
    add_custom_target(${name}_rv.o DEPENDS ${obj})

    if(CROSS_CXX_BIN)
        add_custom_command(
            OUTPUT  ${rvbin}
            COMMAND ${CROSS_CXX_BIN} -std=c++20 -O3 -static -fopenmp
                    ${RV_ARCH_FLAGS}
                    -I${PIPELINE_DIR}
                    -DANIM_NAME="${name}" -DNFRAMES=300 -DWIDTH=512 -DHEIGHT=512
                    -DSHADER_PACKET_WIDTH=${_PKT_W}
                    ${RV_HOST_SRC} ${PIPELINE_DIR}/pipeline_runtime.cpp
                    ${obj} -o ${rvbin}
            DEPENDS ${obj} ${PIPELINE_DIR}/pipeline_runtime.cpp ${RV_HOST_SRC} ${CMAKE_SOURCE_DIR}/test/benchmark_options.h
            COMMENT "[rv]  ${name}.rv"
            VERBATIM)
        add_custom_target(${name}.rv DEPENDS ${rvbin})
    endif()
endfunction()

# ─────────────────────────────────────────────────────────────────────────────
# Animation list
# ─────────────────────────────────────────────────────────────────────────────
set(ANIMATIONS_PROC mandelbrot julia voronoi waves tunnel ripple galaxy fire
                    reaction cellular earth scene3d diverge city ocean matrix)
set(ANIMATIONS ${ANIMATIONS_PROC} texture_test)

# Vulkan vertex shader for the full-screen quad: the same scene_vs.src the
# RISC-V animations link (the SPIR-V backend converts gl_Position to Vulkan's
# clip convention). The target keeps its old name, quad.vert.spv.
spv_compile_vertex(quad ${SCENE_VS_SRC})

# Matrix demo — the shader that makes spirv-val exercise the OpTypeMatrix path
# (uniform/constant matrices, matrix builtins, whole-matrix arithmetic).
spv_compile_vertex(matdemo ${ANIM_SHADER_DIR}/matdemo_vs.src)

# Every run target is no-video by default; video is a separate explicit target.
# rv-* targets exist only when a .rv can actually run (RISCV_CAN_RUN), which
# is the one place every RISC-V run target goes through.
function(add_benchmark_run_target name)
    if(name MATCHES "^rv-" AND NOT RISCV_CAN_RUN)
        return()
    endif()
    cmake_parse_arguments(RUN "VERBATIM" "WORKING_DIRECTORY" "COMMAND;DEPENDS" ${ARGN})
    if(name MATCHES "^rv-" AND NOT name MATCHES "^rv-(life|blur|volume-cs)$")
        foreach(mode scalar packet)
            add_custom_target(${name}-${mode}
                COMMAND ${RUN_COMMAND} --no-video --packet-mode ${mode}
                DEPENDS ${RUN_DEPENDS}
                WORKING_DIRECTORY ${RUN_WORKING_DIRECTORY} VERBATIM USES_TERMINAL)
        endforeach()
        add_custom_target(${name} DEPENDS ${name}-packet)
        set(video_mode --packet-mode packet)
    else()
        add_custom_target(${name}
            COMMAND ${RUN_COMMAND} --no-video
            DEPENDS ${RUN_DEPENDS}
            WORKING_DIRECTORY ${RUN_WORKING_DIRECTORY} VERBATIM USES_TERMINAL)
        set(video_mode)
    endif()
    add_custom_target(${name}-video
        COMMAND ${RUN_COMMAND} --video ${video_mode}
        DEPENDS ${RUN_DEPENDS}
        WORKING_DIRECTORY ${RUN_WORKING_DIRECTORY} VERBATIM USES_TERMINAL)
endfunction()

# Per-animation Vulkan fragment + RISC-V object/binary.
foreach(anim ${ANIMATIONS_PROC})
    spv_compile_fragment(${anim} ${ANIM_SHADER_DIR}/${anim}_fs.src)
    rv_compile_animation(${anim})

    # Render targets matching the old Makefile's vk-<name> / rv-<name>.
    add_benchmark_run_target(vk-${anim}
        COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_host>
                ${SPV_DIR}/quad.vert.spv ${SPV_DIR}/${anim}.frag.spv
                ${anim} 300 512 512
        DEPENDS spirv_vulkan_host quad.vert.spv ${anim}.frag.spv
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        VERBATIM)
    if(CROSS_CXX_BIN)
        add_benchmark_run_target(rv-${anim}
            COMMAND ${CMAKE_COMMAND} -E env "OMP_NUM_THREADS=${NTHREADS}" "SHADER_PACKET=1"
                    ${RISCV_SIM} ${RISCV_DIR}/${anim}.rv
            DEPENDS ${anim}.rv
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            VERBATIM)
    endif()
endforeach()

add_benchmark_run_target(vk-texture
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_texture_host>
            ${SPV_DIR}/quad.vert.spv ${SPV_DIR}/texture_test.frag.spv texture_test 300 512 512
    DEPENDS spirv_vulkan_texture_host quad.vert.spv texture_test.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} VERBATIM)

# texture_test only has a RISC-V variant in the old Makefile.
rv_compile_animation(texture_test)

# Numeric cross-backend test of every matrix op (test/script/compare_spirv_rv.sh
# runs it against the SPIR-V side). Deliberately only the .rv binary: no run,
# video or benchmark targets, and not in ANIMATIONS_PROC, so it never enters
# the benchmark suite.
rv_compile_animation(matrix_ops ${CMAKE_SOURCE_DIR}/test/shaders/pipeline/matrix_ops_fs.src)

# Compute shaders (Game of Life + Gaussian blur).
spv_compile_compute(life  ${ANIM_SHADER_DIR}/life_cs.src)
spv_compile_compute(blur  ${ANIM_SHADER_DIR}/blur_cs.src)

# RISC-V compute objects (no scene_vs.src — these are pure compute).
foreach(cs life blur)
    set(srcfile ${ANIM_SHADER_DIR}/${cs}_cs.src)
    set(ll      ${RISCV_DIR}/${cs}_cs_rv.ll)
    set(optll   ${RISCV_DIR}/${cs}_cs_rv.opt.ll)
    set(obj     ${RISCV_DIR}/${cs}_cs_rv.o)

    add_custom_command(
        OUTPUT  ${ll}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${ll} < ${srcfile}
        DEPENDS ${srcfile} ${RV_IRGEN}
        COMMENT "[rv]  ${cs}_cs_rv.ll"
        VERBATIM)
    add_custom_target(${cs}_cs_rv.ll DEPENDS ${ll})

    add_custom_command(
        OUTPUT  ${obj}
        BYPRODUCTS ${optll}
        COMMAND ${LLVM_OPT_BIN} -O3 --fp-contract=fast -S
                ${ll} -o ${optll}
        COMMAND ${LLVM_LLC_BIN} -O3 --fp-contract=fast -filetype=obj
                -relocation-model=pic -mtriple=riscv64-unknown-linux-gnu
                -mattr=+m,+a,+f,+d,+v ${optll} -o ${obj}
        DEPENDS ${ll}
        COMMENT "[rv]  ${cs}_cs_rv.o"
        VERBATIM)
    add_custom_target(${cs}_cs_rv.o DEPENDS ${obj})
endforeach()

# Texture-sampling fragment shader (uses sampler2D — Vulkan only).
spv_compile_fragment(texture_test ${ANIM_SHADER_DIR}/texture_test_gpu_fs.src)

# Sampler/image coverage for spirv-val: cube/3D/array/LOD sampling + storage images.
spv_compile_fragment(cubemap ${ANIM_SHADER_DIR}/cubemap_fs.src)
spv_compile_compute(imagestore ${ANIM_SHADER_DIR}/imagestore_cs.src)
# texlayer_fs: cube + 3D + array + 2D sampling AND an image2D load/store in one
# fragment shader — the widest single sampler/image spirv-val fixture.
spv_compile_fragment(texlayer ${ANIM_SHADER_DIR}/texlayer_fs.src)

# ─────────────────────────────────────────────────────────────────────────────
# RISC-V layered-texture / storage-image RENDER host. The only caller of the
# public bind_texture_layered() / bind_image() APIs: it binds a cube, a 3D volume,
# a 2D array, a plain 2D texture, and a read/write image2D, renders texlayer_fs,
# and verifies both the pixel color and the image round-trip. Runs under QEMU as
# the `texlayer_rv` ctest; self-skips if the toolchain is absent.
#
# IMPORTANT — reduced opt on purpose. `opt -O3` MISCOMPILES this shader on the
# RISC-V backend: inlining the always_inline sampler bodies (which write `float*
# out`, read back as <4 x float>, under vscale_range) into fs_main yields a
# NULL-deref / wrong-pixel render (LLVM-18 backend bug; scalar and vector, even at
# llc -O0). The runtime itself is correct — sampler_numeric + the x86 path pass,
# and a NON-inlining opt pipeline renders bit-exactly. So layered/image render
# shaders use a curated pipeline (mem2reg/sroa/gvn/dse/… — NO inliner) + llc -O3.
# The 2D-only render shaders keep the aggressive -O3 (they don't hit the bug).
# ─────────────────────────────────────────────────────────────────────────────
if(CROSS_CXX_BIN)
    set(_tl_vs  ${RISCV_DIR}/texlayer_vs_rv.ll)
    set(_tl_fs  ${RISCV_DIR}/texlayer_fs_rv.ll)
    set(_tl_ll  ${RISCV_DIR}/texlayer_rv.ll)
    set(_tl_opt ${RISCV_DIR}/texlayer_rv.opt.ll)
    set(_tl_o   ${RISCV_DIR}/texlayer_rv.o)
    set(_tl_bin ${RISCV_DIR}/texlayer.rv)
    set(_tl_host ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_texlayer.cpp)

    add_custom_command(
        OUTPUT  ${_tl_ll}
        BYPRODUCTS ${_tl_vs} ${_tl_fs}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_tl_vs} < ${SCENE_VS_SRC}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_tl_fs} < ${ANIM_SHADER_DIR}/texlayer_fs.src
        # Link tex_inline.bc so __tex*/__image* resolve against g_tex/g_img.
        COMMAND ${LLVM_LINK_BIN} ${_tl_vs} ${_tl_fs} ${SHADER_BC} -S -o ${_tl_ll}
        DEPENDS ${SCENE_VS_SRC} ${ANIM_SHADER_DIR}/texlayer_fs.src ${RV_IRGEN} ${SHADER_BC}
        COMMENT "[rv]  texlayer_rv.ll"
        VERBATIM)

    add_custom_command(
        OUTPUT  ${_tl_o}
        BYPRODUCTS ${_tl_opt}
        # Curated NON-inlining pipeline (see the note above) — everything but the
        # inliner, so the sampler bodies stay out-of-line and llc compiles them
        # correctly. Renders bit-identically to the safe reference.
        COMMAND ${LLVM_OPT_BIN}
                -passes=function\(mem2reg,sroa,early-cse,instcombine,gvn,dse,simplifycfg,adce\)
                -S ${_tl_ll} -o ${_tl_opt}
        COMMAND ${LLVM_LLC_BIN} -O3 --fp-contract=fast -filetype=obj
                -relocation-model=pic -mtriple=riscv64-unknown-linux-gnu
                -mattr=+m,+a,+f,+d,+v ${_tl_opt} -o ${_tl_o}
        DEPENDS ${_tl_ll}
        COMMENT "[rv]  texlayer_rv.o (reduced opt — no inliner, LLVM -O3 sampler bug)"
        VERBATIM)

    add_custom_command(
        OUTPUT  ${_tl_bin}
        COMMAND ${CROSS_CXX_BIN} -std=c++20 -O2 -static -fopenmp
                ${RV_ARCH_FLAGS} -DSHADER_PACKET_WIDTH=${_PKT_W}
                ${_tl_host} ${PIPELINE_DIR}/pipeline_runtime.cpp ${_tl_o} -o ${_tl_bin}
        DEPENDS ${_tl_o} ${PIPELINE_DIR}/pipeline_runtime.cpp ${_tl_host}
        COMMENT "[rv]  texlayer.rv"
        VERBATIM)
    add_custom_target(texlayer.rv DEPENDS ${_tl_bin})

    add_custom_target(texlayer-rv-run
        COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_rv_host.sh ${_tl_bin} texlayer-rv
        DEPENDS ${_tl_bin}
        USES_TERMINAL)
    add_test(NAME texlayer_rv
             COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target texlayer-rv-run)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Volumetric sampler3D animation — the only ANIMATED consumer of the 3D sampler.
# texlayer proves the layered runtime is correct on a 1x1 solid volume; this
# renders a real 64^3 volume over a marching loop, so trilinear filtering and the
# slice interpolation show up as picture rather than as a single asserted pixel.
#
# Uses the same reduced NON-inlining opt pipeline as texlayer, for the same
# reason: `opt -O3` miscompiles the inlined non-2D sampler bodies on the RISC-V
# backend (LLVM-18). See the note above the texlayer block.
# ─────────────────────────────────────────────────────────────────────────────
spv_compile_fragment(volume ${ANIM_SHADER_DIR}/volume_fs.src)

# GPU render: uploads the same baked volume as a VK_IMAGE_TYPE_3D and binds it
# to the combined image sampler the shader declares at set 0 binding 0.
add_benchmark_run_target(vk-volume
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_volume_host>
            ${SPV_DIR}/quad.vert.spv ${SPV_DIR}/volume.frag.spv
            volume 90 256 256
    DEPENDS spirv_vulkan_volume_host quad.vert.spv volume.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    VERBATIM)

if(CROSS_CXX_BIN)
    set(_vol_vs   ${RISCV_DIR}/volume_vs_rv.ll)
    set(_vol_fs   ${RISCV_DIR}/volume_fs_rv.ll)
    set(_vol_ll   ${RISCV_DIR}/volume_rv.ll)
    set(_vol_opt  ${RISCV_DIR}/volume_rv.opt.ll)
    set(_vol_o    ${RISCV_DIR}/volume_rv.o)
    set(_vol_bin  ${RISCV_DIR}/volume.rv)
    set(_vol_host ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_volume.cpp)

    add_custom_command(
        OUTPUT  ${_vol_ll}
        BYPRODUCTS ${_vol_vs} ${_vol_fs}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_vol_vs} < ${SCENE_VS_SRC}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_vol_fs} < ${ANIM_SHADER_DIR}/volume_fs.src
        COMMAND ${LLVM_LINK_BIN} ${_vol_vs} ${_vol_fs} ${SHADER_BC} -S -o ${_vol_ll}
        DEPENDS ${SCENE_VS_SRC} ${ANIM_SHADER_DIR}/volume_fs.src ${RV_IRGEN} ${SHADER_BC}
        COMMENT "[rv]  volume_rv.ll"
        VERBATIM)

    add_custom_command(
        OUTPUT  ${_vol_o}
        BYPRODUCTS ${_vol_opt}
        COMMAND ${LLVM_OPT_BIN}
                -passes=function\(mem2reg,sroa,early-cse,instcombine,gvn,dse,simplifycfg,adce\)
                -S ${_vol_ll} -o ${_vol_opt}
        COMMAND ${LLVM_LLC_BIN} -O3 --fp-contract=fast -filetype=obj
                -relocation-model=pic -mtriple=riscv64-unknown-linux-gnu
                -mattr=+m,+a,+f,+d,+v ${_vol_opt} -o ${_vol_o}
        DEPENDS ${_vol_ll}
        COMMENT "[rv]  volume_rv.o (reduced opt — no inliner, LLVM -O3 sampler bug)"
        VERBATIM)

    add_custom_command(
        OUTPUT  ${_vol_bin}
        COMMAND ${CROSS_CXX_BIN} -std=c++20 -O2 -static -fopenmp
                ${RV_ARCH_FLAGS} -DSHADER_PACKET_WIDTH=${_PKT_W}
                -DANIM_NAME="volume" -DNFRAMES=90 -DWIDTH=256 -DHEIGHT=256
                ${_vol_host} ${PIPELINE_DIR}/pipeline_runtime.cpp ${_vol_o} -o ${_vol_bin}
        DEPENDS ${_vol_o} ${PIPELINE_DIR}/pipeline_runtime.cpp ${_vol_host} ${CMAKE_SOURCE_DIR}/test/benchmark_options.h
        COMMENT "[rv]  volume.rv"
        VERBATIM)
    add_custom_target(volume.rv DEPENDS ${_vol_bin})

    # Packet mode reports partial support when the FS sampler path falls back.
    add_benchmark_run_target(rv-volume
        COMMAND ${CMAKE_COMMAND} -E env "OMP_NUM_THREADS=${NTHREADS}"
                ${RISCV_SIM} ${RISCV_DIR}/volume.rv
        DEPENDS volume.rv
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        VERBATIM)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Compute variant of the same ray-march: samples the 3D texture and writes the
# frame through imageStore rather than rasterizing it. This is the shape
# volumetrics take in practice, and it is the only sampler3D read from a compute
# stage in the tree — texlayer covers sampler3D in fragment and imagestore_cs
# covers imageStore without sampling.
#
# Unlike life/blur, this one links tex_inline.bc (it calls __tex3d_sample_lod /
# __image2d_store) and therefore inherits the same no-inliner opt requirement as
# the other layered-sampler shaders.
# ─────────────────────────────────────────────────────────────────────────────
spv_compile_compute(volume ${ANIM_SHADER_DIR}/volume_cs.src)

add_benchmark_run_target(vk-volume-cs
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_volume_cs_host>
            ${SPV_DIR}/volume.comp.spv volume_cs 90 256 256
    DEPENDS spirv_vulkan_volume_cs_host volume.comp.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    VERBATIM)

if(CROSS_CXX_BIN)
    set(_vcs_raw  ${RISCV_DIR}/volume_cs_raw_rv.ll)
    set(_vcs_ll   ${RISCV_DIR}/volume_cs_rv.ll)
    set(_vcs_opt  ${RISCV_DIR}/volume_cs_rv.opt.ll)
    set(_vcs_o    ${RISCV_DIR}/volume_cs_rv.o)
    set(_vcs_bin  ${RISCV_DIR}/volume_cs.rv)
    set(_vcs_host ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_volume_cs.cpp)

    add_custom_command(
        OUTPUT  ${_vcs_ll}
        BYPRODUCTS ${_vcs_raw}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_vcs_raw} < ${ANIM_SHADER_DIR}/volume_cs.src
        COMMAND ${LLVM_LINK_BIN} ${_vcs_raw} ${SHADER_BC} -S -o ${_vcs_ll}
        DEPENDS ${ANIM_SHADER_DIR}/volume_cs.src ${RV_IRGEN} ${SHADER_BC}
        COMMENT "[rv]  volume_cs_rv.ll"
        VERBATIM)

    add_custom_command(
        OUTPUT  ${_vcs_o}
        BYPRODUCTS ${_vcs_opt}
        COMMAND ${LLVM_OPT_BIN}
                -passes=function\(mem2reg,sroa,early-cse,instcombine,gvn,dse,simplifycfg,adce\)
                -S ${_vcs_ll} -o ${_vcs_opt}
        COMMAND ${LLVM_LLC_BIN} -O3 --fp-contract=fast -filetype=obj
                -relocation-model=pic -mtriple=riscv64-unknown-linux-gnu
                -mattr=+m,+a,+f,+d,+v ${_vcs_opt} -o ${_vcs_o}
        DEPENDS ${_vcs_ll}
        COMMENT "[rv]  volume_cs_rv.o (reduced opt — no inliner, LLVM -O3 sampler bug)"
        VERBATIM)

    add_custom_command(
        OUTPUT  ${_vcs_bin}
        COMMAND ${CROSS_CXX_BIN} -std=c++20 -O2 -static -fopenmp
                ${RV_ARCH_FLAGS} -DSHADER_PACKET_WIDTH=${_PKT_W}
                -DANIM_NAME="volume_cs" -DNFRAMES=90 -DWIDTH=256 -DHEIGHT=256
                ${_vcs_host} ${_vcs_o} -o ${_vcs_bin}
        DEPENDS ${_vcs_o} ${_vcs_host} ${CMAKE_SOURCE_DIR}/test/benchmark_options.h
        COMMENT "[rv]  volume_cs.rv"
        VERBATIM)
    add_custom_target(volume_cs.rv DEPENDS ${_vcs_bin})

    add_benchmark_run_target(rv-volume-cs
        COMMAND ${CMAKE_COMMAND} -E env "OMP_NUM_THREADS=${NTHREADS}"
                ${RISCV_SIM} ${RISCV_DIR}/volume_cs.rv
        DEPENDS volume_cs.rv
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        VERBATIM)
endif()

# Terrain mesh demo: the same VS and FS as the RISC-V side (the SPIR-V
# backend converts gl_Position to Vulkan's clip convention).
spv_compile_vertex(terrain ${ANIM_SHADER_DIR}/terrain_vs.src)
spv_compile_fragment(terrain ${ANIM_SHADER_DIR}/terrain_fs.src)

# Indexed-mesh demo: VS reads aPos/aNormal from VBO, FS does Lambert lighting.
# Same VS source for GPU + CPU — Vulkan host uses a negative-height viewport
# to handle Vulkan's flipped Y NDC convention.
spv_compile_vertex(mesh ${ANIM_SHADER_DIR}/mesh_vs.src)
spv_compile_fragment(mesh ${ANIM_SHADER_DIR}/mesh_fs.src)

# Default `vk-mesh` runs an icosphere with subdivision level 3 (1280 triangles).
# Override with: cmake --build build --target vk-mesh-bunny  (loads test/assets/bunny.obj)
add_benchmark_run_target(vk-mesh
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_mesh_host>
            ${SPV_DIR}/mesh.vert.spv ${SPV_DIR}/mesh.frag.spv
            mesh 300 icosphere:3
    DEPENDS spirv_vulkan_mesh_host mesh.vert.spv mesh.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    VERBATIM)
add_benchmark_run_target(vk-mesh-hi
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_mesh_host>
            ${SPV_DIR}/mesh.vert.spv ${SPV_DIR}/mesh.frag.spv
            mesh_hi 300 icosphere:5
    DEPENDS spirv_vulkan_mesh_host mesh.vert.spv mesh.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    VERBATIM)
add_benchmark_run_target(vk-mesh-bunny
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_mesh_host>
            ${SPV_DIR}/mesh.vert.spv ${SPV_DIR}/mesh.frag.spv
            bunny 300 ${CMAKE_SOURCE_DIR}/test/assets/bunny.obj
    DEPENDS spirv_vulkan_mesh_host mesh.vert.spv mesh.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    VERBATIM)
add_benchmark_run_target(vk-mesh-jeep
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_mesh_host>
            ${SPV_DIR}/mesh.vert.spv ${SPV_DIR}/mesh.frag.spv
            jeep 300 ${CMAKE_SOURCE_DIR}/test/assets/Jeep_Renegade_2016.obj
    DEPENDS spirv_vulkan_mesh_host mesh.vert.spv mesh.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    VERBATIM)
add_benchmark_run_target(vk-mesh-teddy
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_mesh_host>
            ${SPV_DIR}/mesh.vert.spv ${SPV_DIR}/mesh.frag.spv
            teddy 300 ${CMAKE_SOURCE_DIR}/test/assets/teddy-bear/teddy-bear.obj
    DEPENDS spirv_vulkan_mesh_host mesh.vert.spv mesh.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    VERBATIM)
# OBJ filename has a space ("Rumba Dancing.obj") — quote at expansion time so
# the shell gets one argument. obj_loader resolves map_Kd relative to the OBJ
# dir, so the texture is picked up automatically.
add_benchmark_run_target(vk-mesh-boss
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_mesh_host>
            ${SPV_DIR}/mesh.vert.spv ${SPV_DIR}/mesh.frag.spv
            boss 300 "${CMAKE_SOURCE_DIR}/test/assets/boss/Rumba Dancing.obj"
    DEPENDS spirv_vulkan_mesh_host mesh.vert.spv mesh.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    VERBATIM)

# RISC-V mesh pipeline: link mesh_vs.src (no Y flip) + mesh_fs.src into mesh_rv.o.
set(_mesh_ll    ${RISCV_DIR}/mesh_rv.ll)
set(_mesh_vsll  ${RISCV_DIR}/mesh_vs_rv.ll)
set(_mesh_fsll  ${RISCV_DIR}/mesh_fs_rv.ll)
set(_mesh_optll ${RISCV_DIR}/mesh_rv.opt.ll)
set(_mesh_o     ${RISCV_DIR}/mesh_rv.o)

add_custom_command(
    OUTPUT  ${_mesh_ll}
    BYPRODUCTS ${_mesh_vsll} ${_mesh_fsll}
    COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_mesh_vsll} < ${ANIM_SHADER_DIR}/mesh_vs.src
    COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_mesh_fsll} < ${ANIM_SHADER_DIR}/mesh_fs.src
    # Link tex_inline.bc into the shader module so __tex2d_sample inlines.
    COMMAND ${LLVM_LINK_BIN} ${_mesh_vsll} ${_mesh_fsll} ${SHADER_BC} -S -o ${_mesh_ll}
    DEPENDS ${ANIM_SHADER_DIR}/mesh_vs.src ${ANIM_SHADER_DIR}/mesh_fs.src
            ${RV_IRGEN} ${SHADER_BC}
    VERBATIM)
add_custom_target(mesh_rv.ll DEPENDS ${_mesh_ll})

add_custom_command(
    OUTPUT  ${_mesh_o}
    BYPRODUCTS ${_mesh_optll}
    COMMAND ${LLVM_OPT_BIN} -O3 --fp-contract=fast -S
            ${_mesh_ll} -o ${_mesh_optll}
    COMMAND ${LLVM_LLC_BIN} -O3 --fp-contract=fast -filetype=obj
            -relocation-model=pic -mtriple=riscv64-unknown-linux-gnu
            -mattr=+m,+a,+f,+d,+v ${_mesh_optll} -o ${_mesh_o}
    DEPENDS ${_mesh_ll}
    VERBATIM)
add_custom_target(mesh_rv.o DEPENDS ${_mesh_o})

# Cross-compile the RV-side mesh host with one of the meshes baked in via CLI.
# `-march=rv64gcv` so pipeline_runtime.cpp uses the same vector ABI as the
# compiled shader — required because `__tex2d_sample` returns `<4 x float>`
# in v-registers when both sides agree on the V extension.
function(rv_mesh_target target_name spec_name spec_value)
    set(_bin ${RISCV_DIR}/${target_name}.rv)
    add_custom_command(
        OUTPUT  ${_bin}
        COMMAND ${CROSS_CXX_BIN} -std=c++20 -O3 -static -fopenmp
                ${RV_ARCH_FLAGS}
                -DANIM_NAME="${target_name}" -DNFRAMES=300 -DWIDTH=768 -DHEIGHT=768
                -DSHADER_PACKET_WIDTH=${_PKT_W}
                ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_mesh.cpp
                ${PIPELINE_DIR}/pipeline_runtime.cpp
                ${_mesh_o} -o ${_bin}
        DEPENDS ${_mesh_o} ${PIPELINE_DIR}/pipeline_runtime.cpp
                ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_mesh.cpp
                ${CMAKE_SOURCE_DIR}/test/benchmark_options.h
        COMMENT "[rv]  ${target_name}.rv"
        VERBATIM)
    add_custom_target(${target_name}.rv DEPENDS ${_bin})
    # 300 frames @ 30fps = 10s animation, matching the GPU mesh targets
    # (vk-mesh* use nframes=300). Same length keeps cross-backend
    # comparison meaningful. (Skipped without RISCV_CAN_RUN, like every rv-*.)
    add_benchmark_run_target(rv-${target_name}
        COMMAND ${CMAKE_COMMAND} -E env "OMP_NUM_THREADS=${NTHREADS}" "SHADER_PACKET=1"
                ${RISCV_SIM} ${_bin} ${target_name} 300 ${spec_value}
        DEPENDS ${_bin}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        VERBATIM)
endfunction()

if(CROSS_CXX_BIN)
    rv_mesh_target(mesh       sphere icosphere:3)
    rv_mesh_target(mesh_hi    sphere icosphere:5)
    rv_mesh_target(bunny      bunny  ${CMAKE_SOURCE_DIR}/test/assets/bunny.obj)
    rv_mesh_target(jeep       jeep   ${CMAKE_SOURCE_DIR}/test/assets/Jeep_Renegade_2016.obj)
    rv_mesh_target(teddy      teddy  ${CMAKE_SOURCE_DIR}/test/assets/teddy-bear/teddy-bear.obj)
    rv_mesh_target(boss       boss   "${CMAKE_SOURCE_DIR}/test/assets/boss/Rumba Dancing.obj")
endif()

# Cross-backend test of `discard` (test/script/compare_spirv_rv.sh): mesh_vs.src
# + test/shaders/pipeline/discard_mesh_fs.src through the mesh host. Only the
# .rv binary — no run, video or benchmark targets. MLIR generator only: the
# old one lowers discard to a call of __frag_discard, which no runtime defines.
if(CROSS_CXX_BIN AND RV_IRGEN STREQUAL "irgen_riscv_mlir")
    set(_dm_fs   ${CMAKE_SOURCE_DIR}/test/shaders/pipeline/discard_mesh_fs.src)
    set(_dm_vsll ${RISCV_DIR}/discard_mesh_vs_rv.ll)
    set(_dm_fsll ${RISCV_DIR}/discard_mesh_fs_rv.ll)
    set(_dm_ll   ${RISCV_DIR}/discard_mesh_rv.ll)
    set(_dm_opt  ${RISCV_DIR}/discard_mesh_rv.opt.ll)
    set(_dm_o    ${RISCV_DIR}/discard_mesh_rv.o)
    set(_dm_bin  ${RISCV_DIR}/discard_mesh.rv)
    add_custom_command(
        OUTPUT  ${_dm_o}
        BYPRODUCTS ${_dm_vsll} ${_dm_fsll} ${_dm_ll} ${_dm_opt}
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_dm_vsll} < ${ANIM_SHADER_DIR}/mesh_vs.src
        COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_dm_fsll} < ${_dm_fs}
        COMMAND ${LLVM_LINK_BIN} ${_dm_vsll} ${_dm_fsll} ${SHADER_BC} -S -o ${_dm_ll}
        COMMAND ${LLVM_OPT_BIN} -O3 --fp-contract=fast -S ${_dm_ll} -o ${_dm_opt}
        COMMAND ${LLVM_LLC_BIN} -O3 --fp-contract=fast -filetype=obj
                -relocation-model=pic -mtriple=riscv64-unknown-linux-gnu
                -mattr=+m,+a,+f,+d,+v ${_dm_opt} -o ${_dm_o}
        DEPENDS ${ANIM_SHADER_DIR}/mesh_vs.src ${_dm_fs} ${RV_IRGEN} ${SHADER_BC}
        COMMENT "[rv]  discard_mesh_rv.o"
        VERBATIM)
    add_custom_command(
        OUTPUT  ${_dm_bin}
        COMMAND ${CROSS_CXX_BIN} -std=c++20 -O3 -static -fopenmp ${RV_ARCH_FLAGS}
                -DANIM_NAME="discard_mesh" -DNFRAMES=300 -DWIDTH=768 -DHEIGHT=768
                -DSHADER_PACKET_WIDTH=${_PKT_W}
                ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_mesh.cpp
                ${PIPELINE_DIR}/pipeline_runtime.cpp
                ${_dm_o} -o ${_dm_bin}
        DEPENDS ${_dm_o} ${PIPELINE_DIR}/pipeline_runtime.cpp
                ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_mesh.cpp
                ${CMAKE_SOURCE_DIR}/test/benchmark_options.h
        COMMENT "[rv]  discard_mesh.rv"
        VERBATIM)
    add_custom_target(discard_mesh.rv DEPENDS ${_dm_bin})
endif()

# RISC-V terrain (linked VS + FS, OpenMP host driver).
set(_terrain_ll    ${RISCV_DIR}/terrain_rv.ll)
set(_terrain_vsll  ${RISCV_DIR}/terrain_vs_rv.ll)
set(_terrain_fsll  ${RISCV_DIR}/terrain_fs_rv.ll)
set(_terrain_optll ${RISCV_DIR}/terrain_rv.opt.ll)
set(_terrain_o     ${RISCV_DIR}/terrain_rv.o)
set(_terrain_rv    ${RISCV_DIR}/terrain.rv)

add_custom_command(
    OUTPUT  ${_terrain_ll}
    BYPRODUCTS ${_terrain_vsll} ${_terrain_fsll}
    COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_terrain_vsll} < ${ANIM_SHADER_DIR}/terrain_vs.src
    COMMAND $<TARGET_FILE:${RV_IRGEN}> ${_terrain_fsll} < ${ANIM_SHADER_DIR}/terrain_fs.src
    COMMAND ${LLVM_LINK_BIN} ${_terrain_vsll} ${_terrain_fsll} ${SHADER_BC}
            -S -o ${_terrain_ll}
    DEPENDS ${ANIM_SHADER_DIR}/terrain_vs.src ${ANIM_SHADER_DIR}/terrain_fs.src
            ${RV_IRGEN} ${SHADER_BC}
    VERBATIM)
add_custom_target(terrain_rv.ll DEPENDS ${_terrain_ll})

add_custom_command(
    OUTPUT  ${_terrain_o}
    BYPRODUCTS ${_terrain_optll}
    COMMAND ${LLVM_OPT_BIN} -O3 --fp-contract=fast -S
            ${_terrain_ll} -o ${_terrain_optll}
    COMMAND ${LLVM_LLC_BIN} -O3 --fp-contract=fast -filetype=obj
            -relocation-model=pic -mtriple=riscv64-unknown-linux-gnu
            -mattr=+m,+a,+f,+d,+v ${_terrain_optll} -o ${_terrain_o}
    DEPENDS ${_terrain_ll}
    VERBATIM)
add_custom_target(terrain_rv.o DEPENDS ${_terrain_o})

if(CROSS_CXX_BIN)
    add_custom_command(
        OUTPUT  ${_terrain_rv}
        COMMAND ${CROSS_CXX_BIN} -std=c++20 -O3 -static -fopenmp
                ${RV_ARCH_FLAGS}
                -I${PIPELINE_DIR}
                -DANIM_NAME="terrain" -DNFRAMES=300 -DWIDTH=512 -DHEIGHT=512 -DVERT_COUNT=6144
                -DSHADER_PACKET_WIDTH=${_PKT_W}
                ${RV_HOST_SRC} ${PIPELINE_DIR}/pipeline_runtime.cpp
                ${_terrain_o} -o ${_terrain_rv}
        DEPENDS ${_terrain_o} ${PIPELINE_DIR}/pipeline_runtime.cpp ${RV_HOST_SRC} ${CMAKE_SOURCE_DIR}/test/benchmark_options.h
        VERBATIM)
    add_custom_target(terrain.rv DEPENDS ${_terrain_rv})
endif()

# ─────────────────────────────────────────────────────────────────────────────
add_benchmark_run_target(vk-terrain
    COMMAND ${VK_RUN_ENV} $<TARGET_FILE:spirv_vulkan_host>
            ${SPV_DIR}/terrain.vert.spv ${SPV_DIR}/terrain.frag.spv terrain 300 512 512 6144
    DEPENDS spirv_vulkan_host terrain.vert.spv terrain.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} VERBATIM)
if(CROSS_CXX_BIN)
    add_benchmark_run_target(rv-terrain
        COMMAND ${CMAKE_COMMAND} -E env "OMP_NUM_THREADS=${NTHREADS}"
                ${RISCV_SIM} ${RISCV_DIR}/terrain.rv
        DEPENDS terrain.rv WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} VERBATIM)
endif()

foreach(cs life blur)
    if(cs STREQUAL "life")
        set(cs_host compute)
        set(vk_host spirv_vulkan_life_host)
        set(vk_args 1000 256)
    else()
        set(cs_host compute_blur)
        set(vk_host spirv_vulkan_compute_host)
        set(vk_args blur 100)
    endif()
    add_benchmark_run_target(vk-${cs}
        COMMAND ${VK_RUN_ENV} $<TARGET_FILE:${vk_host}> ${SPV_DIR}/${cs}.comp.spv ${vk_args}
        DEPENDS ${vk_host} ${cs}.comp.spv WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} VERBATIM)
    if(CROSS_CXX_BIN)
        set(cs_binary ${RISCV_DIR}/${cs}.rv)
        add_custom_command(OUTPUT ${cs_binary}
            COMMAND ${CROSS_CXX_BIN} -std=c++20 -O3 -static -fopenmp ${RV_ARCH_FLAGS}
                    ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_${cs_host}.cpp
                    ${RISCV_DIR}/${cs}_cs_rv.o -o ${cs_binary}
            DEPENDS ${cs}_cs_rv.o ${CMAKE_SOURCE_DIR}/test/rv_host/rv_host_${cs_host}.cpp
                    ${CMAKE_SOURCE_DIR}/test/benchmark_options.h VERBATIM)
        add_custom_target(${cs}.rv DEPENDS ${cs_binary})
        add_benchmark_run_target(rv-${cs}
            COMMAND ${CMAKE_COMMAND} -E env "OMP_NUM_THREADS=${NTHREADS}" ${RISCV_SIM} ${cs_binary}
            DEPENDS ${cs}.rv WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} VERBATIM)
    endif()
endforeach()

# Phony aggregation targets (mirror the old Makefile)
# ─────────────────────────────────────────────────────────────────────────────
# `all-vk`: build every Vulkan animation .spv, render each via the host.
set(ALL_VK_DEPS spirv_vulkan_host quad.vert.spv)
foreach(anim ${ANIMATIONS_PROC})
    list(APPEND ALL_VK_DEPS ${anim}.frag.spv)
endforeach()
add_custom_target(all-vk
    DEPENDS ${ALL_VK_DEPS}
    COMMAND ${CMAKE_COMMAND} -E echo "Built all Vulkan animation shaders."
    VERBATIM)

if(CROSS_CXX_BIN)
    set(ALL_RV_DEPS)
    foreach(anim ${ANIMATIONS})
        list(APPEND ALL_RV_DEPS ${anim}.rv)
    endforeach()
    add_custom_target(all-rv
        DEPENDS ${ALL_RV_DEPS}
        COMMAND ${CMAKE_COMMAND} -E echo "Built all RISC-V animation binaries."
        VERBATIM)
endif()

# Top-level convenience target.
add_custom_target(tools ALL DEPENDS irgen_riscv irgen_riscv_mlir irgen_spirv_mlir)

# Full reset: delegates to clean.sh (rm -rf build result). Works even though
# make is running inside build/ — rm happily unlinks the cwd's directory tree.
add_custom_target(distclean
    COMMAND bash ${CMAKE_SOURCE_DIR}/clean.sh
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "Removing build/ and result/ via clean.sh"
    VERBATIM)

# `cmake --build build --target clean` only removes the build artifacts
# tracked by CMake (objects, BYPRODUCTS, etc.). To fully reset, use:
#     rm -rf build result
# CMake's clean target architecturally cannot remove its own working dir or
# its own cache (deleting them would prevent the clean target from running).

# ─────────────────────────────────────────────────────────────────────────────
# Test / benchmark wrappers — delegate to the existing bash scripts.
# ─────────────────────────────────────────────────────────────────────────────
add_custom_target(check
    COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/run_tests.sh --no-build
    DEPENDS tools
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

add_custom_target(benchmark-fragment
    COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_BINARY_DIR}" "NTHREADS=${NTHREADS}"
            bash ${CMAKE_SOURCE_DIR}/test/script/run_benchmark_fragment.sh
    DEPENDS ${RV_IRGEN} spirv_vulkan_host quad.vert.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

add_custom_target(benchmark-fragment-quick
    COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_BINARY_DIR}" "NTHREADS=${NTHREADS}"
            bash ${CMAKE_SOURCE_DIR}/test/script/run_benchmark_fragment.sh --quick
    DEPENDS ${RV_IRGEN} spirv_vulkan_host quad.vert.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

add_custom_target(benchmark-compute
    COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_BINARY_DIR}" "NTHREADS=${NTHREADS}" bash ${CMAKE_SOURCE_DIR}/test/script/run_benchmark_compute.sh --tiny
    DEPENDS spirv_vulkan_life_host life.comp.spv life_cs_rv.o
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

add_custom_target(benchmark-compute-blur
    COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_BINARY_DIR}" "NTHREADS=${NTHREADS}" bash ${CMAKE_SOURCE_DIR}/test/script/run_benchmark_compute_blur.sh
    DEPENDS spirv_vulkan_compute_host blur.comp.spv blur_cs_rv.o
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

add_custom_target(benchmark-vertex
    COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_BINARY_DIR}" "NTHREADS=${NTHREADS}"
            bash ${CMAKE_SOURCE_DIR}/test/script/run_benchmark_vertex.sh
    DEPENDS spirv_vulkan_host terrain.vert.spv terrain.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

add_custom_target(benchmark-mesh
    COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_BINARY_DIR}" "NTHREADS=${NTHREADS}"
            bash ${CMAKE_SOURCE_DIR}/test/script/run_benchmark_mesh.sh
    DEPENDS spirv_vulkan_mesh_host mesh.vert.spv mesh.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

add_custom_target(benchmark-diverge
    COMMAND ${CMAKE_COMMAND} -E env "BUILD_DIR=${CMAKE_BINARY_DIR}" "NTHREADS=${NTHREADS}"
            bash ${CMAKE_SOURCE_DIR}/test/script/run_benchmark_diverge.sh
    DEPENDS spirv_vulkan_host ${RV_IRGEN} quad.vert.spv mandelbrot.frag.spv diverge.frag.spv
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

add_custom_target(cpu-scaling
    COMMAND ${CMAKE_COMMAND} -E env "SHADER_PACKET=1"
            bash ${CMAKE_SOURCE_DIR}/test/script/run_cpu_scaling.sh
    DEPENDS ${RV_IRGEN} life_cs_rv.o blur_cs_rv.o
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

# ─────────────────────────────────────────────────────────────────────────────
# `compare-backends`: static, hardware-independent structural comparison of the
# SPIR-V and RISC-V backends (both descend from the same LLVM IR). Builds every
# .spv and _rv.o the script reads, then prints the per-shader table. No QEMU,
# hardware, or GPU involved — see test/script/compare_backends.sh.
# ─────────────────────────────────────────────────────────────────────────────
set(COMPARE_DEPS ${RV_IRGEN} ${SPV_IRGEN})
foreach(anim ${ANIMATIONS_PROC})
    list(APPEND COMPARE_DEPS ${anim}.frag.spv ${anim}_rv.o)
endforeach()
foreach(cs life blur)
    list(APPEND COMPARE_DEPS ${cs}.comp.spv ${cs}_cs_rv.o)
endforeach()
list(APPEND COMPARE_DEPS
     mesh.vert.spv mesh.frag.spv mesh_rv.o
     terrain.vert.spv terrain.frag.spv terrain_rv.o)
add_custom_target(compare-backends
    COMMAND bash ${CMAKE_SOURCE_DIR}/test/script/compare_backends.sh
    DEPENDS ${COMPARE_DEPS}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)

# ─────────────────────────────────────────────────────────────────────────────
# spirv-val conformance over every emitted module (test/script/run_spirv_val.sh).
# The dependency list is collected by the spv_compile_* helpers into the global
# SPV_MODULES property, so a newly registered shader is validated automatically
# rather than needing to be remembered here.
# ─────────────────────────────────────────────────────────────────────────────
get_property(SPV_MODULES GLOBAL PROPERTY SPV_MODULES)
if(PYTHON3_EXE)
    set(PACKET_BENCH_DEPS mesh_rv.o)
    foreach(anim ${ANIMATIONS_PROC})
        list(APPEND PACKET_BENCH_DEPS ${anim}_rv.o)
    endforeach()
    add_custom_target(benchmark-packet-pipeline
        COMMAND ${PYTHON3_EXE} ${CMAKE_SOURCE_DIR}/test/script/bench_packet_pipeline.py
                --build-dir ${CMAKE_BINARY_DIR} --existing-objects
        DEPENDS ${PACKET_BENCH_DEPS}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        USES_TERMINAL)
endif()
add_custom_target(spirv-validate
    COMMAND ${CMAKE_COMMAND} -E env SPV_DIR=${SPV_DIR}
            bash ${CMAKE_SOURCE_DIR}/test/script/run_spirv_val.sh --no-build
    DEPENDS ${SPV_MODULES}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    USES_TERMINAL)
