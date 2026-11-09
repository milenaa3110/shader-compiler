# frame_tests.sh — the explicit lists of tests that render comparable frames.
# Sourced by compare_generators.sh and compare_spirv_rv.sh.
#
# The frame-comparison scripts used to derive their inputs from whatever was
# in riscv/*.rv or test/shaders/animations/*_fs.src. That picked up hosts that
# render no frames (texlayer.rv is a self-checking test, run as the
# texlayer_rv ctest) and silently skipped animations whose binary was missing
# in one tree (matrix.rv). The scripts now run exactly these names, and a
# missing binary or source is a FAIL, not a skip. A new host test is not
# picked up by accident; a new animation has to be added here.
#
# FRAME_ANIMATIONS mirrors ANIMATIONS_PROC in CMakeLists.txt: full-screen
# fragment animations rendered by rv_host_fragment (<name>.rv) and, on the
# Vulkan side, by spirv_vulkan_host with scene_vs.src + <name>_fs.src (the
# same vertex source the RISC-V hosts link).
FRAME_ANIMATIONS=(mandelbrot julia voronoi waves tunnel ripple galaxy fire
                  reaction cellular earth scene3d diverge city ocean matrix)

# Cross-backend (SPIR-V vs RISC-V) frame tests: the animations plus the
# indexed mesh (mesh_vs.src + mesh_fs.src, mesh.rv vs spirv_vulkan_mesh_host).
# Not here: texture_test, whose two sides are different sources by design
# (texture_test_fs.src computes the marble on the CPU, texture_test_gpu_fs.src
# samples it on the GPU), so their frames are not expected to agree.
# Also matrix_ops: a numeric test of every matrix op (one op group per tile),
# rendered like an animation but kept out of FRAME_ANIMATIONS / the benchmark
# suite; its fragment source is in test/shaders/pipeline (see below).
# And the compute tests life and blur (storage buffers), and discard_mesh,
# the `discard` test on the mesh host (see below).
FRAME_SPIRV_TESTS=("${FRAME_ANIMATIONS[@]}" mesh matrix_ops life blur discard_mesh terrain)

# Mesh-host tests (mesh_vs.src + a fragment shader, 768x768): name →
# "fragment source|mesh spec", both relative to the repository root where a
# path. The RISC-V side is <name>.rv.
declare -A FRAME_SPIRV_MESH=(
    [mesh]="test/shaders/animations/mesh_fs.src|icosphere:3"
    [discard_mesh]="test/shaders/pipeline/discard_mesh_fs.src|test/assets/Jeep_Renegade_2016.obj"
)
# discard_mesh uses the jeep, not the bunny: the test must fail when a
# discarded fragment still writes depth (hiding the surface behind it). With
# that bug injected into the runtime the bunny, which overlaps itself little,
# was off by 0.0476 % per frame — under the 0.05 % threshold, i.e. undetected;
# the jeep is off by 0.199 % (FAIL), against 0.0012 % for the correct runtime.

# RISC-V modes a test is compared in (default: scalar). discard has its own
# logic in both the scalar trampoline path and the packet live mask.
declare -A FRAME_SPIRV_RV_MODES=(
    [discard_mesh]="scalar packet"
    [terrain]="scalar packet"
)

# Compute tests: name → Vulkan host. The source is
# test/shaders/animations/<name>_cs.src, the RISC-V side <name>.rv; both hosts
# write PPMs (life: every one of its 1000 generations, compared as frames;
# blur: the final image, one frame).
declare -A FRAME_SPIRV_COMPUTE=(
    [life]=spirv_vulkan_life_host
    [blur]=spirv_vulkan_compute_host
)

# Fragment sources that are not test/shaders/animations/<name>_fs.src
# (path relative to the repository root).
declare -A FRAME_SPIRV_SOURCES=(
    [matrix_ops]="test/shaders/pipeline/matrix_ops_fs.src"
)

# Tests with their own vertex shader on spirv_vulkan_host instead of
# scene_vs.src: name → "vertex source|vertex count". terrain renders the same
# terrain_vs.src on both backends (the SPIR-V backend converts gl_Position to
# Vulkan's clip convention; there is no Vulkan-specific copy any more).
declare -A FRAME_SPIRV_VS=(
    [terrain]="test/shaders/animations/terrain_vs.src|6144"
)

# Known numerical exceptions of the cross-backend comparison: test name →
# reason. Such a test is checked exactly like every other one (same
# tolerance, same per-frame threshold, same per-frame report); only when it
# misses the criterion is it reported as KNOWN-EXCEPTION instead of FAIL. If
# it meets the criterion it is a plain PASS. The exception covers only the
# numeric criterion: a test that does not compile, validate or render is a
# FAIL. Each entry is analysed in MLIR_PLAN.md (gate 5).
declare -A FRAME_SPIRV_EXCEPTIONS=(
    [galaxy]="star-field hash fract(sin(dx*127.3+dy*311.7)*43758.5) is ill-conditioned; RISC-V --fp-contract=fast fuses the shader's mul+add into FMA (without it: 0.0309 %, within threshold)"
)
