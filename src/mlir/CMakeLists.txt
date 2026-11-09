# src/mlir — the `shader` dialect (TableGen + C++) and the shader-opt tool.
# Generated .inc files land in this directory's build-tree twin and are
# included by bare name, so both the source and the binary dir are public
# include paths of shader_dialect.

# tablegen() picks its -I flags up from the directory's INCLUDE_DIRECTORIES
# property, not from target properties, so MLIR's .td files need this here.
include_directories(${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})

set(LLVM_TARGET_DEFINITIONS ShaderOps.td)
mlir_tablegen(ShaderDialect.h.inc   -gen-dialect-decls -dialect=shader)
mlir_tablegen(ShaderDialect.cpp.inc -gen-dialect-defs  -dialect=shader)
mlir_tablegen(ShaderEnums.h.inc     -gen-enum-decls)
mlir_tablegen(ShaderEnums.cpp.inc   -gen-enum-defs)
mlir_tablegen(ShaderAttrs.h.inc     -gen-attrdef-decls -attrdefs-dialect=shader)
mlir_tablegen(ShaderAttrs.cpp.inc   -gen-attrdef-defs  -attrdefs-dialect=shader)
mlir_tablegen(ShaderTypes.h.inc     -gen-typedef-decls -typedefs-dialect=shader)
mlir_tablegen(ShaderTypes.cpp.inc   -gen-typedef-defs  -typedefs-dialect=shader)
mlir_tablegen(ShaderOps.h.inc       -gen-op-decls)
mlir_tablegen(ShaderOps.cpp.inc     -gen-op-defs)
add_public_tablegen_target(ShaderOpsIncGen)

add_library(shader_dialect STATIC ShaderDialect.cpp)
add_dependencies(shader_dialect ShaderOpsIncGen)
target_include_directories(shader_dialect PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
    ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
target_compile_definitions(shader_dialect PUBLIC ${LLVM_DEFINITIONS})
target_link_libraries(shader_dialect PUBLIC MLIR LLVM)
set_property(TARGET shader_dialect PROPERTY POSITION_INDEPENDENT_CODE ON)

# Every executable that links the MLIR shared library MUST export its dynamic
# symbols (as mlir-opt itself does). MLIR identifies interfaces and traits by
# TypeIDs that libMLIR.so exports as weak/unique symbols; an executable that
# does not export its own copies ends up with two IDs for e.g.
# MemRefElementTypeInterface — the one our dialect registers and the one
# libMLIR's checks look up — and `memref<!shader.mat<...>>` is then rejected
# as an invalid element type even though the type implements the interface.
set(MLIR_EXE_LINK_OPTIONS -Wl,--export-dynamic PARENT_SCOPE)
set(MLIR_EXE_LINK_OPTIONS -Wl,--export-dynamic)

# Lowerings (step 4: shader → llvm, step 5: shader → spirv).
add_library(shader_lowering STATIC ShaderToLLVM.cpp ShaderToSPIRV.cpp)
target_link_libraries(shader_lowering PUBLIC shader_dialect)

add_executable(shader-opt shader-opt.cpp)
target_link_libraries(shader-opt PRIVATE shader_lowering)
target_link_options(shader-opt PRIVATE ${MLIR_EXE_LINK_OPTIONS})
set_target_properties(shader-opt PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# AST → MLIR builder. Depends on the frontend (parser, sema, AST) which lives
# in compiler_common together with the old LLVM code generator; the builder
# itself touches none of the LLVM-IR codegen.
add_library(shader_builder STATIC ShaderBuilder.cpp)
target_link_libraries(shader_builder PUBLIC shader_dialect compiler_common)
target_include_directories(shader_builder PUBLIC ${CMAKE_SOURCE_DIR}/src)

add_executable(irgen_mlir irgen_mlir.cpp)
target_link_libraries(irgen_mlir PRIVATE shader_builder)
target_link_options(irgen_mlir PRIVATE ${MLIR_EXE_LINK_OPTIONS})
set_target_properties(irgen_mlir PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# RISC-V tool on the MLIR path. riscv_postprocess.cpp is the old post-codegen
# tail (trampolines, packetizer, target stamping) in its own TU; the packet
# width is baked in exactly as for irgen_riscv.
add_executable(irgen_riscv_mlir irgen_riscv_mlir.cpp riscv_postprocess.cpp)
target_link_libraries(irgen_riscv_mlir PRIVATE shader_builder shader_lowering compiler_common)
target_compile_definitions(irgen_riscv_mlir PRIVATE SHADER_PACKET_WIDTH=${_PKT_W})
target_link_options(irgen_riscv_mlir PRIVATE ${MLIR_EXE_LINK_OPTIONS})
set_target_properties(irgen_riscv_mlir PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${RISCV_DIR})
add_dependencies(irgen_riscv_mlir _output_dirs)

# SPIR-V tool (the only SPIR-V generator; irgen_spirv_mlir out.spv < src).
add_executable(irgen_spirv_mlir irgen_spirv_mlir.cpp)
target_link_libraries(irgen_spirv_mlir PRIVATE shader_builder shader_lowering compiler_common)
target_link_options(irgen_spirv_mlir PRIVATE ${MLIR_EXE_LINK_OPTIONS})
set_target_properties(irgen_spirv_mlir PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${SPV_DIR})
add_dependencies(irgen_spirv_mlir _output_dirs)
