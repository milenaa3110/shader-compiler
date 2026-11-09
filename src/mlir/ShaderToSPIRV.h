// ShaderToSPIRV.h — the SPIR-V side of MLIR_PLAN.md step 5.
//
// `convert-shader-to-spirv` turns a shader-dialect module (after inlining)
// into one `spirv.module` (Logical, GLSL450) holding a Vulkan entry point
// `main`, with the interface the Vulkan hosts were written against (that of
// the former hand-written emitter, deleted 2026-11-08):
//
//   in/out variables → Input/Output globals with Location (explicit
//     `layout(location=N)` or the positional counter in declaration order;
//     a matrix takes one slot per column); gl_* → BuiltIn globals;
//   scalar/vector/matrix/array uniforms → one PushConstant Block struct, one
//     member per uniform in declaration order, with the offsets the old
//     emitter computed (vec3 aligned to 16, matrices ColMajor with
//     MatrixStride 16 for 3/4 rows);
//   locals → Function variables; arith/math/scf/vector/func via the stock
//     *-to-spirv patterns, GLSL builtins → spirv.GL.* where MLIR 22 has the
//     instruction and arith expansions otherwise (step, smoothstep, refract,
//     faceforward).
//
// The result is ready for spirv::serialize (see irgen_spirv_mlir.cpp).

#pragma once

#include <mlir/Pass/Pass.h>
#include <mlir/Pass/PassManager.h>

#include <memory>

namespace mlir::shader {

std::unique_ptr<Pass> createConvertShaderToSPIRVPass();
void registerShaderToSPIRVPass();

/// shader-dialect module → module containing one spirv.module.
/// `pm` must be anchored on builtin.module.
LogicalResult buildShaderToSPIRVPipeline(PassManager& pm);

}  // namespace mlir::shader
