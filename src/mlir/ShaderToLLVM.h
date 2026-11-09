// ShaderToLLVM.h — the RISC-V side of MLIR_PLAN.md step 4.
//
// `convert-shader-to-llvm` rewrites every `shader` op and type into the llvm /
// arith / math / vector dialects while reproducing the ABI the RISC-V runtime,
// the trampolines (emit_trampolines.h) and the packetizer expect:
//
//   vs_main(i32 vid, i32 iid, <inputs…>, ptr _out)   _out: %VS_Output {gl_Position, outs…}
//   fs_main(<4 x f32> fragcoord, <varyings…>, ptr _out)   _out: %FS_Output {outs…} (omitted if none)
//   cs_main(<3 x i32> gid, lid, wgid, nwg)
//   uniforms → linkonce_odr globals named after the variable (samplers: ptr),
//   uniform arrays → external globals, SSBOs → external ptr globals,
//   matrices → %glsl.matCxR = { [C x <R x float>] }, textures → __tex*/__image*
//   runtime calls, discard → __frag_discard().
//
// `buildShaderToLLVMPipeline` adds the full sequence (inline, mem2reg, this
// pass, the standard *-to-llvm conversions) to a module-level pass manager.

#pragma once

#include <mlir/Pass/Pass.h>
#include <mlir/Pass/PassManager.h>

#include <memory>

namespace mlir::shader {

std::unique_ptr<Pass> createConvertShaderToLLVMPass();
void registerShaderToLLVMPass();

/// shader-dialect module → LLVM-dialect module, ready for translateModuleToLLVMIR.
/// `pm` must be anchored on builtin.module.
LogicalResult buildShaderToLLVMPipeline(PassManager& pm);

}  // namespace mlir::shader
