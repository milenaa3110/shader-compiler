// ShaderBuilder.h — AST → MLIR (MLIR_PLAN.md step 3).
//
// Walks the parsed, sema-typed program and emits one builtin.module in the
// `shader` + arith + math + scf + memref + vector dialects. This replaces the
// AST → LLVM IR code generator (ast.cpp / codegen_state.cpp / helpers); both
// backends are then lowerings of this one module.
//
// Design points (see MLIR_PLAN.md §2):
//  - every glsl::Type the semantic analyzer stamped on a node is mapped 1:1
//    (matrices, arrays, structs, samplers get `shader` types);
//  - locals are 0-d memrefs (memref.alloca / load / store), promoted later by
//    mem2reg; stage inputs are read with shader.load_input, stage outputs are
//    locals that are written back with shader.store_output at the single exit;
//  - control flow is fully structured (scf.if / scf.while). `break`,
//    `continue`, `return` and `discard` become i1 flags; statements after one
//    of them are guarded, loops test the flags in their condition, and every
//    function has exactly one exit — what the SPIR-V side needs, and what
//    LLVM's SimplifyCFG/jump threading folds back into plain branches;
//  - entry points are `func.func` with `shader.stage` / `shader.workgroup_size`
//    attributes, user functions are plain func.func (out/inout as memref).

#pragma once

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/OwningOpRef.h>

#include <vector>

class ASTContext;
class ExprAST;

namespace mlir::shader {

/// Build a module from a sema-checked program. Returns a null OwningOpRef and
/// reports diagnostics through the frontend's logErrorAt on failure. The
/// resulting module is verified before being returned.
OwningOpRef<ModuleOp> buildShaderModule(MLIRContext& ctx, ASTContext& astCtx,
                                        const std::vector<ExprAST*>& program,
                                        llvm::StringRef moduleName = "shader_module");

}  // namespace mlir::shader
