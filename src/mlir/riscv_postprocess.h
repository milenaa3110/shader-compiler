// riscv_postprocess.h — what irgen_riscv did *after* codegen, applied to the
// llvm::Module exported from MLIR: stage-variable bookkeeping, uniform / SSBO
// metadata, entry-function metadata, pipeline trampolines, the SPMD packetizer
// (phase 1 keeps the AST packetizer — see MLIR_PLAN.md), the packet-width
// marker, and the RISC-V target stamping. Lives in its own TU because the
// trampoline/packetizer headers do `using namespace llvm;`, which cannot share
// a translation unit with MLIR code.

#pragma once

#include <memory>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
}  // namespace llvm
class ExprAST;

namespace riscv_post {

/// Takes ownership of the context and module (they become the old code
/// generator's globals), applies the post-processing, verifies the module.
/// Returns false after reporting a diagnostic.
bool process(std::unique_ptr<llvm::LLVMContext> ctx, std::unique_ptr<llvm::Module> module,
             const std::vector<ExprAST*>& program);

/// Print the processed module to `path` ("-" for stdout). Returns false on I/O error.
bool write(const char* path);

}  // namespace riscv_post
