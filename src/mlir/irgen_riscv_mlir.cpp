// irgen_riscv_mlir — compiles shaders to LLVM IR for the RISC-V backend.
//
//   irgen_riscv_mlir [out.ll] < shader.src
//
// The frontend builds a module in the shader dialect, which is lowered to
// the LLVM dialect and exported as LLVM IR. The resulting module is passed
// through RISC-V post-processing stage before being written to the  output 
// file.
//
// Set IRGEN_MLIR_DUMP to print the shader and LLVM dialect modules to stderr.

#include "../common/compile_profile.h"
#include "../common/error_utils_fmt.h"
#include "../frontend/ast/ast.h"
#include "../frontend/ast/ast_context.h"
#include "../frontend/parser/parser.h"
#include "../frontend/sema/sema.h"
#include "ShaderBuilder.h"
#include "ShaderDialect.h"
#include "ShaderToLLVM.h"
#include "riscv_postprocess.h"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h>
#include <mlir/Dialect/Func/Extensions/AllExtensions.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/InitAllPasses.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Export.h>

#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char* argv[]) {
    CompileProfile profile;
    const char* outPath = argc >= 2 ? argv[1] : "module.ll";
    const bool dump = std::getenv("IRGEN_MLIR_DUMP") != nullptr;

    std::string source((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    diag::setSource(source);
    profile.mark("read_source");

    ASTContext astCtx;
    auto nodes = ParseProgram(astCtx, source);
    profile.mark("lex_parse");
    if (nodes.empty()) { logError("[irgen_riscv_mlir] Parse failed or program is empty"); return 1; }
    SemanticAnalyzer sema(astCtx);
    if (sema.run(nodes) != 0) { logError("[irgen_riscv_mlir] Semantic analysis failed"); return 1; }
    profile.mark("sema");

    mlir::registerAllPasses();
    mlir::shader::registerShaderToLLVMPass();
    mlir::DialectRegistry registry;
    registry.insert<mlir::shader::ShaderDialect, mlir::func::FuncDialect, mlir::arith::ArithDialect,
                    mlir::math::MathDialect, mlir::scf::SCFDialect, mlir::cf::ControlFlowDialect,
                    mlir::memref::MemRefDialect, mlir::vector::VectorDialect, mlir::ub::UBDialect,
                    mlir::LLVM::LLVMDialect>();
    mlir::registerBuiltinDialectTranslation(registry);
    mlir::registerLLVMDialectTranslation(registry);
    mlir::func::registerAllExtensions(registry);
    mlir::MLIRContext ctx(registry);

    auto module = mlir::shader::buildShaderModule(ctx, astCtx, nodes);
    if (!module) { logError("[irgen_riscv_mlir] MLIR build failed"); return 1; }
    profile.mark("mlir_build");
    if (dump) { llvm::errs() << "// ---- shader dialect ----\n"; module->print(llvm::errs()); }

    mlir::PassManager pm(&ctx, mlir::ModuleOp::getOperationName());
    if (failed(mlir::shader::buildShaderToLLVMPipeline(pm))) { logError("[irgen_riscv_mlir] bad pipeline"); return 1; }
    if (failed(pm.run(*module))) {
        if (dump) { llvm::errs() << "// ---- after failed lowering ----\n"; module->print(llvm::errs()); }
        logError("[irgen_riscv_mlir] shader-to-llvm lowering failed");
        return 1;
    }
    profile.mark("mlir_lower");
    if (dump) { llvm::errs() << "// ---- llvm dialect ----\n"; module->print(llvm::errs()); }

    auto llvmCtx = std::make_unique<llvm::LLVMContext>();
    std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(*module, *llvmCtx, "shader_module");
    if (!llvmModule) { logError("[irgen_riscv_mlir] LLVM IR export failed"); return 1; }
    profile.mark("llvm_export");

    if (!riscv_post::process(std::move(llvmCtx), std::move(llvmModule), nodes)) return 1;
    profile.mark("postprocess");

    if (!riscv_post::write(outPath)) return 1;
    profile.mark("write_output");
    profile.report();
    std::cout << "Wrote " << outPath << " (RISC-V + RVV target, MLIR path)\n";
    return 0;
}
