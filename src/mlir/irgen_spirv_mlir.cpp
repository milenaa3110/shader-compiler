// irgen_spirv_mlir — the MLIR-based replacement for irgen_spirv.
//
//   irgen_spirv_mlir [out.spv] < shader.src       (same CLI as irgen_spirv)
//
// parse → sema → ShaderBuilder → shader-to-spirv pipeline → spirv::serialize
// → .spv. The same shader-dialect module feeds irgen_riscv_mlir, so both
// backends now start from one IR built from one source.
//
// IRGEN_MLIR_DUMP=1 prints the shader-dialect module and the spirv-dialect
// module to stderr, for debugging a lowering.

#include "../common/compile_profile.h"
#include "../common/error_utils_fmt.h"
#include "../frontend/ast/ast.h"
#include "../frontend/ast/ast_context.h"
#include "../frontend/parser/parser.h"
#include "../frontend/sema/sema.h"
#include "ShaderBuilder.h"
#include "ShaderDialect.h"
#include "ShaderToSPIRV.h"

#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/Extensions/AllExtensions.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/InitAllPasses.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Target/SPIRV/Serialization.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char* argv[]) {
    CompileProfile profile;
    const char* outPath = argc >= 2 ? argv[1] : "module.spv";
    const bool dump = std::getenv("IRGEN_MLIR_DUMP") != nullptr;

    std::string source((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    diag::setSource(source);
    profile.mark("read_source");

    ASTContext astCtx;
    auto nodes = ParseProgram(astCtx, source);
    profile.mark("lex_parse");
    if (nodes.empty()) { logError("[irgen_spirv_mlir] Parse failed or program is empty"); return 1; }
    SemanticAnalyzer sema(astCtx);
    if (sema.run(nodes) != 0) { logError("[irgen_spirv_mlir] Semantic analysis failed"); return 1; }
    profile.mark("sema");

    mlir::registerAllPasses();
    mlir::shader::registerShaderToSPIRVPass();
    mlir::DialectRegistry registry;
    registry.insert<mlir::shader::ShaderDialect, mlir::func::FuncDialect, mlir::arith::ArithDialect,
                    mlir::math::MathDialect, mlir::scf::SCFDialect, mlir::memref::MemRefDialect,
                    mlir::vector::VectorDialect, mlir::ub::UBDialect, mlir::spirv::SPIRVDialect>();
    mlir::func::registerAllExtensions(registry);  // func.call inlining lives in an extension
    mlir::MLIRContext ctx(registry);

    auto module = mlir::shader::buildShaderModule(ctx, astCtx, nodes);
    if (!module) { logError("[irgen_spirv_mlir] MLIR build failed"); return 1; }
    profile.mark("mlir_build");
    if (dump) { llvm::errs() << "// ---- shader dialect ----\n"; module->print(llvm::errs()); }

    mlir::PassManager pm(&ctx, mlir::ModuleOp::getOperationName());
    if (failed(mlir::shader::buildShaderToSPIRVPipeline(pm))) { logError("[irgen_spirv_mlir] bad pipeline"); return 1; }
    if (failed(pm.run(*module))) {
        if (dump) { llvm::errs() << "// ---- after failed lowering ----\n"; module->print(llvm::errs()); }
        logError("[irgen_spirv_mlir] shader-to-spirv lowering failed");
        return 1;
    }
    profile.mark("mlir_lower");
    if (dump) { llvm::errs() << "// ---- spirv dialect ----\n"; module->print(llvm::errs()); }

    mlir::spirv::ModuleOp spv;
    for (auto m : module->getOps<mlir::spirv::ModuleOp>()) { spv = m; break; }
    if (!spv) { logError("[irgen_spirv_mlir] no spirv.module after lowering"); return 1; }

    llvm::SmallVector<uint32_t, 0> binary;
    if (failed(mlir::spirv::serialize(spv, binary))) { logError("[irgen_spirv_mlir] SPIR-V serialization failed"); return 1; }
    profile.mark("serialize");

    std::ofstream os(outPath, std::ios::binary);
    if (!os) { logErrorFmt("[irgen_spirv_mlir] Cannot open {}", outPath); return 1; }
    os.write(reinterpret_cast<const char*>(binary.data()), static_cast<std::streamsize>(binary.size() * sizeof(uint32_t)));
    if (!os) { logErrorFmt("[irgen_spirv_mlir] Cannot write {}", outPath); return 1; }
    profile.mark("write_output");
    profile.report();
    std::cout << "Wrote " << outPath << " (SPIR-V, MLIR path)\n";
    return 0;
}
