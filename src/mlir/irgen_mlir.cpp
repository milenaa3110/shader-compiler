// irgen_mlir — builds an MLIR module in the `shader` dialect.
//
//  irgen_mlir [out.mlir] < shader.src
//
// The frontend parses and semantically analyzes the input shader before
// translating its AST into MLIR. This tool does not perform lowering or
// target-specific code generation.

#include "../common/compile_profile.h"
#include "../common/error_utils_fmt.h"
#include "../frontend/ast/ast.h"
#include "../frontend/ast/ast_context.h"
#include "../frontend/parser/parser.h"
#include "../frontend/sema/sema.h"
#include "ShaderBuilder.h"

#include <llvm/Support/FileSystem.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/IR/MLIRContext.h>

#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char* argv[]) {
    CompileProfile profile;
    const char* outPath = argc >= 2 ? argv[1] : nullptr;

    std::string source((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    diag::setSource(source);
    profile.mark("read_source");

    ASTContext astCtx;
    auto nodes = ParseProgram(astCtx, source);
    profile.mark("lex_parse");
    if (nodes.empty()) { logError("[irgen_mlir] Parse failed or program is empty"); return 1; }

    SemanticAnalyzer sema(astCtx);
    if (sema.run(nodes) != 0) { logError("[irgen_mlir] Semantic analysis failed"); return 1; }
    profile.mark("sema");

    mlir::MLIRContext ctx;
    auto module = mlir::shader::buildShaderModule(ctx, astCtx, nodes);
    if (!module) { logError("[irgen_mlir] MLIR build failed"); return 1; }
    profile.mark("mlir_build");

    if (outPath) {
        std::error_code ec;
        llvm::raw_fd_ostream os(outPath, ec, llvm::sys::fs::OF_Text);
        if (ec) { logErrorFmt("[irgen_mlir] Cannot open {}: {}", outPath, ec.message()); return 1; }
        module->print(os);
        os.flush();
        std::cout << "Wrote " << outPath << " (shader dialect)\n";
    } else {
        module->print(llvm::outs());
    }
    profile.mark("write_output");
    profile.report();
    return 0;
}
