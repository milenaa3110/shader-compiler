// mlir_smoke.cpp — build-integration check for the MLIR migration (MLIR_PLAN.md
// step 1). Proves, with no frontend involved, that the toolchain this tree is
// configured against can:
//
//   1. build an MLIR module from C++ (func + arith + math),
//   2. lower it through the standard *-to-llvm conversions and export a real
//      llvm::Module with translateModuleToLLVMIR (the RISC-V path), and
//   3. build a spirv.module and serialize it to a SPIR-V binary (the GPU path).
//
// Both artifacts are written to the directory given as argv[1] so the ctest
// wrapper can run llvm-as / spirv-val over them. Exit status is non-zero on any
// failure, so a missing conversion library or a broken serializer surfaces here
// rather than deep inside the real code generator later.

#include <mlir/Conversion/Passes.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVAttributes.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVEnums.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Pass/PassRegistry.h>
#include <mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Export.h>
#include <mlir/Target/SPIRV/Serialization.h>

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/raw_ostream.h>

#include <cstdio>
#include <fstream>
#include <string>

using namespace mlir;

namespace {

// func.func @f(%x: f32) -> f32 { return sqrt(%x * 2.0) }
ModuleOp buildStandardModule(OpBuilder& b, Location loc) {
    // The builder-taking ModuleOp::create inserts at the builder's current
    // insertion point; a top-level module must be created detached.
    ModuleOp mod = ModuleOp::create(loc, "smoke");
    b.setInsertionPointToEnd(mod.getBody());

    Type f32 = b.getF32Type();
    auto fn = func::FuncOp::create(b, loc, "f", b.getFunctionType({f32}, {f32}));
    Block* entry = fn.addEntryBlock();
    b.setInsertionPointToStart(entry);
    Value x = entry->getArgument(0);
    Value two = arith::ConstantOp::create(b, loc, b.getF32FloatAttr(2.0f));
    Value m = arith::MulFOp::create(b, loc, x, two);
    Value s = math::SqrtOp::create(b, loc, m);
    func::ReturnOp::create(b, loc, ValueRange{s});
    return mod;
}

// The same function as a spirv.module, plus the minimal GLCompute entry point
// spirv-val demands of a Shader module (no OpEntryPoint is an error unless the
// Linkage capability is declared).
spirv::ModuleOp buildSpirvModule(OpBuilder& b, Location loc) {
    MLIRContext* ctx = b.getContext();
    auto vce = spirv::VerCapExtAttr::get(spirv::Version::V_1_0,
                                         {spirv::Capability::Shader}, {}, ctx);
    auto mod = spirv::ModuleOp::create(b, loc, spirv::AddressingModel::Logical,
                                       spirv::MemoryModel::GLSL450, vce);
    b.setInsertionPointToEnd(mod.getBody());

    Type f32 = b.getF32Type();
    auto fn = spirv::FuncOp::create(b, loc, "f", b.getFunctionType({f32}, {f32}));
    Block* entry = fn.addEntryBlock();
    b.setInsertionPointToStart(entry);
    Value x = entry->getArgument(0);
    Value two = spirv::ConstantOp::create(b, loc, f32, b.getF32FloatAttr(2.0f));
    Value m = spirv::FMulOp::create(b, loc, x, two);
    Value s = spirv::GLSqrtOp::create(b, loc, m);
    spirv::ReturnValueOp::create(b, loc, s);

    b.setInsertionPointToEnd(mod.getBody());
    auto mainFn = spirv::FuncOp::create(b, loc, "main", b.getFunctionType({}, {}));
    Block* mainEntry = mainFn.addEntryBlock();
    b.setInsertionPointToStart(mainEntry);
    spirv::ReturnOp::create(b, loc);

    b.setInsertionPointToEnd(mod.getBody());
    spirv::EntryPointOp::create(b, loc, spirv::ExecutionModel::GLCompute, mainFn,
                                ArrayRef<Attribute>{});
    spirv::ExecutionModeOp::create(b, loc, mainFn, spirv::ExecutionMode::LocalSize,
                                   ArrayRef<int32_t>{1, 1, 1});
    return mod;
}

bool writeFile(const std::string& path, const char* data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(data, static_cast<std::streamsize>(size));
    return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <out-dir>\n", argv[0]);
        return 2;
    }
    const std::string outDir = argv[1];

    DialectRegistry registry;
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    LLVM::LLVMDialect, spirv::SPIRVDialect>();
    registerBuiltinDialectTranslation(registry);
    registerLLVMDialectTranslation(registry);
    // The *-to-llvm passes are looked up by name through the pipeline parser.
    registerConversionPasses();

    MLIRContext ctx(registry);
    ctx.loadAllAvailableDialects();
    OpBuilder b(&ctx);
    Location loc = b.getUnknownLoc();

    // ── Path 1: func/arith/math → llvm dialect → llvm::Module ────────────────
    ModuleOp mod = buildStandardModule(b, loc);
    if (failed(verify(mod))) {
        llvm::errs() << "[mlir_smoke] standard module does not verify\n";
        return 1;
    }
    // The textual pipeline is *added to* pm, so it must not repeat pm's own
    // anchor: "builtin.module(...)" here would nest a second module-level
    // manager that only runs on modules nested inside the one we run on, i.e.
    // on nothing, and the run reports success having done no work.
    PassManager pm(&ctx, ModuleOp::getOperationName());
    if (failed(parsePassPipeline(
            "convert-math-to-llvm,convert-arith-to-llvm,"
            "convert-func-to-llvm,reconcile-unrealized-casts",
            pm))) {
        llvm::errs() << "[mlir_smoke] cannot parse the to-llvm pipeline\n";
        return 1;
    }
    if (failed(pm.run(mod))) {
        llvm::errs() << "[mlir_smoke] to-llvm lowering failed\n";
        return 1;
    }
    llvm::LLVMContext llvmCtx;
    std::unique_ptr<llvm::Module> llvmMod = translateModuleToLLVMIR(mod, llvmCtx, "smoke");
    if (!llvmMod || llvm::verifyModule(*llvmMod, &llvm::errs())) {
        llvm::errs() << "[mlir_smoke] translateModuleToLLVMIR failed; module after lowering:\n";
        mod.print(llvm::errs());
        return 1;
    }
    {
        std::error_code ec;
        llvm::raw_fd_ostream os(outDir + "/smoke.ll", ec, llvm::sys::fs::OF_Text);
        if (ec) {
            llvm::errs() << "[mlir_smoke] cannot write smoke.ll: " << ec.message() << "\n";
            return 1;
        }
        llvmMod->print(os, nullptr);
    }

    // ── Path 2: spirv dialect → SPIR-V binary ────────────────────────────────
    ModuleOp top = ModuleOp::create(loc, "smoke_spv");  // detached, see above
    b.setInsertionPointToEnd(top.getBody());
    spirv::ModuleOp spv = buildSpirvModule(b, loc);
    if (failed(verify(top))) {
        llvm::errs() << "[mlir_smoke] spirv module does not verify\n";
        return 1;
    }
    SmallVector<uint32_t, 256> words;
    if (failed(spirv::serialize(spv, words))) {
        llvm::errs() << "[mlir_smoke] spirv::serialize failed\n";
        return 1;
    }
    if (!writeFile(outDir + "/smoke.spv", reinterpret_cast<const char*>(words.data()),
                   words.size() * sizeof(uint32_t))) {
        llvm::errs() << "[mlir_smoke] cannot write smoke.spv\n";
        return 1;
    }

    llvm::outs() << "[mlir_smoke] ok: smoke.ll (" << llvmMod->size() << " functions), smoke.spv ("
                 << words.size() * 4 << " bytes)\n";
    return 0;
}
