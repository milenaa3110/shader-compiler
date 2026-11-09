// riscv_postprocess.cpp — see riscv_postprocess.h. Mirrors main_lib_riscv.cpp
// from the point where codegen has finished.

#include "riscv_postprocess.h"

#include "../codegen/codegen_state/codegen_state.h"
#include "../codegen/emit/emit_fs_packet.h"
#include "../codegen/emit/emit_trampolines.h"
#include "../common/error_utils_fmt.h"
#include "../frontend/ast/ast.h"

#include <llvm/IR/Verifier.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/TargetParser/Triple.h>
#include <llvm/Transforms/Utils/ModuleUtils.h>

#include <cstdlib>
#include <iostream>

extern std::vector<StageVar> StageInputVars;
extern std::vector<StageVar> StageOutputVars;

namespace riscv_post {

bool process(std::unique_ptr<llvm::LLVMContext> ctx, std::unique_ptr<llvm::Module> module,
             const std::vector<ExprAST*>& program) {
    Context = std::move(ctx);
    TheModule = std::move(module);
    Builder = std::make_unique<llvm::IRBuilder<>>(*Context);
    NamedValues.clear();
    StageInputVars.clear();
    StageOutputVars.clear();

    // Struct types: the exported module already defines them by name.
    for (auto* n : program)
        if (auto* sd = llvm::dyn_cast_or_null<StructDeclExprAST>(n)) {
            llvm::StructType* st = llvm::StructType::getTypeByName(*Context, sd->Name);
            if (!st) st = llvm::StructType::create(*Context, sd->Name);
            StructInfo info;
            info.Type = st;
            for (auto& f : sd->Fields) info.FieldNames.push_back(f.second);
            NamedStructTypes[sd->Name] = std::move(info);
        }

    // Declarations: these reuse the exported globals and only add the
    // metadata / side tables the trampolines and packetizer read.
    for (auto* n : program) {
        if (!n) continue;
        switch (n->getKind()) {
            case ExprAST::Kind::StageVarDecl:
            case ExprAST::Kind::UniformDecl:
            case ExprAST::Kind::UniformArrayDecl:
            case ExprAST::Kind::StorageBufferDecl:
                if (!n->codegen()) { logError("[irgen_riscv_mlir] declaration post-processing failed"); return false; }
                break;
            default:
                break;
        }
    }

    // Entry function metadata, as FunctionAST::codegen stamps it.
    FunctionAST* entry = nullptr;
    for (auto* n : program)
        if (auto* f = llvm::dyn_cast_or_null<FunctionAST>(n); f && f->Attrs.isEntry && f->Attrs.stage) entry = f;
    if (entry) {
        const char* fname = *entry->Attrs.stage == ShaderStage::Vertex     ? "vs_main"
                            : *entry->Attrs.stage == ShaderStage::Fragment ? "fs_main"
                                                                           : "cs_main";
        llvm::Function* F = TheModule->getFunction(fname);
        if (!F) { logErrorFmt("[irgen_riscv_mlir] entry function {} missing after lowering", fname); return false; }
        auto* i32Ty = llvm::Type::getInt32Ty(*Context);
        const char* stageStr = *entry->Attrs.stage == ShaderStage::Vertex     ? "vertex"
                               : *entry->Attrs.stage == ShaderStage::Fragment ? "fragment"
                                                                              : "compute";
        F->setMetadata("shader.stage", llvm::MDNode::get(*Context, llvm::MDString::get(*Context, stageStr)));
        std::vector<llvm::Metadata*> ioLocs;
        auto addLocs = [&](const std::vector<StageVar>& vars) {
            for (auto& sv : vars) {
                if (sv.location < 0) continue;
                llvm::Metadata* pair[] = {llvm::MDString::get(*Context, sv.name),
                                          llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32Ty, sv.location))};
                ioLocs.push_back(llvm::MDNode::get(*Context, pair));
            }
        };
        addLocs(StageInputVars);
        addLocs(StageOutputVars);
        if (!ioLocs.empty()) F->setMetadata("shader.io.location", llvm::MDNode::get(*Context, ioLocs));
        if (entry->Attrs.workgroupSize) {
            auto& ws = *entry->Attrs.workgroupSize;
            llvm::Metadata* mds[] = {llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32Ty, ws[0])),
                                     llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32Ty, ws[1])),
                                     llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32Ty, ws[2]))};
            F->setMetadata("shader.workgroup_size", llvm::MDNode::get(*Context, mds));
        }
    }

    bool hasStageEntry = false;
    for (auto& F : *TheModule)
        if (F.hasMetadata("shader.stage")) { hasStageEntry = true; break; }
    if (hasStageEntry && !emitPipelineTrampolines()) {
        logError("[irgen_riscv_mlir] pipeline trampoline emission failed");
        return false;
    }

    if (hasStageEntry) {
        fspacket::PacketEmitter pe;
        bool ok = pe.run(program);
        if (std::getenv("SHADER_EMIT_PACKET"))
            std::cout << (ok ? "Emitted packet (SPMD width " : "packet: bailed (")
                      << (ok ? std::to_string(fspacket::kW) + ")" : "unsupported constructs)") << "\n";
    }

    if (!TheModule->getGlobalVariable("__shader_packet_width")) {
        auto* i32Ty = llvm::Type::getInt32Ty(*Context);
        auto* marker = new llvm::GlobalVariable(*TheModule, i32Ty, true, llvm::GlobalValue::LinkOnceODRLinkage,
                                                llvm::ConstantInt::get(i32Ty, fspacket::kW), "__shader_packet_width");
        llvm::appendToUsed(*TheModule, {marker});
    }

    TheModule->setTargetTriple(llvm::Triple("riscv64-unknown-linux-gnu"));
    TheModule->setDataLayout("e-m:e-p:64:64-i64:64-i128:128-n32:64-S128");
    for (auto& F : *TheModule) {
        if (F.isDeclaration()) continue;
        F.addFnAttr("target-cpu", "generic-rv64");
        F.addFnAttr("target-features", "+m,+a,+f,+d,+v,+zve64f");
    }

    if (llvm::verifyModule(*TheModule, &llvm::errs())) {
        logError("[irgen_riscv_mlir] invalid LLVM module after post-processing");
        return false;
    }
    return true;
}

bool write(const char* path) {
    if (std::string(path) == "-") {
        TheModule->print(llvm::outs(), nullptr);
        return true;
    }
    std::error_code ec;
    llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_Text);
    if (ec) { logErrorFmt("[irgen_riscv_mlir] cannot open {}: {}", path, ec.message()); return false; }
    TheModule->print(os, nullptr);
    os.flush();
    return true;
}

}  // namespace riscv_post
