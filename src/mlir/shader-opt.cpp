// shader-opt — mlir-opt with the `shader` dialect registered, so IR can be
// written by hand (test/mlir/*.mlir), round-tripped, verified and run through
// passes without the frontend. The lowering pipelines land here too.

#include "ShaderDialect.h"
#include "ShaderToLLVM.h"
#include "ShaderToSPIRV.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlow.h>
#include <mlir/Dialect/Func/Extensions/AllExtensions.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/InitAllPasses.h>
#include <mlir/Tools/mlir-opt/MlirOptMain.h>

int main(int argc, char** argv) {
    mlir::registerAllPasses();
    mlir::shader::registerShaderToLLVMPass();
    mlir::shader::registerShaderToSPIRVPass();

    mlir::DialectRegistry registry;
    registry.insert<mlir::shader::ShaderDialect, mlir::func::FuncDialect,
                    mlir::arith::ArithDialect, mlir::math::MathDialect, mlir::scf::SCFDialect,
                    mlir::cf::ControlFlowDialect, mlir::memref::MemRefDialect,
                    mlir::vector::VectorDialect, mlir::ub::UBDialect, mlir::LLVM::LLVMDialect,
                    mlir::spirv::SPIRVDialect>();
    // func.call inlining is a dialect *extension*, not part of FuncDialect:
    // without this the inliner silently leaves every call in place.
    mlir::func::registerAllExtensions(registry);

    return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "shader-opt\n", registry));
}
