// ShaderDialect.h — the `shader` MLIR dialect (see ShaderOps.td and
// MLIR_PLAN.md §2). One header pulls in the dialect, its enums, attributes,
// types and ops; the TableGen-generated pieces live in the build tree.

#pragma once

#include <mlir/Bytecode/BytecodeOpInterface.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Dialect.h>
#include <mlir/IR/OpDefinition.h>
#include <mlir/IR/OpImplementation.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Interfaces/InferTypeOpInterface.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>

#include "ShaderDialect.h.inc"
#include "ShaderEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "ShaderAttrs.h.inc"

#define GET_TYPEDEF_CLASSES
#include "ShaderTypes.h.inc"

#define GET_OP_CLASSES
#include "ShaderOps.h.inc"

namespace mlir::shader {

// Attributes an entry-point func.func carries. There is no dedicated entry op:
// a stage function is a plain func.func with `shader.stage` set (a StageAttr)
// and, for compute, `shader.workgroup_size` (DenseI32ArrayAttr of 3).
constexpr llvm::StringLiteral kStageAttrName = "shader.stage";
constexpr llvm::StringLiteral kWorkgroupSizeAttrName = "shader.workgroup_size";

}  // namespace mlir::shader
