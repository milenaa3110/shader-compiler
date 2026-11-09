// ShaderDialect.cpp — registration plus the type and op verifiers that the
// declarative ODS constraints cannot express (matrix shapes, struct member
// indices, texture coordinate arity).

#include "ShaderDialect.h"

#include <llvm/ADT/TypeSwitch.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/DialectImplementation.h>
#include <mlir/Transforms/InliningUtils.h>

using namespace mlir;
using namespace mlir::shader;

#include "ShaderDialect.cpp.inc"
#include "ShaderEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "ShaderAttrs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "ShaderTypes.cpp.inc"

#define GET_OP_CLASSES
#include "ShaderOps.cpp.inc"

namespace {
// GLSL has no recursion, so every user function is inlined into the entry
// point before lowering; that removes out/inout memref parameters from all
// signatures. The inliner refuses regions holding ops of a dialect without
// this interface, and nothing in `shader` is sensitive to being moved.
struct ShaderInlinerInterface : public DialectInlinerInterface {
    using DialectInlinerInterface::DialectInlinerInterface;
    bool isLegalToInline(Operation*, Region*, bool, IRMapping&) const final { return true; }
    bool isLegalToInline(Region*, Region*, bool, IRMapping&) const final { return true; }
};
}  // namespace

void ShaderDialect::initialize() {
    addInterfaces<ShaderInlinerInterface>();
    addAttributes<
#define GET_ATTRDEF_LIST
#include "ShaderAttrs.cpp.inc"
        >();
    addTypes<
#define GET_TYPEDEF_LIST
#include "ShaderTypes.cpp.inc"
        >();
    addOperations<
#define GET_OP_LIST
#include "ShaderOps.cpp.inc"
        >();
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

LogicalResult MatrixType::verify(function_ref<InFlightDiagnostic()> emitError, unsigned cols,
                                 unsigned rows, Type elementType) {
    if (cols < 2 || cols > 4 || rows < 2 || rows > 4)
        return emitError() << "matrix dimensions must be in 2..4, got " << cols << "x" << rows;
    if (!elementType.isF32() && !elementType.isF64())
        return emitError() << "matrix element type must be f32 or f64, got " << elementType;
    return success();
}

VectorType MatrixType::getColumnType() const {
    return VectorType::get({static_cast<int64_t>(getRows())}, getElementType());
}

LogicalResult ArrayType::verify(function_ref<InFlightDiagnostic()> emitError, unsigned size,
                                Type elementType) {
    if (size == 0) return emitError() << "array size must be positive";
    if (!elementType) return emitError() << "array element type missing";
    return success();
}

//===----------------------------------------------------------------------===//
// Verifier helpers
//===----------------------------------------------------------------------===//

namespace {

unsigned vecLen(Type t) { return cast<VectorType>(t).getNumElements(); }
Type vecElem(Type t) { return cast<VectorType>(t).getElementType(); }

// Scalar element type of a scalar, vector or matrix operand.
Type scalarOf(Type t) {
    if (auto v = dyn_cast<VectorType>(t)) return v.getElementType();
    if (auto m = dyn_cast<MatrixType>(t)) return m.getElementType();
    return t;
}

LogicalResult checkVecMatElem(Operation* op, Type vec, MatrixType mat) {
    if (vecElem(vec) != mat.getElementType())
        return op->emitOpError("vector and matrix element types differ");
    return success();
}

}  // namespace

//===----------------------------------------------------------------------===//
// Matrix ops
//===----------------------------------------------------------------------===//

LogicalResult MatTimesVecOp::verify() {
    MatrixType m = getMatrix().getType();
    if (failed(checkVecMatElem(*this, getVector().getType(), m))) return failure();
    if (vecLen(getVector().getType()) != m.getCols())
        return emitOpError("vector length must equal the matrix column count");
    if (vecLen(getResult().getType()) != m.getRows())
        return emitOpError("result length must equal the matrix row count");
    return success();
}

LogicalResult VecTimesMatOp::verify() {
    MatrixType m = getMatrix().getType();
    if (failed(checkVecMatElem(*this, getVector().getType(), m))) return failure();
    if (vecLen(getVector().getType()) != m.getRows())
        return emitOpError("vector length must equal the matrix row count");
    if (vecLen(getResult().getType()) != m.getCols())
        return emitOpError("result length must equal the matrix column count");
    return success();
}

LogicalResult MatTimesMatOp::verify() {
    MatrixType l = getLhs().getType(), r = getRhs().getType(), res = getResult().getType();
    if (l.getElementType() != r.getElementType() || l.getElementType() != res.getElementType())
        return emitOpError("element types differ");
    if (l.getCols() != r.getRows())
        return emitOpError("lhs column count must equal rhs row count");
    if (res.getRows() != l.getRows() || res.getCols() != r.getCols())
        return emitOpError("result must be ") << r.getCols() << "x" << l.getRows();
    return success();
}

namespace {
LogicalResult verifyMatElementwise(Operation* op, Type lhs, Type rhs, MatrixType res) {
    auto lm = dyn_cast<MatrixType>(lhs);
    auto rm = dyn_cast<MatrixType>(rhs);
    if (!lm && !rm) return op->emitOpError("at least one operand must be a matrix");
    if (lm && lm != res) return op->emitOpError("lhs matrix type must match the result");
    if (rm && rm != res) return op->emitOpError("rhs matrix type must match the result");
    if (scalarOf(lhs) != res.getElementType() || scalarOf(rhs) != res.getElementType())
        return op->emitOpError("scalar operand must have the matrix element type");
    return success();
}
}  // namespace

LogicalResult MatAddOp::verify() { return verifyMatElementwise(*this, getLhs().getType(), getRhs().getType(), getResult().getType()); }
LogicalResult MatSubOp::verify() { return verifyMatElementwise(*this, getLhs().getType(), getRhs().getType(), getResult().getType()); }
LogicalResult MatMulElemOp::verify() { return verifyMatElementwise(*this, getLhs().getType(), getRhs().getType(), getResult().getType()); }
LogicalResult MatDivOp::verify() { return verifyMatElementwise(*this, getLhs().getType(), getRhs().getType(), getResult().getType()); }

LogicalResult MatTransposeOp::verify() {
    MatrixType m = getMatrix().getType(), r = getResult().getType();
    if (m.getElementType() != r.getElementType() || m.getRows() != r.getCols() ||
        m.getCols() != r.getRows())
        return emitOpError("result must be the transposed shape");
    return success();
}

LogicalResult MatInverseOp::verify() {
    if (!getMatrix().getType().isSquare()) return emitOpError("requires a square matrix");
    return success();
}

LogicalResult MatDeterminantOp::verify() {
    MatrixType m = getMatrix().getType();
    if (!m.isSquare()) return emitOpError("requires a square matrix");
    if (getResult().getType() != m.getElementType())
        return emitOpError("result must have the matrix element type");
    return success();
}

LogicalResult MatOuterProductOp::verify() {
    MatrixType r = getResult().getType();
    if (failed(checkVecMatElem(*this, getColumn().getType(), r))) return failure();
    if (vecLen(getColumn().getType()) != r.getRows() || vecLen(getRow().getType()) != r.getCols())
        return emitOpError("result must be |row| columns by |column| rows");
    return success();
}

LogicalResult MatColumnOp::verify() {
    MatrixType m = getMatrix().getType();
    if (getResult().getType() != m.getColumnType())
        return emitOpError("result must be the matrix column type ") << m.getColumnType();
    return success();
}

LogicalResult MatInsertColumnOp::verify() {
    MatrixType m = getResult().getType();
    if (getMatrix().getType() != m) return emitOpError("matrix and result types must match");
    if (getColumn().getType() != m.getColumnType())
        return emitOpError("column must be the matrix column type ") << m.getColumnType();
    return success();
}

LogicalResult MatConstructOp::verify() {
    MatrixType m = getResult().getType();
    if (getColumns().size() != m.getCols())
        return emitOpError("expected ") << m.getCols() << " columns, got " << getColumns().size();
    for (Value c : getColumns())
        if (c.getType() != m.getColumnType())
            return emitOpError("every column must be ") << m.getColumnType();
    return success();
}

//===----------------------------------------------------------------------===//
// Arrays and structs
//===----------------------------------------------------------------------===//

LogicalResult ArrayExtractOp::verify() {
    if (getResult().getType() != getArray().getType().getElementType())
        return emitOpError("result must be the array element type");
    return success();
}

LogicalResult ArrayInsertOp::verify() {
    if (getValue().getType() != getArray().getType().getElementType())
        return emitOpError("value must be the array element type");
    return success();
}

LogicalResult ArrayConstructOp::verify() {
    ArrayType a = getResult().getType();
    if (getElements().size() != a.getSize())
        return emitOpError("expected ") << a.getSize() << " elements, got " << getElements().size();
    for (Value e : getElements())
        if (e.getType() != a.getElementType())
            return emitOpError("every element must be ") << a.getElementType();
    return success();
}

LogicalResult StructExtractOp::verify() {
    StructType s = getAggregate().getType();
    unsigned i = getIndex();
    if (i >= s.getMembers().size()) return emitOpError("member index out of range");
    if (getResult().getType() != s.getMembers()[i])
        return emitOpError("result must be member type ") << s.getMembers()[i];
    return success();
}

LogicalResult StructInsertOp::verify() {
    StructType s = getAggregate().getType();
    unsigned i = getIndex();
    if (i >= s.getMembers().size()) return emitOpError("member index out of range");
    if (getValue().getType() != s.getMembers()[i])
        return emitOpError("value must be member type ") << s.getMembers()[i];
    return success();
}

LogicalResult StructConstructOp::verify() {
    StructType s = getResult().getType();
    if (getMembers().size() != s.getMembers().size())
        return emitOpError("expected ") << s.getMembers().size() << " members, got "
                                        << getMembers().size();
    for (auto [v, t] : llvm::zip(getMembers(), s.getMembers()))
        if (v.getType() != t) return emitOpError("member type mismatch, expected ") << t;
    return success();
}

//===----------------------------------------------------------------------===//
// Textures and images
//===----------------------------------------------------------------------===//

namespace {
unsigned samplerCoordLen(SamplerKind k) { return k == SamplerKind::D2 ? 2 : 3; }

LogicalResult verifyTexCoords(Operation* op, SamplerType s, Type coords) {
    if (vecLen(coords) != samplerCoordLen(s.getKind()) || !vecElem(coords).isF32())
        return op->emitOpError("coordinates must be vector<")
               << samplerCoordLen(s.getKind()) << "xf32> for this sampler";
    return success();
}

LogicalResult verifyImageCoords(Operation* op, ImageType img, Type coords) {
    bool ok = img.getKind() == ImageKind::Buffer
                  ? coords.isInteger(32)
                  : (isa<VectorType>(coords) && vecLen(coords) == 2);
    if (!ok)
        return op->emitOpError("coordinates must be ")
               << (img.getKind() == ImageKind::Buffer ? "i32" : "vector<2xi32>")
               << " for this image";
    return success();
}
}  // namespace

LogicalResult TextureOp::verify() { return verifyTexCoords(*this, getSampler().getType(), getCoords().getType()); }
LogicalResult TextureLodOp::verify() { return verifyTexCoords(*this, getSampler().getType(), getCoords().getType()); }
LogicalResult ImageLoadOp::verify() { return verifyImageCoords(*this, getImage().getType(), getCoords().getType()); }
LogicalResult ImageStoreOp::verify() { return verifyImageCoords(*this, getImage().getType(), getCoords().getType()); }

//===----------------------------------------------------------------------===//
// GLSL builtins
//===----------------------------------------------------------------------===//

namespace {
LogicalResult verifyReduction(Operation* op, Type vec, Type result) {
    if (vecElem(vec) != result) return op->emitOpError("result must be the vector element type");
    return success();
}
// `a` is either the same type as `x` or x's scalar element type.
LogicalResult verifyBroadcast(Operation* op, Type x, Type a, StringRef what) {
    if (a == x || a == scalarOf(x)) return success();
    return op->emitOpError(what) << " must be " << x << " or its scalar " << scalarOf(x);
}
}  // namespace

LogicalResult DotOp::verify() {
    if (getLhs().getType() != getRhs().getType()) return emitOpError("operand types must match");
    return verifyReduction(*this, getLhs().getType(), getResult().getType());
}
LogicalResult DistanceOp::verify() {
    if (getLhs().getType() != getRhs().getType()) return emitOpError("operand types must match");
    return verifyReduction(*this, getLhs().getType(), getResult().getType());
}
LogicalResult LengthOp::verify() { return verifyReduction(*this, getLhs().getType(), getResult().getType()); }
LogicalResult MixOp::verify() { return verifyBroadcast(*this, getX().getType(), getA().getType(), "a"); }
LogicalResult ClampOp::verify() { return verifyBroadcast(*this, getX().getType(), getLo().getType(), "bounds"); }
LogicalResult SmoothstepOp::verify() { return verifyBroadcast(*this, getX().getType(), getEdge0().getType(), "edges"); }
