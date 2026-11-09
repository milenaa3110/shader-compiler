// ShaderToLLVM.cpp — see ShaderToLLVM.h.
//
// Structure of the pass:
//   1. pre-pass (plain OpBuilder): uniforms/SSBOs become llvm.mlir.global ops,
//      the entry function is re-created with the stage ABI signature and its
//      load_input / store_output ops are rewritten against the parameters;
//   2. dialect conversion: every remaining shader op and every value of a
//      shader type is converted; func/scf/memref carrying shader types are
//      converted structurally; everything builtin-typed is left alone for the
//      standard conversions that follow in the pipeline.

#include "ShaderToLLVM.h"
#include "ShaderDialect.h"

#include <mlir/Conversion/Passes.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Func/Transforms/FuncConversions.h>
#include <mlir/Dialect/LLVMIR/FunctionCallUtils.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SCF/Transforms/Patterns.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/Pass/PassRegistry.h>
#include <mlir/Transforms/DialectConversion.h>
#include <mlir/Transforms/Passes.h>

#include <optional>
#include <string>

using namespace mlir;
using namespace mlir::shader;

namespace {

// ─────────────────────────────────────────────────────────────────────────────
// Type conversion
// ─────────────────────────────────────────────────────────────────────────────

LLVM::LLVMStructType matrixLLVMType(MatrixType m) {
    MLIRContext* ctx = m.getContext();
    std::string name = "glsl.mat" + std::to_string(m.getCols()) + "x" + std::to_string(m.getRows());
    auto st = LLVM::LLVMStructType::getIdentified(ctx, name);
    if (!st.isInitialized()) {
        Type colTy = VectorType::get({static_cast<int64_t>(m.getRows())}, m.getElementType());
        (void)st.setBody({LLVM::LLVMArrayType::get(colTy, m.getCols())}, /*isPacked=*/false);
    }
    return st;
}

class ShaderTypeConverter : public TypeConverter {
 public:
    explicit ShaderTypeConverter(MLIRContext* ctx) {
        addConversion([](Type t) { return t; });  // builtin types stay
        addConversion([](MatrixType m) -> Type { return matrixLLVMType(m); });
        addConversion([this](ArrayType a) -> Type {
            Type e = convertType(a.getElementType());
            return e ? Type(LLVM::LLVMArrayType::get(e, a.getSize())) : Type();
        });
        addConversion([this](StructType s) -> Type {
            auto st = LLVM::LLVMStructType::getIdentified(s.getContext(), s.getName());
            if (!st.isInitialized()) {
                SmallVector<Type> members;
                for (Type m : s.getMembers()) {
                    Type c = convertType(m);
                    if (!c) return Type();
                    members.push_back(c);
                }
                (void)st.setBody(members, false);
            }
            return st;
        });
        addConversion([ctx](SamplerType) -> Type { return LLVM::LLVMPointerType::get(ctx); });
        addConversion([ctx](ImageType) -> Type { return LLVM::LLVMPointerType::get(ctx); });
        // Locals of shader type become raw pointers; builtin-typed memrefs are
        // left for finalize-memref-to-llvm.
        addConversion([ctx](MemRefType m) -> std::optional<Type> {
            if (isa<MatrixType, ArrayType, StructType, SamplerType, ImageType>(m.getElementType()))
                return Type(LLVM::LLVMPointerType::get(ctx));
            return Type(m);
        });
        auto cast = [](OpBuilder& b, Type t, ValueRange ins, Location loc) -> Value {
            return UnrealizedConversionCastOp::create(b, loc, t, ins).getResult(0);
        };
        addSourceMaterialization(cast);
        addTargetMaterialization(cast);
    }
};

bool isShaderType(Type t) {
    if (isa<MatrixType, ArrayType, StructType, SamplerType, ImageType>(t)) return true;
    if (auto m = dyn_cast<MemRefType>(t)) return isShaderType(m.getElementType());
    return false;
}

// ─────────────────────────────────────────────────────────────────────────────
// Small IR helpers shared by the patterns
// ─────────────────────────────────────────────────────────────────────────────

Value cI32(OpBuilder& b, Location loc, int64_t v) {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(v));
}
Value cF(OpBuilder& b, Location loc, Type t, double v) {
    return arith::ConstantOp::create(b, loc, b.getFloatAttr(t, v));
}
Value splat(OpBuilder& b, Location loc, Value s, Type vecTy) {
    return vector::BroadcastOp::create(b, loc, vecTy, s);
}
// A scalar or a vector constant of `t`.
Value constLike(OpBuilder& b, Location loc, Type t, double v) {
    if (auto vt = dyn_cast<VectorType>(t))
        return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vt, b.getFloatAttr(vt.getElementType(), v)));
    return cF(b, loc, t, v);
}
Value extractAt(OpBuilder& b, Location loc, Value vec, int64_t i) {
    return vector::ExtractOp::create(b, loc, vec, ArrayRef<OpFoldResult>{b.getI64IntegerAttr(i)});
}
Value insertAt(OpBuilder& b, Location loc, Value vec, Value e, int64_t i) {
    return vector::InsertOp::create(b, loc, e, vec, ArrayRef<OpFoldResult>{b.getI64IntegerAttr(i)});
}
// dot as the serial extract/fadd chain the old generator used (identical
// rounding, and nothing for the RISC-V or packet paths to learn to lower).
Value dot(OpBuilder& b, Location loc, Value x, Value y) {
    Value m = arith::MulFOp::create(b, loc, x, y);
    unsigned n = cast<VectorType>(x.getType()).getNumElements();
    Value acc = extractAt(b, loc, m, 0);
    for (unsigned i = 1; i < n; ++i) acc = arith::AddFOp::create(b, loc, acc, extractAt(b, loc, m, i));
    return acc;
}
Value broadcastTo(OpBuilder& b, Location loc, Value v, Type t) {
    if (v.getType() == t) return v;
    if (isa<VectorType>(t) && !isa<VectorType>(v.getType())) return splat(b, loc, v, t);
    return v;
}
std::optional<int64_t> constIndex(Value v) {
    if (auto c = v.getDefiningOp<arith::ConstantOp>())
        if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) return ia.getInt();
    return std::nullopt;
}
Block& entryBlockOf(Operation* op) {
    Operation* parent = op->getParentOp();
    while (parent && !isa<FunctionOpInterface>(parent)) parent = parent->getParentOp();
    return parent->getRegion(0).front();
}
// An llvm.alloca of `elemTy` placed at the top of the enclosing function.
Value entryAlloca(OpBuilder& b, Location loc, Operation* at, Type elemTy) {
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(&entryBlockOf(at));
    Value one = cI32(b, loc, 1);
    return LLVM::AllocaOp::create(b, loc, LLVM::LLVMPointerType::get(b.getContext()), elemTy, one);
}
Value colOf(OpBuilder& b, Location loc, Value mat, int64_t c) {
    return LLVM::ExtractValueOp::create(b, loc, mat, ArrayRef<int64_t>{0, c});
}
Value withCol(OpBuilder& b, Location loc, Value mat, Value col, int64_t c) {
    return LLVM::InsertValueOp::create(b, loc, mat, col, ArrayRef<int64_t>{0, c});
}
Value undefOf(OpBuilder& b, Location loc, Type t) { return LLVM::UndefOp::create(b, loc, t); }

// Read element `path` of an aggregate whose index may be dynamic: spill to an
// alloca and GEP. `elemTy` is the element's LLVM type.
Value dynamicExtract(OpBuilder& b, Location loc, Operation* at, Value agg, Type elemTy, ArrayRef<LLVM::GEPArg> path) {
    Value mem = entryAlloca(b, loc, at, agg.getType());
    LLVM::StoreOp::create(b, loc, agg, mem);
    SmallVector<LLVM::GEPArg> idx{LLVM::GEPArg(0)};
    idx.append(path.begin(), path.end());
    Value p = LLVM::GEPOp::create(b, loc, LLVM::LLVMPointerType::get(b.getContext()), agg.getType(), mem, idx,
                                  LLVM::GEPNoWrapFlags::inbounds);
    return LLVM::LoadOp::create(b, loc, elemTy, p);
}
Value dynamicInsert(OpBuilder& b, Location loc, Operation* at, Value agg, Value elem, ArrayRef<LLVM::GEPArg> path) {
    Value mem = entryAlloca(b, loc, at, agg.getType());
    LLVM::StoreOp::create(b, loc, agg, mem);
    SmallVector<LLVM::GEPArg> idx{LLVM::GEPArg(0)};
    idx.append(path.begin(), path.end());
    Value p = LLVM::GEPOp::create(b, loc, LLVM::LLVMPointerType::get(b.getContext()), agg.getType(), mem, idx,
                                  LLVM::GEPNoWrapFlags::inbounds);
    LLVM::StoreOp::create(b, loc, elem, p);
    return LLVM::LoadOp::create(b, loc, agg.getType(), mem);
}

LLVM::LLVMFuncOp runtimeFn(OpBuilder& b, Operation* at, StringRef name, ArrayRef<Type> params, Type result) {
    auto module = at->getParentOfType<ModuleOp>();
    auto fn = LLVM::lookupOrCreateFn(b, module, name, params, result);
    assert(succeeded(fn));
    return *fn;
}

// Descriptor bindings, collected from the shader.uniform ops before the
// conversion starts (the decl ops are erased during it, so a symbol lookup
// from inside a pattern is not reliable).
using BindingMap = llvm::StringMap<int32_t>;

// The binding slot of the uniform a sampler/image value was loaded from.
int32_t bindingOf(Value samplerLike, const BindingMap& bindings) {
    Value v = samplerLike;
    while (auto c = v.getDefiningOp<UnrealizedConversionCastOp>()) v = c.getOperand(0);
    auto ld = v.getDefiningOp<LoadUniformOp>();
    if (!ld) return 0;
    auto it = bindings.find(ld.getName());
    return it == bindings.end() ? 0 : it->second;
}

template <typename Op>
struct ResourcePattern : OpConversionPattern<Op> {
    ResourcePattern(const TypeConverter& tc, MLIRContext* ctx, const BindingMap& b)
        : OpConversionPattern<Op>(tc, ctx), bindings(b) {}
    const BindingMap& bindings;
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: declarations, resources, control
// ─────────────────────────────────────────────────────────────────────────────

template <typename Op>
struct EraseOp : OpConversionPattern<Op> {
    using OpConversionPattern<Op>::OpConversionPattern;
    LogicalResult matchAndRewrite(Op op, typename Op::Adaptor, ConversionPatternRewriter& r) const override {
        r.eraseOp(op);
        return success();
    }
};

struct LoadUniformLowering : OpConversionPattern<LoadUniformOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(LoadUniformOp op, OpAdaptor, ConversionPatternRewriter& r) const override {
        Type t = getTypeConverter()->convertType(op.getType());
        auto module = op->getParentOfType<ModuleOp>();
        auto g = module.lookupSymbol<LLVM::GlobalOp>(op.getName());
        if (!g) return r.notifyMatchFailure(op, "no global for uniform");
        Value p = LLVM::AddressOfOp::create(r, op.getLoc(), g);
        r.replaceOp(op, LLVM::LoadOp::create(r, op.getLoc(), t, p));
        return success();
    }
};

struct SsboLoadLowering : OpConversionPattern<SsboLoadOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(SsboLoadOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Type t = getTypeConverter()->convertType(op.getType());
        auto g = op->getParentOfType<ModuleOp>().lookupSymbol<LLVM::GlobalOp>(op.getName());
        if (!g) return r.notifyMatchFailure(op, "no global for buffer");
        auto ptrTy = LLVM::LLVMPointerType::get(getContext());
        Value base = LLVM::LoadOp::create(r, loc, ptrTy, LLVM::AddressOfOp::create(r, loc, g), 0, false, false,
                                          /*isInvariant=*/true);
        Value p = LLVM::GEPOp::create(r, loc, ptrTy, t, base, ArrayRef<LLVM::GEPArg>{a.getIndex()},
                                      LLVM::GEPNoWrapFlags::inbounds);
        r.replaceOp(op, LLVM::LoadOp::create(r, loc, t, p));
        return success();
    }
};

struct SsboStoreLowering : OpConversionPattern<SsboStoreOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(SsboStoreOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Type t = a.getValue().getType();
        auto g = op->getParentOfType<ModuleOp>().lookupSymbol<LLVM::GlobalOp>(op.getName());
        if (!g) return r.notifyMatchFailure(op, "no global for buffer");
        auto ptrTy = LLVM::LLVMPointerType::get(getContext());
        Value base = LLVM::LoadOp::create(r, loc, ptrTy, LLVM::AddressOfOp::create(r, loc, g), 0, false, false, true);
        Value p = LLVM::GEPOp::create(r, loc, ptrTy, t, base, ArrayRef<LLVM::GEPArg>{a.getIndex()},
                                      LLVM::GEPNoWrapFlags::inbounds);
        LLVM::StoreOp::create(r, loc, a.getValue(), p);
        r.eraseOp(op);
        return success();
    }
};

// Every discard of a fragment entry point is rewritten into a store of the
// live flag by lowerEntryPoint; one left over is outside a fragment shader.
// (It used to become a call to __frag_discard, which no runtime defines.)
struct DiscardLowering : OpConversionPattern<DiscardOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(DiscardOp op, OpAdaptor, ConversionPatternRewriter&) const override {
        return op.emitError("discard outside a fragment shader entry point");
    }
};

struct BarrierLowering : OpConversionPattern<BarrierOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(BarrierOp op, OpAdaptor, ConversionPatternRewriter& r) const override {
        std::string name = "__" + op.getKind().str();
        auto fn = runtimeFn(r, op, name, {}, LLVM::LLVMVoidType::get(getContext()));
        LLVM::CallOp::create(r, op.getLoc(), fn, ValueRange{});
        r.eraseOp(op);
        return success();
    }
};

// texture(): vec2 → __tex2d_sample(ptr, slot, u, v, out); vec3 → by sampler kind.
struct TextureLowering : ResourcePattern<TextureOp> {
    using ResourcePattern<TextureOp>::ResourcePattern;
    LogicalResult matchAndRewrite(TextureOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        auto ptrTy = LLVM::LLVMPointerType::get(getContext());
        Type f32 = r.getF32Type(), i32 = r.getI32Type();
        Type vec4 = VectorType::get({4}, f32);
        Value out = entryAlloca(r, loc, op, vec4);
        Value slot = cI32(r, loc, bindingOf(op.getSampler(), bindings));
        Value uv = a.getCoords();
        SamplerKind k = op.getSampler().getType().getKind();
        SmallVector<Value> args{a.getSampler(), slot, extractAt(r, loc, uv, 0), extractAt(r, loc, uv, 1)};
        SmallVector<Type> params{ptrTy, i32, f32, f32};
        const char* name = "__tex2d_sample";
        if (k != SamplerKind::D2) {
            args.push_back(extractAt(r, loc, uv, 2));
            params.push_back(f32);
            name = k == SamplerKind::D3 ? "__tex3d_sample" : k == SamplerKind::Cube ? "__texcube_sample" : "__tex2darray_sample";
        }
        args.push_back(out);
        params.push_back(ptrTy);
        LLVM::CallOp::create(r, loc, runtimeFn(r, op, name, params, LLVM::LLVMVoidType::get(getContext())), args);
        r.replaceOp(op, LLVM::LoadOp::create(r, loc, vec4, out));
        return success();
    }
};

struct TextureLodLowering : ResourcePattern<TextureLodOp> {
    using ResourcePattern<TextureLodOp>::ResourcePattern;
    LogicalResult matchAndRewrite(TextureLodOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        auto ptrTy = LLVM::LLVMPointerType::get(getContext());
        Type f32 = r.getF32Type(), i32 = r.getI32Type();
        Type vec4 = VectorType::get({4}, f32);
        Value out = entryAlloca(r, loc, op, vec4);
        Value slot = cI32(r, loc, bindingOf(op.getSampler(), bindings));
        Value uv = a.getCoords();
        SamplerKind k = op.getSampler().getType().getKind();
        SmallVector<Value> args{a.getSampler(), slot, extractAt(r, loc, uv, 0), extractAt(r, loc, uv, 1)};
        SmallVector<Type> params{ptrTy, i32, f32, f32};
        const char* name = "__tex2d_sample_lod";
        if (k != SamplerKind::D2) {
            args.push_back(extractAt(r, loc, uv, 2));
            params.push_back(f32);
            name = k == SamplerKind::D3 ? "__tex3d_sample_lod" : k == SamplerKind::Cube ? "__texcube_sample_lod" : "__tex2darray_sample_lod";
        }
        args.push_back(a.getLod());
        params.push_back(f32);
        args.push_back(out);
        params.push_back(ptrTy);
        LLVM::CallOp::create(r, loc, runtimeFn(r, op, name, params, LLVM::LLVMVoidType::get(getContext())), args);
        r.replaceOp(op, LLVM::LoadOp::create(r, loc, vec4, out));
        return success();
    }
};

struct ImageLoadLowering : ResourcePattern<ImageLoadOp> {
    using ResourcePattern<ImageLoadOp>::ResourcePattern;
    LogicalResult matchAndRewrite(ImageLoadOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        auto ptrTy = LLVM::LLVMPointerType::get(getContext());
        Type i32 = r.getI32Type();
        Type vec4 = VectorType::get({4}, r.getF32Type());
        Value out = entryAlloca(r, loc, op, vec4);
        Value slot = cI32(r, loc, bindingOf(op.getImage(), bindings));
        const bool buffer = op.getImage().getType().getKind() == ImageKind::Buffer;
        SmallVector<Value> args{a.getImage(), slot};
        SmallVector<Type> params{ptrTy, i32};
        if (buffer) { args.push_back(a.getCoords()); params.push_back(i32); }
        else {
            args.push_back(extractAt(r, loc, a.getCoords(), 0)); args.push_back(extractAt(r, loc, a.getCoords(), 1));
            params.push_back(i32); params.push_back(i32);
        }
        args.push_back(out); params.push_back(ptrTy);
        LLVM::CallOp::create(r, loc, runtimeFn(r, op, buffer ? "__imagebuffer_load" : "__image2d_load", params,
                                               LLVM::LLVMVoidType::get(getContext())), args);
        r.replaceOp(op, LLVM::LoadOp::create(r, loc, vec4, out));
        return success();
    }
};

struct ImageStoreLowering : ResourcePattern<ImageStoreOp> {
    using ResourcePattern<ImageStoreOp>::ResourcePattern;
    LogicalResult matchAndRewrite(ImageStoreOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        auto ptrTy = LLVM::LLVMPointerType::get(getContext());
        Type i32 = r.getI32Type();
        Type vec4 = VectorType::get({4}, r.getF32Type());
        Value val = entryAlloca(r, loc, op, vec4);
        LLVM::StoreOp::create(r, loc, a.getValue(), val);
        Value slot = cI32(r, loc, bindingOf(op.getImage(), bindings));
        const bool buffer = op.getImage().getType().getKind() == ImageKind::Buffer;
        SmallVector<Value> args{a.getImage(), slot};
        SmallVector<Type> params{ptrTy, i32};
        if (buffer) { args.push_back(a.getCoords()); params.push_back(i32); }
        else {
            args.push_back(extractAt(r, loc, a.getCoords(), 0)); args.push_back(extractAt(r, loc, a.getCoords(), 1));
            params.push_back(i32); params.push_back(i32);
        }
        args.push_back(val); params.push_back(ptrTy);
        LLVM::CallOp::create(r, loc, runtimeFn(r, op, buffer ? "__imagebuffer_store" : "__image2d_store", params,
                                               LLVM::LLVMVoidType::get(getContext())), args);
        r.eraseOp(op);
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: locals of shader type (memref<!shader.*> → llvm.ptr)
// ─────────────────────────────────────────────────────────────────────────────

struct AllocaLowering : OpConversionPattern<memref::AllocaOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(memref::AllocaOp op, OpAdaptor, ConversionPatternRewriter& r) const override {
        if (!isShaderType(op.getType())) return failure();
        Type elem = getTypeConverter()->convertType(op.getType().getElementType());
        Value one = cI32(r, op.getLoc(), 1);
        r.replaceOp(op, LLVM::AllocaOp::create(r, op.getLoc(), LLVM::LLVMPointerType::get(getContext()), elem, one));
        return success();
    }
};
struct LoadLowering : OpConversionPattern<memref::LoadOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(memref::LoadOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        if (!isShaderType(op.getMemRefType())) return failure();
        Type elem = getTypeConverter()->convertType(op.getMemRefType().getElementType());
        r.replaceOp(op, LLVM::LoadOp::create(r, op.getLoc(), elem, a.getMemref()));
        return success();
    }
};
struct StoreLowering : OpConversionPattern<memref::StoreOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(memref::StoreOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        if (!isShaderType(op.getMemRefType())) return failure();
        LLVM::StoreOp::create(r, op.getLoc(), a.getValue(), a.getMemref());
        r.eraseOp(op);
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: matrices
// ─────────────────────────────────────────────────────────────────────────────

// M(CxR) * v(C) = Σ_c col_c * splat(v[c])
Value matTimesVec(OpBuilder& b, Location loc, Value m, MatrixType mt, Value v) {
    Type colTy = VectorType::get({static_cast<int64_t>(mt.getRows())}, mt.getElementType());
    Value acc;
    for (unsigned c = 0; c < mt.getCols(); ++c) {
        Value term = arith::MulFOp::create(b, loc, colOf(b, loc, m, c), splat(b, loc, extractAt(b, loc, v, c), colTy));
        acc = acc ? Value(arith::AddFOp::create(b, loc, acc, term)) : term;
    }
    return acc;
}

struct MatTimesVecLowering : OpConversionPattern<MatTimesVecOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatTimesVecOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, matTimesVec(r, op.getLoc(), a.getMatrix(), op.getMatrix().getType(), a.getVector()));
        return success();
    }
};

struct VecTimesMatLowering : OpConversionPattern<VecTimesMatOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(VecTimesMatOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getMatrix().getType();
        SmallVector<Value> comps;
        for (unsigned c = 0; c < mt.getCols(); ++c) comps.push_back(dot(r, loc, a.getVector(), colOf(r, loc, a.getMatrix(), c)));
        r.replaceOp(op, vector::FromElementsOp::create(r, loc, cast<VectorType>(op.getType()), comps));
        return success();
    }
};

struct MatTimesMatLowering : OpConversionPattern<MatTimesMatOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatTimesMatOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType lt = op.getLhs().getType(), rt = op.getRhs().getType();
        Type resTy = getTypeConverter()->convertType(op.getType());
        Value res = undefOf(r, loc, resTy);
        for (unsigned k = 0; k < rt.getCols(); ++k)
            res = withCol(r, loc, res, matTimesVec(r, loc, a.getLhs(), lt, colOf(r, loc, a.getRhs(), k)), k);
        r.replaceOp(op, res);
        return success();
    }
};

enum class EW { Add, Sub, Mul, Div };
template <typename Op, EW kind>
struct MatElementwiseLowering : OpConversionPattern<Op> {
    using OpConversionPattern<Op>::OpConversionPattern;
    LogicalResult matchAndRewrite(Op op, typename Op::Adaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getType();
        Type colTy = VectorType::get({static_cast<int64_t>(mt.getRows())}, mt.getElementType());
        const bool lm = isa<MatrixType>(op.getLhs().getType()), rm = isa<MatrixType>(op.getRhs().getType());
        Value ls = lm ? Value() : splat(r, loc, a.getLhs(), colTy);
        Value rs = rm ? Value() : splat(r, loc, a.getRhs(), colTy);
        Value res = undefOf(r, loc, this->getTypeConverter()->convertType(mt));
        for (unsigned c = 0; c < mt.getCols(); ++c) {
            Value x = lm ? colOf(r, loc, a.getLhs(), c) : ls;
            Value y = rm ? colOf(r, loc, a.getRhs(), c) : rs;
            Value v;
            switch (kind) {
                case EW::Add: v = arith::AddFOp::create(r, loc, x, y); break;
                case EW::Sub: v = arith::SubFOp::create(r, loc, x, y); break;
                case EW::Mul: v = arith::MulFOp::create(r, loc, x, y); break;
                case EW::Div: v = arith::DivFOp::create(r, loc, x, y); break;
            }
            res = withCol(r, loc, res, v, c);
        }
        r.replaceOp(op, res);
        return success();
    }
};

struct MatNegLowering : OpConversionPattern<MatNegOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatNegOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getType();
        Value res = undefOf(r, loc, getTypeConverter()->convertType(mt));
        for (unsigned c = 0; c < mt.getCols(); ++c)
            res = withCol(r, loc, res, arith::NegFOp::create(r, loc, colOf(r, loc, a.getMatrix(), c)), c);
        r.replaceOp(op, res);
        return success();
    }
};

struct MatTransposeLowering : OpConversionPattern<MatTransposeOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatTransposeOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType in = op.getMatrix().getType(), out = op.getType();
        Type outColTy = VectorType::get({static_cast<int64_t>(out.getRows())}, out.getElementType());
        Value res = undefOf(r, loc, getTypeConverter()->convertType(out));
        SmallVector<Value> inCols;
        for (unsigned c = 0; c < in.getCols(); ++c) inCols.push_back(colOf(r, loc, a.getMatrix(), c));
        for (unsigned rr = 0; rr < in.getRows(); ++rr) {
            Value col = undefOf(r, loc, outColTy);
            // Start from a poison vector: insert every lane, like the old code did.
            col = ub::PoisonOp::create(r, loc, outColTy);
            for (unsigned c = 0; c < in.getCols(); ++c) col = insertAt(r, loc, col, extractAt(r, loc, inCols[c], rr), c);
            res = withCol(r, loc, res, col, rr);
        }
        r.replaceOp(op, res);
        return success();
    }
};

// m[row][col] grid of a square matrix (math indexing).
std::vector<std::vector<Value>> grid(OpBuilder& b, Location loc, Value m, unsigned n) {
    std::vector<std::vector<Value>> g(n, std::vector<Value>(n));
    for (unsigned c = 0; c < n; ++c) {
        Value col = colOf(b, loc, m, c);
        for (unsigned rr = 0; rr < n; ++rr) g[rr][c] = extractAt(b, loc, col, rr);
    }
    return g;
}
Value detGrid(OpBuilder& b, Location loc, const std::vector<std::vector<Value>>& m) {
    unsigned n = m.size();
    if (n == 1) return m[0][0];
    if (n == 2)
        return arith::SubFOp::create(b, loc, arith::MulFOp::create(b, loc, m[0][0], m[1][1]),
                                     arith::MulFOp::create(b, loc, m[0][1], m[1][0]));
    Value acc;
    for (unsigned j = 0; j < n; ++j) {
        std::vector<std::vector<Value>> sub(n - 1, std::vector<Value>(n - 1));
        for (unsigned i = 1; i < n; ++i) {
            unsigned cc = 0;
            for (unsigned k = 0; k < n; ++k) if (k != j) sub[i - 1][cc++] = m[i][k];
        }
        Value term = arith::MulFOp::create(b, loc, m[0][j], detGrid(b, loc, sub));
        if (j & 1) acc = acc ? Value(arith::SubFOp::create(b, loc, acc, term)) : Value(arith::NegFOp::create(b, loc, term));
        else acc = acc ? Value(arith::AddFOp::create(b, loc, acc, term)) : term;
    }
    return acc;
}

struct MatDeterminantLowering : OpConversionPattern<MatDeterminantOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatDeterminantOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        unsigned n = op.getMatrix().getType().getCols();
        r.replaceOp(op, detGrid(r, op.getLoc(), grid(r, op.getLoc(), a.getMatrix(), n)));
        return success();
    }
};

struct MatInverseLowering : OpConversionPattern<MatInverseOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatInverseOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getType();
        unsigned n = mt.getCols();
        auto m = grid(r, loc, a.getMatrix(), n);
        Value det = detGrid(r, loc, m);
        Type f = mt.getElementType();
        Value invDet = arith::DivFOp::create(r, loc, cF(r, loc, f, 1.0), det);
        Type colTy = VectorType::get({static_cast<int64_t>(n)}, f);
        Value res = undefOf(r, loc, getTypeConverter()->convertType(mt));
        for (unsigned c = 0; c < n; ++c) {
            Value col = ub::PoisonOp::create(r, loc, colTy);
            for (unsigned rr = 0; rr < n; ++rr) {
                std::vector<std::vector<Value>> sub(n - 1, std::vector<Value>(n - 1));
                unsigned ri = 0;
                for (unsigned i = 0; i < n; ++i) {
                    if (i == c) continue;
                    unsigned rj = 0;
                    for (unsigned j = 0; j < n; ++j) if (j != rr) sub[ri][rj++] = m[i][j];
                    ri++;
                }
                Value cof = detGrid(r, loc, sub);
                if ((c + rr) & 1) cof = arith::NegFOp::create(r, loc, cof);
                col = insertAt(r, loc, col, arith::MulFOp::create(r, loc, cof, invDet), rr);
            }
            res = withCol(r, loc, res, col, c);
        }
        r.replaceOp(op, res);
        return success();
    }
};

struct MatOuterProductLowering : OpConversionPattern<MatOuterProductOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatOuterProductOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getType();
        Value res = undefOf(r, loc, getTypeConverter()->convertType(mt));
        Type colTy = a.getColumn().getType();
        for (unsigned c = 0; c < mt.getCols(); ++c)
            res = withCol(r, loc, res, arith::MulFOp::create(r, loc, a.getColumn(), splat(r, loc, extractAt(r, loc, a.getRow(), c), colTy)), c);
        r.replaceOp(op, res);
        return success();
    }
};

struct MatColumnLowering : OpConversionPattern<MatColumnOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatColumnOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        if (auto ci = constIndex(op.getIndex())) { r.replaceOp(op, colOf(r, loc, a.getMatrix(), *ci)); return success(); }
        r.replaceOp(op, dynamicExtract(r, loc, op, a.getMatrix(), op.getType(), {LLVM::GEPArg(0), LLVM::GEPArg(a.getIndex())}));
        return success();
    }
};

struct MatInsertColumnLowering : OpConversionPattern<MatInsertColumnOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatInsertColumnOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        if (auto ci = constIndex(op.getIndex())) { r.replaceOp(op, withCol(r, loc, a.getMatrix(), a.getColumn(), *ci)); return success(); }
        r.replaceOp(op, dynamicInsert(r, loc, op, a.getMatrix(), a.getColumn(), {LLVM::GEPArg(0), LLVM::GEPArg(a.getIndex())}));
        return success();
    }
};

struct MatConstructLowering : OpConversionPattern<MatConstructOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatConstructOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value res = undefOf(r, loc, getTypeConverter()->convertType(op.getType()));
        for (auto [c, col] : llvm::enumerate(a.getColumns())) res = withCol(r, loc, res, col, c);
        r.replaceOp(op, res);
        return success();
    }
};

struct MatSplatLowering : OpConversionPattern<MatSplatOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatSplatOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getType();
        Type colTy = VectorType::get({static_cast<int64_t>(mt.getRows())}, mt.getElementType());
        Value res = LLVM::ZeroOp::create(r, loc, getTypeConverter()->convertType(mt));
        Value s = a.getScalar();
        if (s.getType() != mt.getElementType()) s = arith::TruncFOp::create(r, loc, mt.getElementType(), s);
        unsigned diag = std::min(mt.getCols(), mt.getRows());
        for (unsigned i = 0; i < diag; ++i)
            res = withCol(r, loc, res, insertAt(r, loc, constLike(r, loc, colTy, 0.0), s, i), i);
        r.replaceOp(op, res);
        return success();
    }
};

struct MatConvertLowering : OpConversionPattern<MatConvertOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatConvertOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType in = op.getMatrix().getType(), out = op.getType();
        Type colTy = VectorType::get({static_cast<int64_t>(out.getRows())}, out.getElementType());
        Value res = LLVM::ZeroOp::create(r, loc, getTypeConverter()->convertType(out));
        Value one = cF(r, loc, out.getElementType(), 1.0);
        for (unsigned c = 0; c < out.getCols(); ++c) {
            Value col = constLike(r, loc, colTy, 0.0);
            Value src = c < in.getCols() ? colOf(r, loc, a.getMatrix(), c) : Value();
            for (unsigned rr = 0; rr < out.getRows(); ++rr) {
                if (src && rr < in.getRows()) col = insertAt(r, loc, col, extractAt(r, loc, src, rr), rr);
                else if (c == rr) col = insertAt(r, loc, col, one, rr);
            }
            res = withCol(r, loc, res, col, c);
        }
        r.replaceOp(op, res);
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: arrays and structs
// ─────────────────────────────────────────────────────────────────────────────

struct ArrayExtractLowering : OpConversionPattern<ArrayExtractOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ArrayExtractOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Type elem = getTypeConverter()->convertType(op.getType());
        if (auto ci = constIndex(op.getIndex())) {
            r.replaceOp(op, LLVM::ExtractValueOp::create(r, loc, a.getArray(), ArrayRef<int64_t>{*ci}));
            return success();
        }
        r.replaceOp(op, dynamicExtract(r, loc, op, a.getArray(), elem, {LLVM::GEPArg(a.getIndex())}));
        return success();
    }
};

struct ArrayInsertLowering : OpConversionPattern<ArrayInsertOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ArrayInsertOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        if (auto ci = constIndex(op.getIndex())) {
            r.replaceOp(op, LLVM::InsertValueOp::create(r, loc, a.getArray(), a.getValue(), ArrayRef<int64_t>{*ci}));
            return success();
        }
        r.replaceOp(op, dynamicInsert(r, loc, op, a.getArray(), a.getValue(), {LLVM::GEPArg(a.getIndex())}));
        return success();
    }
};

struct ArrayConstructLowering : OpConversionPattern<ArrayConstructOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ArrayConstructOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value res = undefOf(r, loc, getTypeConverter()->convertType(op.getType()));
        for (auto [i, e] : llvm::enumerate(a.getElements()))
            res = LLVM::InsertValueOp::create(r, loc, res, e, ArrayRef<int64_t>{static_cast<int64_t>(i)});
        r.replaceOp(op, res);
        return success();
    }
};

struct StructExtractLowering : OpConversionPattern<StructExtractOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(StructExtractOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, LLVM::ExtractValueOp::create(r, op.getLoc(), a.getAggregate(), ArrayRef<int64_t>{op.getIndex()}));
        return success();
    }
};

struct StructInsertLowering : OpConversionPattern<StructInsertOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(StructInsertOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, LLVM::InsertValueOp::create(r, op.getLoc(), a.getAggregate(), a.getValue(), ArrayRef<int64_t>{op.getIndex()}));
        return success();
    }
};

struct StructConstructLowering : OpConversionPattern<StructConstructOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(StructConstructOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value res = undefOf(r, loc, getTypeConverter()->convertType(op.getType()));
        for (auto [i, m] : llvm::enumerate(a.getMembers()))
            res = LLVM::InsertValueOp::create(r, loc, res, m, ArrayRef<int64_t>{static_cast<int64_t>(i)});
        r.replaceOp(op, res);
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: GLSL builtins (same formulas as codegen_state.cpp)
// ─────────────────────────────────────────────────────────────────────────────

struct FractLowering : OpConversionPattern<FractOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(FractOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Value x = a.getOperand();
        r.replaceOp(op, arith::SubFOp::create(r, op.getLoc(), x, math::FloorOp::create(r, op.getLoc(), x)));
        return success();
    }
};
struct SignLowering : OpConversionPattern<SignOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(SignOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value x = a.getOperand();
        Type t = x.getType();
        Value pos = constLike(r, loc, t, 1.0), neg = constLike(r, loc, t, -1.0), zer = constLike(r, loc, t, 0.0);
        Value gt = arith::CmpFOp::create(r, loc, arith::CmpFPredicate::OGT, x, zer);
        Value lt = arith::CmpFOp::create(r, loc, arith::CmpFPredicate::OLT, x, zer);
        Value s = arith::SelectOp::create(r, loc, gt, pos, zer);
        r.replaceOp(op, arith::SelectOp::create(r, loc, lt, neg, s));
        return success();
    }
};
struct NormalizeLowering : OpConversionPattern<NormalizeOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(NormalizeOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value v = a.getOperand();
        if (!isa<VectorType>(v.getType())) {  // normalize(scalar) = sign-ish; keep old behaviour: v / max(|v|, eps)
            Value len = math::AbsFOp::create(r, loc, v);
            Value d = arith::MaxNumFOp::create(r, loc, len, cF(r, loc, v.getType(), 1e-8));
            r.replaceOp(op, arith::DivFOp::create(r, loc, v, d));
            return success();
        }
        Type et = cast<VectorType>(v.getType()).getElementType();
        Value len = math::SqrtOp::create(r, loc, dot(r, loc, v, v));
        Value d = arith::MaxNumFOp::create(r, loc, len, cF(r, loc, et, 1e-8));
        r.replaceOp(op, arith::DivFOp::create(r, loc, v, splat(r, loc, d, v.getType())));
        return success();
    }
};
struct ModLowering : OpConversionPattern<ModOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ModOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value x = a.getLhs(), y = a.getRhs();
        Value fl = math::FloorOp::create(r, loc, arith::DivFOp::create(r, loc, x, y));
        r.replaceOp(op, arith::SubFOp::create(r, loc, x, arith::MulFOp::create(r, loc, y, fl)));
        return success();
    }
};
struct StepLowering : OpConversionPattern<StepOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(StepOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value edge = a.getLhs(), x = a.getRhs();
        Value lt = arith::CmpFOp::create(r, loc, arith::CmpFPredicate::OLT, x, edge);
        r.replaceOp(op, arith::SelectOp::create(r, loc, lt, constLike(r, loc, x.getType(), 0.0), constLike(r, loc, x.getType(), 1.0)));
        return success();
    }
};
struct SmoothstepLowering : OpConversionPattern<SmoothstepOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(SmoothstepOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value x = a.getX();
        Type t = x.getType();
        Value e0 = broadcastTo(r, loc, a.getEdge0(), t), e1 = broadcastTo(r, loc, a.getEdge1(), t);
        Value tt = arith::DivFOp::create(r, loc, arith::SubFOp::create(r, loc, x, e0), arith::SubFOp::create(r, loc, e1, e0));
        tt = arith::MinNumFOp::create(r, loc, arith::MaxNumFOp::create(r, loc, tt, constLike(r, loc, t, 0.0)), constLike(r, loc, t, 1.0));
        Value poly = arith::SubFOp::create(r, loc, constLike(r, loc, t, 3.0), arith::MulFOp::create(r, loc, constLike(r, loc, t, 2.0), tt));
        r.replaceOp(op, arith::MulFOp::create(r, loc, arith::MulFOp::create(r, loc, tt, tt), poly));
        return success();
    }
};
struct ReflectLowering : OpConversionPattern<ReflectOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ReflectOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value I = a.getLhs(), N = a.getRhs();
        if (!isa<VectorType>(I.getType())) {  // scalar: I - 2*N*I*N
            Value d = arith::MulFOp::create(r, loc, N, I);
            Value s = arith::MulFOp::create(r, loc, cF(r, loc, I.getType(), 2.0), d);
            r.replaceOp(op, arith::SubFOp::create(r, loc, I, arith::MulFOp::create(r, loc, s, N)));
            return success();
        }
        Value d = dot(r, loc, N, I);
        Value s = arith::MulFOp::create(r, loc, cF(r, loc, d.getType(), 2.0), d);
        r.replaceOp(op, arith::SubFOp::create(r, loc, I, arith::MulFOp::create(r, loc, splat(r, loc, s, I.getType()), N)));
        return success();
    }
};
struct RefractLowering : OpConversionPattern<RefractOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(RefractOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value I = a.getIncident(), N = a.getNormal(), eta = a.getEta();
        Type t = I.getType();
        Type st = isa<VectorType>(t) ? cast<VectorType>(t).getElementType() : t;
        if (eta.getType() != st) eta = arith::TruncFOp::create(r, loc, st, eta);
        Value d = isa<VectorType>(t) ? dot(r, loc, N, I) : Value(arith::MulFOp::create(r, loc, N, I));
        Value one = cF(r, loc, st, 1.0);
        Value k = arith::SubFOp::create(r, loc, one, arith::MulFOp::create(r, loc, arith::MulFOp::create(r, loc, eta, eta),
                                                   arith::SubFOp::create(r, loc, one, arith::MulFOp::create(r, loc, d, d))));
        Value coef = arith::AddFOp::create(r, loc, arith::MulFOp::create(r, loc, eta, d), math::SqrtOp::create(r, loc, k));
        Value res = arith::SubFOp::create(r, loc, arith::MulFOp::create(r, loc, broadcastTo(r, loc, eta, t), I),
                                          arith::MulFOp::create(r, loc, broadcastTo(r, loc, coef, t), N));
        Value neg = arith::CmpFOp::create(r, loc, arith::CmpFPredicate::OLT, k, cF(r, loc, st, 0.0));
        r.replaceOp(op, arith::SelectOp::create(r, loc, neg, constLike(r, loc, t, 0.0), res));
        return success();
    }
};
struct FaceForwardLowering : OpConversionPattern<FaceForwardOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(FaceForwardOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value N = a.getN(), I = a.getI(), Nref = a.getNref();
        Value d = isa<VectorType>(N.getType()) ? dot(r, loc, Nref, I) : Value(arith::MulFOp::create(r, loc, Nref, I));
        Value c = arith::CmpFOp::create(r, loc, arith::CmpFPredicate::OLT, d, cF(r, loc, d.getType(), 0.0));
        r.replaceOp(op, arith::SelectOp::create(r, loc, c, N, arith::NegFOp::create(r, loc, N)));
        return success();
    }
};
struct CrossLowering : OpConversionPattern<CrossOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(CrossOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value x = a.getLhs(), y = a.getRhs();
        auto e = [&](Value v, int i) { return extractAt(r, loc, v, i); };
        Value cx = arith::SubFOp::create(r, loc, arith::MulFOp::create(r, loc, e(x, 1), e(y, 2)), arith::MulFOp::create(r, loc, e(x, 2), e(y, 1)));
        Value cy = arith::SubFOp::create(r, loc, arith::MulFOp::create(r, loc, e(x, 2), e(y, 0)), arith::MulFOp::create(r, loc, e(x, 0), e(y, 2)));
        Value cz = arith::SubFOp::create(r, loc, arith::MulFOp::create(r, loc, e(x, 0), e(y, 1)), arith::MulFOp::create(r, loc, e(x, 1), e(y, 0)));
        r.replaceOp(op, vector::FromElementsOp::create(r, loc, cast<VectorType>(x.getType()), ValueRange{cx, cy, cz}));
        return success();
    }
};
struct DotLowering : OpConversionPattern<DotOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(DotOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, dot(r, op.getLoc(), a.getLhs(), a.getRhs()));
        return success();
    }
};
struct LengthLowering : OpConversionPattern<LengthOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(LengthOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, math::SqrtOp::create(r, op.getLoc(), dot(r, op.getLoc(), a.getLhs(), a.getLhs())));
        return success();
    }
};
struct DistanceLowering : OpConversionPattern<DistanceOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(DistanceOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Value d = arith::SubFOp::create(r, op.getLoc(), a.getLhs(), a.getRhs());
        r.replaceOp(op, math::SqrtOp::create(r, op.getLoc(), dot(r, op.getLoc(), d, d)));
        return success();
    }
};
struct MixLowering : OpConversionPattern<MixOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MixOp op, OpAdaptor adaptor, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value x = adaptor.getX(), y = adaptor.getY();
        Type t = x.getType();
        Value a = broadcastTo(r, loc, adaptor.getA(), t);
        Value oneMinus = arith::SubFOp::create(r, loc, constLike(r, loc, t, 1.0), a);
        r.replaceOp(op, arith::AddFOp::create(r, loc, arith::MulFOp::create(r, loc, x, oneMinus), arith::MulFOp::create(r, loc, y, a)));
        return success();
    }
};
struct ClampLowering : OpConversionPattern<ClampOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ClampOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value x = a.getX();
        Value lo = broadcastTo(r, loc, a.getLo(), x.getType()), hi = broadcastTo(r, loc, a.getHi(), x.getType());
        r.replaceOp(op, arith::MaxNumFOp::create(r, loc, lo, arith::MinNumFOp::create(r, loc, x, hi)));
        return success();
    }
};

// Any op with shader-typed operands/results and no regions (arith.select on a
// struct, …): same op, converted types.
struct GenericTypeLowering : ConversionPattern {
    GenericTypeLowering(const TypeConverter& tc, MLIRContext* ctx)
        : ConversionPattern(tc, MatchAnyOpTypeTag(), /*benefit=*/0, ctx) {}
    LogicalResult matchAndRewrite(Operation* op, ArrayRef<Value> operands, ConversionPatternRewriter& r) const override {
        if (op->getNumRegions() != 0 || isa<ShaderDialect>(op->getDialect())) return failure();
        SmallVector<Type> results;
        if (failed(getTypeConverter()->convertTypes(op->getResultTypes(), results))) return failure();
        OperationState st(op->getLoc(), op->getName());
        st.addOperands(operands);
        st.addTypes(results);
        st.addAttributes(op->getAttrs());
        Operation* n = r.create(st);
        r.replaceOp(op, n->getResults());
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Pre-pass: globals and the entry-point ABI
// ─────────────────────────────────────────────────────────────────────────────

struct IoVar { std::string name; Type llvmTy; Type shaderTy; std::optional<Builtin> builtin; };

// Name of the trailing FS_Output member that carries the live flag, and of
// the global marking a module whose FS_Output has it (read by the trampoline
// in emit_trampolines.h and by pipeline_runtime.cpp).
constexpr llvm::StringLiteral kLiveField = "__live";
constexpr llvm::StringLiteral kHasDiscardGlobal = "fs_has_discard";

LogicalResult lowerGlobals(ModuleOp module, ShaderTypeConverter& tc) {
    OpBuilder b(module.getContext());
    Location loc = module.getLoc();
    for (Operation& op : llvm::make_early_inc_range(module.getBody()->getOperations())) {
        if (auto u = dyn_cast<UniformOp>(&op)) {
            Type t = tc.convertType(u.getType());
            if (!t) return u.emitError("cannot lower uniform type");
            b.setInsertionPoint(u);
            // Uniform arrays are external definitions (as before); everything
            // else is weak_odr so VS+FS modules link without clashes. Not
            // linkonce_odr: llvm-link only pulls in a linkonce definition that
            // something references, so a uniform a shader declares but does
            // not use (mesh_fs's uTime, kept for the push-constant layout)
            // vanished from the linked module while the host still referenced
            // it (`extern "C" float uTime`) — an undefined symbol at link time.
            auto linkage = isa<ArrayType>(u.getType()) ? LLVM::Linkage::External : LLVM::Linkage::WeakODR;
            auto g = LLVM::GlobalOp::create(b, loc, t, /*isConstant=*/false, linkage, u.getSymName(), Attribute());
            Block* init = b.createBlock(&g.getInitializerRegion());
            b.setInsertionPointToStart(init);
            LLVM::ReturnOp::create(b, loc, ValueRange{LLVM::ZeroOp::create(b, loc, t)});
        } else if (auto s = dyn_cast<StorageBufferOp>(&op)) {
            b.setInsertionPoint(s);
            LLVM::GlobalOp::create(b, loc, LLVM::LLVMPointerType::get(module.getContext()), false,
                                   LLVM::Linkage::External, s.getSymName(), Attribute());
        }
    }
    return success();
}

LogicalResult lowerEntryPoint(ModuleOp module, ShaderTypeConverter& tc) {
    MLIRContext* ctx = module.getContext();
    func::FuncOp entry;
    for (auto f : module.getOps<func::FuncOp>())
        if (f->hasAttr(kStageAttrName)) { entry = f; break; }
    if (!entry) return success();  // library module
    Stage stage = cast<StageAttr>(entry->getAttr(kStageAttrName)).getValue();
    // After inlining every discard of the shader is in the entry function.
    const bool hasDiscard = stage == Stage::Fragment &&
                            entry.walk([](DiscardOp) { return WalkResult::interrupt(); }).wasInterrupted();

    SmallVector<IoVar> inputs, outputs;
    for (Operation& op : module.getBody()->getOperations()) {
        if (auto in = dyn_cast<InputOp>(&op)) {
            IoVar v{in.getSymName().str(), tc.convertType(in.getType()), in.getType(), std::nullopt};
            if (in.getBuiltin()) v.builtin = *in.getBuiltin();
            inputs.push_back(v);
        } else if (auto out = dyn_cast<OutputOp>(&op)) {
            IoVar v{out.getSymName().str(), tc.convertType(out.getType()), out.getType(), std::nullopt};
            if (out.getBuiltin()) v.builtin = *out.getBuiltin();
            outputs.push_back(v);
        }
    }
    auto userIn = llvm::make_filter_range(inputs, [](const IoVar& v) { return !v.builtin; });
    auto userOut = llvm::make_filter_range(outputs, [](const IoVar& v) { return !v.builtin; });

    OpBuilder b(ctx);
    Location loc = entry.getLoc();
    Type i32 = b.getI32Type(), f32 = b.getF32Type();
    Type vec4 = VectorType::get({4}, f32), uvec3 = VectorType::get({3}, i32);
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);

    // Output struct and parameter list.
    SmallVector<std::string> outNames;
    SmallVector<Type> outTypes;
    SmallVector<Type> params;
    const char* name = "cs_main";
    if (stage == Stage::Vertex) {
        name = "vs_main";
        outNames.push_back("gl_Position"); outTypes.push_back(vec4);
        for (const IoVar& v : userOut) { outNames.push_back(v.name); outTypes.push_back(v.llvmTy); }
        params = {i32, i32};
        for (const IoVar& v : userIn) params.push_back(v.llvmTy);
        params.push_back(ptrTy);
    } else if (stage == Stage::Fragment) {
        name = "fs_main";
        for (const IoVar& v : userOut) { outNames.push_back(v.name); outTypes.push_back(v.llvmTy); }
        // A fragment shader with `discard` reports whether the fragment is
        // still alive through a trailing i32 member of FS_Output (1 = alive),
        // and the module exports `fs_has_discard`, which tells the
        // trampoline that the last member is this flag, not an output, and
        // the rasterizer to write depth and colour only for live fragments.
        // Shaders without discard keep FS_Output and the ABI unchanged.
        if (hasDiscard) { outNames.push_back(kLiveField.str()); outTypes.push_back(i32); }
        params = {vec4};
        for (const IoVar& v : userIn) params.push_back(v.llvmTy);
        if (!outTypes.empty()) params.push_back(ptrTy);
    } else {
        params = {uvec3, uvec3, uvec3, uvec3};
    }
    LLVM::LLVMStructType outStruct;
    if (!outTypes.empty()) {
        outStruct = LLVM::LLVMStructType::getIdentified(ctx, stage == Stage::Vertex ? "VS_Output" : "FS_Output");
        if (!outStruct.isInitialized()) (void)outStruct.setBody(outTypes, false);
    }

    // New function with the ABI signature; move the body over.
    b.setInsertionPoint(entry);
    auto fn = func::FuncOp::create(b, loc, name, b.getFunctionType(params, {}));
    // Only the shader attributes travel; sym_name / function_type are new.
    for (NamedAttribute a : entry->getAttrs())
        if (a.getName() == kStageAttrName || a.getName() == kWorkgroupSizeAttrName) fn->setAttr(a.getName(), a.getValue());
    fn.getBody().takeBody(entry.getBody());
    Block& eb = fn.getBody().front();
    SmallVector<Location> locs(params.size(), loc);
    eb.addArguments(params, locs);

    auto paramOfInput = [&](const IoVar& v) -> Value {
        unsigned base = stage == Stage::Vertex ? 2 : stage == Stage::Fragment ? 1 : 0;
        if (!v.builtin) {
            unsigned i = 0;
            for (const IoVar& u : userIn) { if (u.name == v.name) return eb.getArgument(base + i); ++i; }
            return Value();
        }
        switch (*v.builtin) {
            case Builtin::VertexId:   return stage == Stage::Vertex ? eb.getArgument(0) : Value();
            case Builtin::InstanceId: return stage == Stage::Vertex ? eb.getArgument(1) : Value();
            case Builtin::FragCoord:  return stage == Stage::Fragment ? eb.getArgument(0) : Value();
            case Builtin::GlobalInvocationId: return stage == Stage::Compute ? eb.getArgument(0) : Value();
            case Builtin::LocalInvocationId:  return stage == Stage::Compute ? eb.getArgument(1) : Value();
            case Builtin::WorkgroupId:        return stage == Stage::Compute ? eb.getArgument(2) : Value();
            case Builtin::NumWorkgroups:      return stage == Stage::Compute ? eb.getArgument(3) : Value();
            default: return Value();
        }
    };
    Value outPtr = outStruct ? eb.getArgument(params.size() - 1) : Value();

    // Live flag: 1 on entry, 0 at every discard (the builder's `ret` flag
    // already skips the rest of the shader, so the outputs stored at the
    // single exit are those of a discarded fragment and are not used).
    const int liveIdx = static_cast<int>(outTypes.size()) - 1;
    auto storeLive = [&](Location l, int32_t v) {
        Value c = LLVM::ConstantOp::create(b, l, i32, b.getI32IntegerAttr(v));
        Value p = LLVM::GEPOp::create(b, l, ptrTy, outStruct, outPtr,
                                      ArrayRef<LLVM::GEPArg>{LLVM::GEPArg(0), LLVM::GEPArg(liveIdx)},
                                      LLVM::GEPNoWrapFlags::inbounds);
        LLVM::StoreOp::create(b, l, c, p);
    };
    if (hasDiscard) {
        b.setInsertionPointToStart(&eb);
        storeLive(loc, 1);
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(module.getBody());
        auto marker = LLVM::GlobalOp::create(b, loc, i32, /*isConstant=*/true, LLVM::Linkage::External,
                                             kHasDiscardGlobal, b.getI32IntegerAttr(1));
        (void)marker;
    }

    LogicalResult status = success();
    fn.walk([&](Operation* op) {
        if (auto ld = dyn_cast<LoadInputOp>(op)) {
            const IoVar* v = nullptr;
            for (const IoVar& in : inputs) if (in.name == ld.getName()) v = &in;
            Value arg = v ? paramOfInput(*v) : Value();
            if (!arg) { status = ld.emitError("stage input not available in this stage's ABI"); return; }
            b.setInsertionPoint(ld);
            Value val = arg;
            if (val.getType() != ld.getType())
                val = UnrealizedConversionCastOp::create(b, ld.getLoc(), ld.getType(), val).getResult(0);
            ld.replaceAllUsesWith(val);
            ld.erase();
        } else if (auto st = dyn_cast<StoreOutputOp>(op)) {
            int idx = -1;
            for (size_t i = 0; i < outNames.size(); ++i) if (outNames[i] == st.getName()) idx = i;
            if (idx < 0 || !outPtr) { status = st.emitError("stage output not available in this stage's ABI"); return; }
            b.setInsertionPoint(st);
            Value val = st.getValue();
            if (val.getType() != outTypes[idx])
                val = UnrealizedConversionCastOp::create(b, st.getLoc(), outTypes[idx], val).getResult(0);
            Value p = LLVM::GEPOp::create(b, st.getLoc(), ptrTy, outStruct, outPtr,
                                          ArrayRef<LLVM::GEPArg>{LLVM::GEPArg(0), LLVM::GEPArg(idx)},
                                          LLVM::GEPNoWrapFlags::inbounds);
            LLVM::StoreOp::create(b, st.getLoc(), val, p);
            st.erase();
        } else if (auto d = dyn_cast<DiscardOp>(op)) {
            b.setInsertionPoint(d);
            storeLive(d.getLoc(), 0);
            d.erase();
        }
    });
    if (failed(status)) return failure();
    entry.erase();
    return success();
}

// ─────────────────────────────────────────────────────────────────────────────
// The pass
// ─────────────────────────────────────────────────────────────────────────────

struct ConvertShaderToLLVMPass
    : PassWrapper<ConvertShaderToLLVMPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertShaderToLLVMPass)
    StringRef getArgument() const final { return "convert-shader-to-llvm"; }
    StringRef getDescription() const final {
        return "Lower the shader dialect to llvm/arith/math/vector with the RISC-V runtime ABI";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<LLVM::LLVMDialect, arith::ArithDialect, math::MathDialect, vector::VectorDialect,
                        ub::UBDialect, func::FuncDialect, scf::SCFDialect, memref::MemRefDialect>();
    }

    void runOnOperation() override {
        ModuleOp module = getOperation();
        MLIRContext* ctx = &getContext();
        ShaderTypeConverter tc(ctx);

        BindingMap bindings;
        for (auto u : module.getOps<UniformOp>())
            if (u.getBinding()) bindings[u.getSymName()] = static_cast<int32_t>(*u.getBinding());

        if (failed(lowerGlobals(module, tc)) || failed(lowerEntryPoint(module, tc))) return signalPassFailure();

        ConversionTarget target(*ctx);
        target.addIllegalDialect<ShaderDialect>();
        target.addLegalDialect<LLVM::LLVMDialect, arith::ArithDialect, math::MathDialect, vector::VectorDialect,
                               ub::UBDialect>();
        target.addLegalOp<UnrealizedConversionCastOp, ModuleOp>();
        target.markUnknownOpDynamicallyLegal([&](Operation* op) { return tc.isLegal(op); });
        target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp f) {
            return tc.isSignatureLegal(f.getFunctionType()) && tc.isLegal(&f.getBody());
        });
        target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>([&](Operation* op) { return tc.isLegal(op); });
        target.addDynamicallyLegalOp<memref::AllocaOp, memref::LoadOp, memref::StoreOp>(
            [&](Operation* op) { return tc.isLegal(op); });

        RewritePatternSet patterns(ctx);
        patterns.add<EraseOp<InputOp>, EraseOp<OutputOp>, EraseOp<UniformOp>, EraseOp<StorageBufferOp>,
                     LoadUniformLowering, SsboLoadLowering, SsboStoreLowering, DiscardLowering, BarrierLowering,
                     AllocaLowering, LoadLowering, StoreLowering,
                     MatTimesVecLowering, VecTimesMatLowering, MatTimesMatLowering,
                     MatElementwiseLowering<MatAddOp, EW::Add>, MatElementwiseLowering<MatSubOp, EW::Sub>,
                     MatElementwiseLowering<MatMulElemOp, EW::Mul>, MatElementwiseLowering<MatDivOp, EW::Div>,
                     MatNegLowering, MatTransposeLowering, MatDeterminantLowering, MatInverseLowering,
                     MatOuterProductLowering, MatColumnLowering, MatInsertColumnLowering, MatConstructLowering,
                     MatSplatLowering, MatConvertLowering,
                     ArrayExtractLowering, ArrayInsertLowering, ArrayConstructLowering,
                     StructExtractLowering, StructInsertLowering, StructConstructLowering,
                     FractLowering, SignLowering, NormalizeLowering, ModLowering, StepLowering, SmoothstepLowering,
                     ReflectLowering, RefractLowering, FaceForwardLowering, CrossLowering, DotLowering,
                     LengthLowering, DistanceLowering, MixLowering, ClampLowering>(tc, ctx);
        patterns.add<GenericTypeLowering>(tc, ctx);
        patterns.add<TextureLowering, TextureLodLowering, ImageLoadLowering, ImageStoreLowering>(tc, ctx, bindings);
        populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, tc);
        populateCallOpTypeConversionPattern(patterns, tc);
        populateReturnOpTypeConversionPattern(patterns, tc);
        scf::populateSCFStructuralTypeConversionsAndLegality(tc, patterns, target);

        if (failed(applyFullConversion(module, target, std::move(patterns)))) signalPassFailure();
    }
};

}  // namespace

std::unique_ptr<Pass> mlir::shader::createConvertShaderToLLVMPass() {
    return std::make_unique<ConvertShaderToLLVMPass>();
}

void mlir::shader::registerShaderToLLVMPass() {
    static PassRegistration<ConvertShaderToLLVMPass> reg;
    (void)reg;
}

LogicalResult mlir::shader::buildShaderToLLVMPipeline(PassManager& pm) {
    // Textual so the sequence can be reproduced with shader-opt 1:1.
    //
    // mem2reg runs only after convert-scf-to-cf: a use of a local inside an
    // scf.if / scf.while region is a blocking use for MLIR's promoter, so on
    // the structured form nothing is promoted; on the flat CFG everything is.
    // Both memref<f32> locals and the llvm.alloca the shader lowering made of
    // aggregate locals are promoted here.
    return parsePassPipeline(
        "canonicalize,inline,symbol-dce,canonicalize,cse,"
        "convert-shader-to-llvm,"
        "convert-scf-to-cf,mem2reg,canonicalize,cse,"
        "convert-vector-to-llvm,finalize-memref-to-llvm,convert-math-to-llvm,"
        "convert-arith-to-llvm,convert-cf-to-llvm,convert-ub-to-llvm,convert-func-to-llvm,"
        "reconcile-unrealized-casts",
        pm);
}
