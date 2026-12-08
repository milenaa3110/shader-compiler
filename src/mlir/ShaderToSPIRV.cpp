// ShaderToSPIRV.cpp — see ShaderToSPIRV.h.
//
// Structure of the pass:
//   1. pre-pass (plain OpBuilder): a spirv.module is created, the stage
//      variables and the push-constant block become spirv.GlobalVariable ops
//      in it, the functions are moved into it and the shader.* declarations
//      are erased;
//   2. dialect conversion of the spirv.module: shader ops and 0-d memref
//      locals by the patterns below, everything else by the stock
//      *-to-spirv patterns, all in one conversion with one type converter;
//   3. spirv.EntryPoint / spirv.ExecutionMode for the entry function.

#include "ShaderToSPIRV.h"
#include "ShaderDialect.h"

#include <mlir/Conversion/ArithToSPIRV/ArithToSPIRV.h>
#include <mlir/Conversion/FuncToSPIRV/FuncToSPIRV.h>
#include <mlir/Conversion/MathToSPIRV/MathToSPIRV.h>
#include <mlir/Conversion/SCFToSPIRV/SCFToSPIRV.h>
#include <mlir/Conversion/UBToSPIRV/UBToSPIRV.h>
#include <mlir/Conversion/VectorToSPIRV/VectorToSPIRV.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVTypes.h>
#include <mlir/Dialect/SPIRV/IR/TargetAndABI.h>
#include <mlir/Dialect/SPIRV/Transforms/SPIRVConversion.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/Interfaces/FunctionInterfaces.h>
#include <mlir/Pass/PassRegistry.h>
#include <mlir/Transforms/DialectConversion.h>
#include <mlir/Transforms/Passes.h>

#include <llvm/ADT/SetVector.h>

#include <optional>
#include <string>

using namespace mlir;
using namespace mlir::shader;

namespace {

// ─────────────────────────────────────────────────────────────────────────────
// Type conversion
// ─────────────────────────────────────────────────────────────────────────────

spirv::MatrixType matrixSPIRVType(MatrixType m) {
    Type col = VectorType::get({static_cast<int64_t>(m.getRows())}, m.getElementType());
    return spirv::MatrixType::get(col, m.getCols());
}

// The stock SPIR-V converter plus the shader types. A 0-d memref without a
// memory space is a local (or an out/inout parameter) and becomes a plain
// Function pointer to the element, not the {array<1 x T>} wrapper the
// memref-to-spirv patterns would build.
void addShaderTypeConversions(SPIRVTypeConverter& tc) {
    tc.addConversion([](MatrixType m) -> Type { return matrixSPIRVType(m); });
    tc.addConversion([&tc](ArrayType a) -> Type {
        Type e = tc.convertType(a.getElementType());
        return e ? Type(spirv::ArrayType::get(e, a.getSize())) : Type();
    });
    tc.addConversion([&tc](StructType s) -> Type {
        SmallVector<Type> members;
        for (Type m : s.getMembers()) {
            Type c = tc.convertType(m);
            if (!c) return Type();
            members.push_back(c);
        }
        return spirv::StructType::get(members);
    });
    // Samplers are combined image+sampler handles (OpTypeSampledImage), storage
    // images plain images with Sampled=2; both f32, Unknown format, as before.
    tc.addConversion([](SamplerType s) -> Type {
        Type f32 = Float32Type::get(s.getContext());
        spirv::Dim dim = spirv::Dim::Dim2D;
        auto arrayed = spirv::ImageArrayedInfo::NonArrayed;
        switch (s.getKind()) {
            case SamplerKind::D2: break;
            case SamplerKind::D3: dim = spirv::Dim::Dim3D; break;
            case SamplerKind::Cube: dim = spirv::Dim::Cube; break;
            case SamplerKind::D2Array: arrayed = spirv::ImageArrayedInfo::Arrayed; break;
        }
        return spirv::SampledImageType::get(spirv::ImageType::get(
            f32, dim, spirv::ImageDepthInfo::NoDepth, arrayed, spirv::ImageSamplingInfo::SingleSampled,
            spirv::ImageSamplerUseInfo::NeedSampler, spirv::ImageFormat::Unknown));
    });
    tc.addConversion([](ImageType i) -> Type {
        Type f32 = Float32Type::get(i.getContext());
        spirv::Dim dim = i.getKind() == ImageKind::Buffer ? spirv::Dim::Buffer : spirv::Dim::Dim2D;
        return spirv::ImageType::get(f32, dim, spirv::ImageDepthInfo::NoDepth, spirv::ImageArrayedInfo::NonArrayed,
                                     spirv::ImageSamplingInfo::SingleSampled, spirv::ImageSamplerUseInfo::NoSampler,
                                     spirv::ImageFormat::Unknown);
    });
    tc.addConversion([&tc](MemRefType m) -> std::optional<Type> {
        if (m.getRank() != 0 || m.getMemorySpace()) return std::nullopt;
        Type e = tc.convertType(m.getElementType());
        if (!e) return Type();
        return Type(spirv::PointerType::get(e, spirv::StorageClass::Function));
    });
    auto cast = [](OpBuilder& b, Type t, ValueRange ins, Location loc) -> Value {
        return UnrealizedConversionCastOp::create(b, loc, t, ins).getResult(0);
    };
    tc.addSourceMaterialization(cast);
    tc.addTargetMaterialization(cast);
}

// ─────────────────────────────────────────────────────────────────────────────
// Small IR helpers shared by the patterns
// ─────────────────────────────────────────────────────────────────────────────

// A scalar or splat-vector constant of float type `t`.
Value constLike(OpBuilder& b, Location loc, Type t, double v) {
    if (auto vt = dyn_cast<VectorType>(t))
        return spirv::ConstantOp::create(b, loc, t, DenseElementsAttr::get(vt, b.getFloatAttr(vt.getElementType(), v)));
    return spirv::ConstantOp::create(b, loc, t, b.getFloatAttr(t, v));
}

Value cI32(OpBuilder& b, Location loc, int32_t v) {
    return spirv::ConstantOp::create(b, loc, b.getI32Type(), b.getI32IntegerAttr(v));
}

// Broadcast a scalar to vector type `t` (identity if it already has type `t`).
Value broadcastTo(OpBuilder& b, Location loc, Value v, Type t) {
    auto vt = dyn_cast<VectorType>(t);
    if (!vt || v.getType() == t) return v;
    SmallVector<Value> parts(vt.getNumElements(), v);
    return spirv::CompositeConstructOp::create(b, loc, t, parts);
}

// dot for vectors, a plain product for scalars (GLSL allows both).
Value dotOrMul(OpBuilder& b, Location loc, Value x, Value y) {
    if (auto vt = dyn_cast<VectorType>(x.getType()))
        return spirv::DotOp::create(b, loc, vt.getElementType(), x, y);
    return spirv::FMulOp::create(b, loc, x, y);
}

Type scalarOf(Type t) {
    if (auto vt = dyn_cast<VectorType>(t)) return vt.getElementType();
    return t;
}

// ─────────────────────────────────────────────────────────────────────────────
// Interface built by the pre-pass, consulted by the patterns
// ─────────────────────────────────────────────────────────────────────────────

struct Interface {
    llvm::StringMap<spirv::GlobalVariableOp> inputs, outputs;
    // Uniform name → member index of the push-constant block.
    llvm::StringMap<int32_t> pushMember;
    spirv::GlobalVariableOp pushBlock;
    // Sampler/image uniform name → its UniformConstant variable.
    llvm::StringMap<spirv::GlobalVariableOp> resources;
    // SSBO name → its StorageBuffer variable (a Block struct { T[] }).
    llvm::StringMap<spirv::GlobalVariableOp> ssbos;
    // Private bool set by `discard` (null if the shader has none).
    spirv::GlobalVariableOp discarded;
    // Name of the gl_Position output (empty if none); see glToVulkanClip.
    std::string positionOutput;
    // True when that output is member 0 of a gl_PerVertex block (vertex
    // stage), so stores to it go through an access chain.
    bool positionInBlock = false;
    Stage stage = Stage::Fragment;
};

template <typename Op>
struct InterfacePattern : OpConversionPattern<Op> {
    InterfacePattern(const TypeConverter& tc, MLIRContext* ctx, const Interface& io)
        : OpConversionPattern<Op>(tc, ctx), io(io) {}
    const Interface& io;
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: stage I/O, uniforms, locals
// ─────────────────────────────────────────────────────────────────────────────

struct LoadInputLowering : InterfacePattern<LoadInputOp> {
    using InterfacePattern::InterfacePattern;
    LogicalResult matchAndRewrite(LoadInputOp op, OpAdaptor, ConversionPatternRewriter& r) const override {
        auto it = io.inputs.find(op.getName());
        if (it == io.inputs.end()) return op.emitError("stage input has no SPIR-V variable");
        Value p = spirv::AddressOfOp::create(r, op.getLoc(), it->second);
        r.replaceOpWithNewOp<spirv::LoadOp>(op, p);
        return success();
    }
};

// The shading language uses the OpenGL clip-space convention, which the
// RISC-V rasterizer implements (y up, z in [-w, w], mapped by z*0.5+0.5).
// Vulkan's is y down and z in [0, w], so a vertex shader's gl_Position
// (x, y, z, w) is written as (x, -y, (z + w) / 2, w). The same source then
// renders the same image on both backends, with an ordinary viewport, and
// the shader author never deals with the API's convention.
Value glToVulkanClip(OpBuilder& b, Location loc, Value pos) {
    auto comp = [&](int32_t i) { return spirv::CompositeExtractOp::create(b, loc, pos, ArrayRef<int32_t>{i}); };
    Value x = comp(0), y = comp(1), z = comp(2), w = comp(3);
    Type f = x.getType();
    Value ny = spirv::FNegateOp::create(b, loc, y);
    Value nz = spirv::FMulOp::create(b, loc, spirv::FAddOp::create(b, loc, z, w), constLike(b, loc, f, 0.5));
    return spirv::CompositeConstructOp::create(b, loc, pos.getType(), ValueRange{x, ny, nz, w});
}

struct StoreOutputLowering : InterfacePattern<StoreOutputOp> {
    using InterfacePattern::InterfacePattern;
    LogicalResult matchAndRewrite(StoreOutputOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        auto it = io.outputs.find(op.getName());
        if (it == io.outputs.end()) return op.emitError("stage output has no SPIR-V variable");
        Value v = a.getValue();
        bool isPosition = io.stage == Stage::Vertex && op.getName() == io.positionOutput;
        if (isPosition) v = glToVulkanClip(r, op.getLoc(), v);
        Value p = spirv::AddressOfOp::create(r, op.getLoc(), it->second);
        if (isPosition && io.positionInBlock)
            p = spirv::AccessChainOp::create(r, op.getLoc(), p, ValueRange{cI32(r, op.getLoc(), 0)});
        r.replaceOpWithNewOp<spirv::StoreOp>(op, p, v);
        return success();
    }
};

// A value loaded from the push-constant block carries the block's explicit
// layout (ArrayStride on arrays); the same value in a Function variable has
// none, and SPIR-V 1.3 has no OpCopyLogical, so arrays are rebuilt element by
// element. Everything else has identical types on both sides.
Value relayout(OpBuilder& b, Location loc, Value v, Type want) {
    if (v.getType() == want) return v;
    auto from = dyn_cast<spirv::ArrayType>(v.getType());
    auto to = dyn_cast<spirv::ArrayType>(want);
    if (!from || !to) return v;
    SmallVector<Value> elems;
    for (unsigned i = 0; i < to.getNumElements(); ++i) {
        Value e = spirv::CompositeExtractOp::create(b, loc, v, ArrayRef<int32_t>{static_cast<int32_t>(i)});
        elems.push_back(relayout(b, loc, e, to.getElementType()));
    }
    return spirv::CompositeConstructOp::create(b, loc, want, elems);
}

// ssbo_load/store @buf[i] → OpAccessChain %buf[0][i] + OpLoad/OpStore.
Value ssboElement(OpBuilder& b, Location loc, const Interface& io, StringRef name, Value index) {
    auto it = io.ssbos.find(name);
    if (it == io.ssbos.end()) return Value();
    Value base = spirv::AddressOfOp::create(b, loc, it->second);
    return spirv::AccessChainOp::create(b, loc, base, ValueRange{cI32(b, loc, 0), index});
}

struct SsboLoadLowering : InterfacePattern<SsboLoadOp> {
    using InterfacePattern::InterfacePattern;
    LogicalResult matchAndRewrite(SsboLoadOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Value p = ssboElement(r, op.getLoc(), io, op.getName(), a.getIndex());
        if (!p) return op.emitError("storage buffer has no SPIR-V variable");
        r.replaceOpWithNewOp<spirv::LoadOp>(op, p);
        return success();
    }
};

struct SsboStoreLowering : InterfacePattern<SsboStoreOp> {
    using InterfacePattern::InterfacePattern;
    LogicalResult matchAndRewrite(SsboStoreOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Value p = ssboElement(r, op.getLoc(), io, op.getName(), a.getIndex());
        if (!p) return op.emitError("storage buffer has no SPIR-V variable");
        r.replaceOpWithNewOp<spirv::StoreOp>(op, p, a.getValue());
        return success();
    }
};

// discard: spirv.Kill is a block terminator and cannot sit inside the
// selection an scf.if becomes (scf-to-spirv appends a branch to the merge
// block), so `shader.discard` only sets a Private flag; the builder's `ret`
// flag already skips the rest of the shader, and addDiscardKill() emits the
// one conditional OpKill before the entry function's return.
struct DiscardLowering : InterfacePattern<DiscardOp> {
    using InterfacePattern::InterfacePattern;
    LogicalResult matchAndRewrite(DiscardOp op, OpAdaptor, ConversionPatternRewriter& r) const override {
        if (!io.discarded) return op.emitError("discard outside a fragment shader entry point");
        Location loc = op.getLoc();
        Value p = spirv::AddressOfOp::create(r, loc, io.discarded);
        Value t = spirv::ConstantOp::create(r, loc, r.getI1Type(), r.getBoolAttr(true));
        r.replaceOpWithNewOp<spirv::StoreOp>(op, p, t);
        return success();
    }
};

// GLSL barriers. The memory semantics cover what a compute shader here can
// touch: storage buffers (UniformMemory), shared memory (WorkgroupMemory) and
// storage images (ImageMemory), with acquire-release ordering.
struct BarrierLowering : OpConversionPattern<BarrierOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(BarrierOp op, OpAdaptor, ConversionPatternRewriter& r) const override {
        MLIRContext* ctx = getContext();
        Location loc = op.getLoc();
        auto scope = [&](spirv::Scope s) { return spirv::ScopeAttr::get(ctx, s); };
        auto sem = [&](spirv::MemorySemantics s) { return spirv::MemorySemanticsAttr::get(ctx, s); };
        const auto all = spirv::MemorySemantics::AcquireRelease | spirv::MemorySemantics::UniformMemory |
                         spirv::MemorySemantics::WorkgroupMemory | spirv::MemorySemantics::ImageMemory;
        StringRef kind = op.getKind();
        if (kind == "barrier")  // execution + shared-memory barrier for the workgroup
            spirv::ControlBarrierOp::create(r, loc, scope(spirv::Scope::Workgroup), scope(spirv::Scope::Workgroup),
                                            sem(spirv::MemorySemantics::AcquireRelease | spirv::MemorySemantics::WorkgroupMemory));
        else if (kind == "memoryBarrier")
            spirv::MemoryBarrierOp::create(r, loc, scope(spirv::Scope::Device), sem(all));
        else if (kind == "groupMemoryBarrier")
            spirv::MemoryBarrierOp::create(r, loc, scope(spirv::Scope::Workgroup), sem(all));
        else
            return op.emitError("unknown barrier kind '") << kind << "'";
        r.eraseOp(op);
        return success();
    }
};

struct LoadUniformLowering : InterfacePattern<LoadUniformOp> {
    using InterfacePattern::InterfacePattern;
    LogicalResult matchAndRewrite(LoadUniformOp op, OpAdaptor, ConversionPatternRewriter& r) const override {
        if (auto res = io.resources.find(op.getName()); res != io.resources.end()) {
            Value p = spirv::AddressOfOp::create(r, op.getLoc(), res->second);
            r.replaceOpWithNewOp<spirv::LoadOp>(op, p);
            return success();
        }
        auto it = io.pushMember.find(op.getName());
        if (it == io.pushMember.end()) return op.emitError("uniform is not in the push-constant block");
        Location loc = op.getLoc();
        Type want = getTypeConverter()->convertType(op.getType());
        if (!want) return failure();
        Value block = spirv::AddressOfOp::create(r, loc, io.pushBlock);
        Value p = spirv::AccessChainOp::create(r, loc, block, ValueRange{cI32(r, loc, it->second)});
        Value v = spirv::LoadOp::create(r, loc, p);
        r.replaceOp(op, relayout(r, loc, v, want));
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: textures and storage images
// ─────────────────────────────────────────────────────────────────────────────

Value sampleExplicitLod(OpBuilder& b, Location loc, Type t, Value img, Value coords, Value lod) {
    return spirv::ImageSampleExplicitLodOp::create(b, loc, t, img, coords, spirv::ImageOperands::Lod, ValueRange{lod});
}

// texture(): implicit LOD needs derivatives, which only fragment shaders
// have; elsewhere it samples LOD 0 (what GLSL defines for those stages).
struct TextureLowering : InterfacePattern<TextureOp> {
    using InterfacePattern::InterfacePattern;
    LogicalResult matchAndRewrite(TextureOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Type t = op.getType();
        if (io.stage == Stage::Fragment)
            r.replaceOpWithNewOp<spirv::ImageSampleImplicitLodOp>(op, t, a.getSampler(), a.getCoords(),
                                                                  spirv::ImageOperandsAttr(), ValueRange{});
        else
            r.replaceOp(op, sampleExplicitLod(r, loc, t, a.getSampler(), a.getCoords(), constLike(r, loc, r.getF32Type(), 0.0)));
        return success();
    }
};

struct TextureLodLowering : OpConversionPattern<TextureLodOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(TextureLodOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, sampleExplicitLod(r, op.getLoc(), op.getType(), a.getSampler(), a.getCoords(), a.getLod()));
        return success();
    }
};

struct ImageLoadLowering : OpConversionPattern<ImageLoadOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ImageLoadOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOpWithNewOp<spirv::ImageReadOp>(op, op.getType(), a.getImage(), a.getCoords(), spirv::ImageOperandsAttr(),
                                                 ValueRange{});
        return success();
    }
};

struct ImageStoreLowering : OpConversionPattern<ImageStoreOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ImageStoreOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOpWithNewOp<spirv::ImageWriteOp>(op, a.getImage(), a.getCoords(), a.getValue(), spirv::ImageOperandsAttr(),
                                                  ValueRange{});
        return success();
    }
};

// memref.alloca() : memref<T> → spirv.Variable : !spirv.ptr<T, Function>,
// placed at the top of the function's entry block as SPIR-V requires.
struct AllocaLowering : OpConversionPattern<memref::AllocaOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(memref::AllocaOp op, OpAdaptor, ConversionPatternRewriter& r) const override {
        Type t = getTypeConverter()->convertType(op.getType());
        if (!t || !isa<spirv::PointerType>(t)) return failure();
        auto fn = op->getParentOfType<FunctionOpInterface>();
        if (!fn) return failure();
        OpBuilder::InsertionGuard g(r);
        r.setInsertionPointToStart(&fn.getFunctionBody().front());
        Value v = spirv::VariableOp::create(r, op.getLoc(), t, spirv::StorageClass::Function, Value());
        r.replaceOp(op, v);
        return success();
    }
};

struct LoadLowering : OpConversionPattern<memref::LoadOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(memref::LoadOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        if (!isa<spirv::PointerType>(a.getMemref().getType()) || !a.getIndices().empty()) return failure();
        r.replaceOpWithNewOp<spirv::LoadOp>(op, a.getMemref());
        return success();
    }
};

struct StoreLowering : OpConversionPattern<memref::StoreOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(memref::StoreOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        if (!isa<spirv::PointerType>(a.getMemref().getType()) || !a.getIndices().empty()) return failure();
        r.replaceOpWithNewOp<spirv::StoreOp>(op, a.getMemref(), a.getValue());
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: GLSL builtins
// ─────────────────────────────────────────────────────────────────────────────

// One-to-one: shader.X → spirv.GL.X (or core spirv) with the same operands.
template <typename SrcOp, typename DstOp>
struct DirectLowering : OpConversionPattern<SrcOp> {
    using OpConversionPattern<SrcOp>::OpConversionPattern;
    LogicalResult matchAndRewrite(SrcOp op, typename SrcOp::Adaptor a, ConversionPatternRewriter& r) const override {
        Type t = this->getTypeConverter()->convertType(op.getType());
        if (!t) return failure();
        r.replaceOpWithNewOp<DstOp>(op, t, a.getOperands());
        return success();
    }
};

struct DotLowering : OpConversionPattern<DotOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(DotOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, dotOrMul(r, op.getLoc(), a.getLhs(), a.getRhs()));
        return success();
    }
};

// step(edge, x) = x < edge ? 0 : 1   (no Step instruction in MLIR 22)
struct StepLowering : OpConversionPattern<StepOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(StepOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value edge = a.getLhs(), x = a.getRhs();
        Type t = x.getType();
        Value lt = spirv::FOrdLessThanOp::create(r, loc, x, edge);
        r.replaceOpWithNewOp<spirv::SelectOp>(op, lt, constLike(r, loc, t, 0.0), constLike(r, loc, t, 1.0));
        return success();
    }
};

// smoothstep: t = clamp((x - e0) / (e1 - e0), 0, 1); t * t * (3 - 2t)
struct SmoothstepLowering : OpConversionPattern<SmoothstepOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(SmoothstepOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value x = a.getX();
        Type t = x.getType();
        Value e0 = broadcastTo(r, loc, a.getEdge0(), t), e1 = broadcastTo(r, loc, a.getEdge1(), t);
        Value q = spirv::FDivOp::create(r, loc, spirv::FSubOp::create(r, loc, x, e0), spirv::FSubOp::create(r, loc, e1, e0));
        q = spirv::GLFClampOp::create(r, loc, t, q, constLike(r, loc, t, 0.0), constLike(r, loc, t, 1.0));
        Value poly = spirv::FSubOp::create(r, loc, constLike(r, loc, t, 3.0),
                                           spirv::FMulOp::create(r, loc, constLike(r, loc, t, 2.0), q));
        r.replaceOpWithNewOp<spirv::FMulOp>(op, spirv::FMulOp::create(r, loc, q, q), poly);
        return success();
    }
};

// refract(I, N, eta): k = 1 - eta²(1 - dot(N,I)²); k < 0 ? 0 : eta*I - (eta*dot(N,I) + sqrt(k))*N
struct RefractLowering : OpConversionPattern<RefractOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(RefractOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value I = a.getIncident(), N = a.getNormal(), eta = a.getEta();
        Type t = I.getType(), st = scalarOf(t);
        if (eta.getType() != st) eta = spirv::FConvertOp::create(r, loc, st, eta);
        Value d = dotOrMul(r, loc, N, I);
        Value one = constLike(r, loc, st, 1.0);
        Value k = spirv::FSubOp::create(r, loc, one,
                                        spirv::FMulOp::create(r, loc, spirv::FMulOp::create(r, loc, eta, eta),
                                                              spirv::FSubOp::create(r, loc, one, spirv::FMulOp::create(r, loc, d, d))));
        Value coef = spirv::FAddOp::create(r, loc, spirv::FMulOp::create(r, loc, eta, d), spirv::GLSqrtOp::create(r, loc, st, k));
        Value res = spirv::FSubOp::create(r, loc, spirv::FMulOp::create(r, loc, broadcastTo(r, loc, eta, t), I),
                                          spirv::FMulOp::create(r, loc, broadcastTo(r, loc, coef, t), N));
        Value neg = spirv::FOrdLessThanOp::create(r, loc, k, constLike(r, loc, st, 0.0));
        r.replaceOpWithNewOp<spirv::SelectOp>(op, neg, constLike(r, loc, t, 0.0), res);
        return success();
    }
};

// faceforward(N, I, Nref) = dot(Nref, I) < 0 ? N : -N
struct FaceForwardLowering : OpConversionPattern<FaceForwardOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(FaceForwardOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Value N = a.getN();
        Value d = dotOrMul(r, loc, a.getNref(), a.getI());
        Value c = spirv::FOrdLessThanOp::create(r, loc, d, constLike(r, loc, d.getType(), 0.0));
        r.replaceOpWithNewOp<spirv::SelectOp>(op, c, N, spirv::FNegateOp::create(r, loc, N));
        return success();
    }
};

struct MixLowering : OpConversionPattern<MixOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MixOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Type t = a.getX().getType();
        r.replaceOpWithNewOp<spirv::GLFMixOp>(op, t, a.getX(), a.getY(), broadcastTo(r, op.getLoc(), a.getA(), t));
        return success();
    }
};

struct ClampLowering : OpConversionPattern<ClampOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ClampOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        Type t = a.getX().getType();
        r.replaceOpWithNewOp<spirv::GLFClampOp>(op, t, a.getX(), broadcastTo(r, loc, a.getLo(), t),
                                                broadcastTo(r, loc, a.getHi(), t));
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: matrices
//
// Products and transpose are the dedicated SPIR-V instructions; everything
// else is per column (OpFAdd & co. do not take matrices) with the same
// semantics as ShaderToLLVM.cpp. MLIR 22 has no GLSL.std.450 MatrixInverse /
// Determinant, so those are cofactor expansions as on the LLVM side.
// ─────────────────────────────────────────────────────────────────────────────

Type columnType(MatrixType m) {
    return VectorType::get({static_cast<int64_t>(m.getRows())}, m.getElementType());
}
Value colOf(OpBuilder& b, Location loc, Value m, unsigned c) {
    return spirv::CompositeExtractOp::create(b, loc, m, ArrayRef<int32_t>{static_cast<int32_t>(c)});
}
Value elemOf(OpBuilder& b, Location loc, Value m, unsigned c, unsigned row) {
    return spirv::CompositeExtractOp::create(b, loc, m, ArrayRef<int32_t>{static_cast<int32_t>(c), static_cast<int32_t>(row)});
}
Value fromParts(OpBuilder& b, Location loc, Type t, ArrayRef<Value> parts) {
    return spirv::CompositeConstructOp::create(b, loc, t, parts);
}

// A Function variable of `t` at the top of the enclosing function, for the
// dynamically indexed accesses (OpCompositeExtract needs literal indices).
Value functionVar(OpBuilder& b, Location loc, Operation* at, Type t) {
    auto fn = at->getParentOfType<FunctionOpInterface>();
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(&fn.getFunctionBody().front());
    return spirv::VariableOp::create(b, loc, spirv::PointerType::get(t, spirv::StorageClass::Function),
                                     spirv::StorageClass::Function, Value());
}

struct MatTimesVecLowering : OpConversionPattern<MatTimesVecOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatTimesVecOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOpWithNewOp<spirv::MatrixTimesVectorOp>(op, op.getType(), a.getMatrix(), a.getVector());
        return success();
    }
};

struct VecTimesMatLowering : OpConversionPattern<VecTimesMatOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(VecTimesMatOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOpWithNewOp<spirv::VectorTimesMatrixOp>(op, op.getType(), a.getVector(), a.getMatrix());
        return success();
    }
};

struct MatTimesMatLowering : OpConversionPattern<MatTimesMatOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatTimesMatOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Type t = getTypeConverter()->convertType(op.getType());
        r.replaceOpWithNewOp<spirv::MatrixTimesMatrixOp>(op, t, a.getLhs(), a.getRhs());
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
        Type t = this->getTypeConverter()->convertType(mt);
        const bool lm = isa<MatrixType>(op.getLhs().getType()), rm = isa<MatrixType>(op.getRhs().getType());
        // matrix * scalar (either order) is one instruction.
        if (kind == EW::Mul && lm != rm) {
            r.replaceOpWithNewOp<spirv::MatrixTimesScalarOp>(op, t, lm ? a.getLhs() : a.getRhs(), lm ? a.getRhs() : a.getLhs());
            return success();
        }
        Type colTy = columnType(mt);
        Value ls = lm ? Value() : broadcastTo(r, loc, a.getLhs(), colTy);
        Value rs = rm ? Value() : broadcastTo(r, loc, a.getRhs(), colTy);
        SmallVector<Value> cols;
        for (unsigned c = 0; c < mt.getCols(); ++c) {
            Value x = lm ? colOf(r, loc, a.getLhs(), c) : ls;
            Value y = rm ? colOf(r, loc, a.getRhs(), c) : rs;
            switch (kind) {
                case EW::Add: cols.push_back(spirv::FAddOp::create(r, loc, x, y)); break;
                case EW::Sub: cols.push_back(spirv::FSubOp::create(r, loc, x, y)); break;
                case EW::Mul: cols.push_back(spirv::FMulOp::create(r, loc, x, y)); break;
                case EW::Div: cols.push_back(spirv::FDivOp::create(r, loc, x, y)); break;
            }
        }
        r.replaceOp(op, fromParts(r, loc, t, cols));
        return success();
    }
};

struct MatNegLowering : OpConversionPattern<MatNegOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatNegOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getType();
        SmallVector<Value> cols;
        for (unsigned c = 0; c < mt.getCols(); ++c) cols.push_back(spirv::FNegateOp::create(r, loc, colOf(r, loc, a.getMatrix(), c)));
        r.replaceOp(op, fromParts(r, loc, getTypeConverter()->convertType(mt), cols));
        return success();
    }
};

struct MatTransposeLowering : OpConversionPattern<MatTransposeOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatTransposeOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOpWithNewOp<spirv::TransposeOp>(op, getTypeConverter()->convertType(op.getType()), a.getMatrix());
        return success();
    }
};

// m[row][col] grid of a square matrix (math indexing), and its determinant
// by cofactor expansion along the first row — the same formula and operation
// order as ShaderToLLVM.cpp.
std::vector<std::vector<Value>> grid(OpBuilder& b, Location loc, Value m, unsigned n) {
    std::vector<std::vector<Value>> g(n, std::vector<Value>(n));
    for (unsigned c = 0; c < n; ++c)
        for (unsigned row = 0; row < n; ++row) g[row][c] = elemOf(b, loc, m, c, row);
    return g;
}
Value detGrid(OpBuilder& b, Location loc, const std::vector<std::vector<Value>>& m) {
    unsigned n = m.size();
    if (n == 1) return m[0][0];
    if (n == 2)
        return spirv::FSubOp::create(b, loc, spirv::FMulOp::create(b, loc, m[0][0], m[1][1]),
                                     spirv::FMulOp::create(b, loc, m[0][1], m[1][0]));
    Value acc;
    for (unsigned j = 0; j < n; ++j) {
        std::vector<std::vector<Value>> sub(n - 1, std::vector<Value>(n - 1));
        for (unsigned i = 1; i < n; ++i) {
            unsigned cc = 0;
            for (unsigned k = 0; k < n; ++k) if (k != j) sub[i - 1][cc++] = m[i][k];
        }
        Value term = spirv::FMulOp::create(b, loc, m[0][j], detGrid(b, loc, sub));
        if (j & 1) acc = acc ? Value(spirv::FSubOp::create(b, loc, acc, term)) : Value(spirv::FNegateOp::create(b, loc, term));
        else acc = acc ? Value(spirv::FAddOp::create(b, loc, acc, term)) : term;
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
        Value invDet = spirv::FDivOp::create(r, loc, constLike(r, loc, mt.getElementType(), 1.0), detGrid(r, loc, m));
        SmallVector<Value> cols;
        for (unsigned c = 0; c < n; ++c) {
            SmallVector<Value> comps;
            for (unsigned row = 0; row < n; ++row) {
                std::vector<std::vector<Value>> sub(n - 1, std::vector<Value>(n - 1));
                unsigned ri = 0;
                for (unsigned i = 0; i < n; ++i) {
                    if (i == c) continue;
                    unsigned rj = 0;
                    for (unsigned j = 0; j < n; ++j) if (j != row) sub[ri][rj++] = m[i][j];
                    ri++;
                }
                Value cof = detGrid(r, loc, sub);
                if ((c + row) & 1) cof = spirv::FNegateOp::create(r, loc, cof);
                comps.push_back(spirv::FMulOp::create(r, loc, cof, invDet));
            }
            cols.push_back(fromParts(r, loc, columnType(mt), comps));
        }
        r.replaceOp(op, fromParts(r, loc, getTypeConverter()->convertType(mt), cols));
        return success();
    }
};

struct MatOuterProductLowering : OpConversionPattern<MatOuterProductOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatOuterProductOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getType();
        Type colTy = a.getColumn().getType();
        SmallVector<Value> cols;
        for (unsigned c = 0; c < mt.getCols(); ++c) {
            Value s = spirv::CompositeExtractOp::create(r, loc, a.getRow(), ArrayRef<int32_t>{static_cast<int32_t>(c)});
            cols.push_back(spirv::VectorTimesScalarOp::create(r, loc, colTy, a.getColumn(), s));
        }
        r.replaceOp(op, fromParts(r, loc, getTypeConverter()->convertType(mt), cols));
        return success();
    }
};

// Element read/write of a matrix column or an array element. A literal
// index (the original index is an arith.constant) is OpCompositeExtract /
// OpCompositeInsert; a dynamic one goes through a Function variable and
// OpAccessChain, since composite instructions take literal indices only.
Value extractAt(OpBuilder& b, Location loc, Operation* at, Value agg, Value origIndex, Value index) {
    if (auto ci = getConstantIntValue(origIndex))
        return spirv::CompositeExtractOp::create(b, loc, agg, ArrayRef<int32_t>{static_cast<int32_t>(*ci)});
    Value var = functionVar(b, loc, at, agg.getType());
    spirv::StoreOp::create(b, loc, var, agg);
    Value p = spirv::AccessChainOp::create(b, loc, var, ValueRange{index});
    return spirv::LoadOp::create(b, loc, p);
}
Value insertAt(OpBuilder& b, Location loc, Operation* at, Value agg, Value elem, Value origIndex, Value index) {
    if (auto ci = getConstantIntValue(origIndex))
        return spirv::CompositeInsertOp::create(b, loc, elem, agg, ArrayRef<int32_t>{static_cast<int32_t>(*ci)});
    Value var = functionVar(b, loc, at, agg.getType());
    spirv::StoreOp::create(b, loc, var, agg);
    Value p = spirv::AccessChainOp::create(b, loc, var, ValueRange{index});
    spirv::StoreOp::create(b, loc, p, elem);
    return spirv::LoadOp::create(b, loc, var);
}

struct MatColumnLowering : OpConversionPattern<MatColumnOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatColumnOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, extractAt(r, op.getLoc(), op, a.getMatrix(), op.getIndex(), a.getIndex()));
        return success();
    }
};

struct MatInsertColumnLowering : OpConversionPattern<MatInsertColumnOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatInsertColumnOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, insertAt(r, op.getLoc(), op, a.getMatrix(), a.getColumn(), op.getIndex(), a.getIndex()));
        return success();
    }
};

struct MatConstructLowering : OpConversionPattern<MatConstructOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatConstructOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, fromParts(r, op.getLoc(), getTypeConverter()->convertType(op.getType()), llvm::to_vector(a.getColumns())));
        return success();
    }
};

// mat(s): s on the diagonal, 0 elsewhere.
struct MatSplatLowering : OpConversionPattern<MatSplatOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatSplatOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType mt = op.getType();
        Type et = mt.getElementType();
        Value s = a.getScalar();
        if (s.getType() != et) s = spirv::FConvertOp::create(r, loc, et, s);
        Value zero = constLike(r, loc, et, 0.0);
        SmallVector<Value> cols;
        for (unsigned c = 0; c < mt.getCols(); ++c) {
            SmallVector<Value> comps;
            for (unsigned row = 0; row < mt.getRows(); ++row) comps.push_back(row == c ? s : zero);
            cols.push_back(fromParts(r, loc, columnType(mt), comps));
        }
        r.replaceOp(op, fromParts(r, loc, getTypeConverter()->convertType(mt), cols));
        return success();
    }
};

// matCxR(m): the overlapping top-left block of m, identity elsewhere.
struct MatConvertLowering : OpConversionPattern<MatConvertOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(MatConvertOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Location loc = op.getLoc();
        MatrixType in = op.getMatrix().getType(), out = op.getType();
        Type et = out.getElementType();
        Value zero = constLike(r, loc, et, 0.0), one = constLike(r, loc, et, 1.0);
        SmallVector<Value> cols;
        for (unsigned c = 0; c < out.getCols(); ++c) {
            SmallVector<Value> comps;
            for (unsigned row = 0; row < out.getRows(); ++row) {
                if (c < in.getCols() && row < in.getRows()) comps.push_back(elemOf(r, loc, a.getMatrix(), c, row));
                else comps.push_back(c == row ? one : zero);
            }
            cols.push_back(fromParts(r, loc, columnType(out), comps));
        }
        r.replaceOp(op, fromParts(r, loc, getTypeConverter()->convertType(out), cols));
        return success();
    }
};

// vector.reduction <and>/<or> over a bool vector (the builder's `==` / `!=`
// on vectors and matrices). The stock vector-to-spirv patterns only cover
// arithmetic reductions, and MLIR 22's spirv dialect has no OpAll / OpAny,
// so it is a chain of OpLogicalAnd / OpLogicalOr over the components (what
// the old emitter emitted too).
struct BoolReductionLowering : OpConversionPattern<vector::ReductionOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(vector::ReductionOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        if (!op.getType().isInteger(1) || op.getAcc()) return failure();
        const bool isAnd = op.getKind() == vector::CombiningKind::AND;
        if (!isAnd && op.getKind() != vector::CombiningKind::OR) return failure();
        Location loc = op.getLoc();
        Value v = a.getVector();
        auto n = static_cast<int32_t>(cast<VectorType>(v.getType()).getNumElements());
        Value acc = spirv::CompositeExtractOp::create(r, loc, v, ArrayRef<int32_t>{0});
        for (int32_t i = 1; i < n; ++i) {
            Value e = spirv::CompositeExtractOp::create(r, loc, v, ArrayRef<int32_t>{i});
            acc = isAnd ? Value(spirv::LogicalAndOp::create(r, loc, acc, e)) : Value(spirv::LogicalOrOp::create(r, loc, acc, e));
        }
        r.replaceOp(op, acc);
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Patterns: arrays and structs (value semantics, as on the LLVM side)
// ─────────────────────────────────────────────────────────────────────────────

struct ArrayExtractLowering : OpConversionPattern<ArrayExtractOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ArrayExtractOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, extractAt(r, op.getLoc(), op, a.getArray(), op.getIndex(), a.getIndex()));
        return success();
    }
};

struct ArrayInsertLowering : OpConversionPattern<ArrayInsertOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ArrayInsertOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOp(op, insertAt(r, op.getLoc(), op, a.getArray(), a.getValue(), op.getIndex(), a.getIndex()));
        return success();
    }
};

struct ArrayConstructLowering : OpConversionPattern<ArrayConstructOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(ArrayConstructOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Type t = getTypeConverter()->convertType(op.getType());
        if (!t) return failure();
        r.replaceOp(op, fromParts(r, op.getLoc(), t, llvm::to_vector(a.getElements())));
        return success();
    }
};

struct StructExtractLowering : OpConversionPattern<StructExtractOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(StructExtractOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOpWithNewOp<spirv::CompositeExtractOp>(op, a.getAggregate(), ArrayRef<int32_t>{static_cast<int32_t>(op.getIndex())});
        return success();
    }
};

struct StructInsertLowering : OpConversionPattern<StructInsertOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(StructInsertOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        r.replaceOpWithNewOp<spirv::CompositeInsertOp>(op, a.getValue(), a.getAggregate(),
                                                       ArrayRef<int32_t>{static_cast<int32_t>(op.getIndex())});
        return success();
    }
};

struct StructConstructLowering : OpConversionPattern<StructConstructOp> {
    using OpConversionPattern::OpConversionPattern;
    LogicalResult matchAndRewrite(StructConstructOp op, OpAdaptor a, ConversionPatternRewriter& r) const override {
        Type t = getTypeConverter()->convertType(op.getType());
        if (!t) return failure();
        r.replaceOp(op, fromParts(r, op.getLoc(), t, llvm::to_vector(a.getMembers())));
        return success();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Pre-pass: spirv.module, interface variables, push-constant block
// ─────────────────────────────────────────────────────────────────────────────

// Location slots of a stage variable: a matrix takes one per column, an
// array one per element, everything else one.
uint32_t locationSlots(Type t) {
    if (auto m = dyn_cast<MatrixType>(t)) return m.getCols();
    if (auto a = dyn_cast<ArrayType>(t)) return a.getSize() * locationSlots(a.getElementType());
    return 1;
}

std::optional<spirv::BuiltIn> spirvBuiltin(Builtin b) {
    switch (b) {
        case Builtin::Position: return spirv::BuiltIn::Position;
        case Builtin::FragCoord: return spirv::BuiltIn::FragCoord;
        case Builtin::FragDepth: return spirv::BuiltIn::FragDepth;
        case Builtin::VertexId: return spirv::BuiltIn::VertexIndex;
        case Builtin::InstanceId: return spirv::BuiltIn::InstanceIndex;
        case Builtin::GlobalInvocationId: return spirv::BuiltIn::GlobalInvocationId;
        case Builtin::LocalInvocationId: return spirv::BuiltIn::LocalInvocationId;
        case Builtin::WorkgroupId: return spirv::BuiltIn::WorkgroupId;
        case Builtin::NumWorkgroups: return spirv::BuiltIn::NumWorkgroups;
        case Builtin::LocalInvocationIndex: return spirv::BuiltIn::LocalInvocationIndex;
    }
    return std::nullopt;
}

// Push-constant member layout. Scalars, vectors and matrices follow the old
// emitter exactly (it derived them from the LLVM data layout, where a vec3
// occupies 16 bytes), because the Vulkan hosts fill the block with those
// offsets. Arrays never reach a host; they get std430 rules (element
// alignment, ArrayStride = element size).
struct MemberLayout { uint32_t size = 0, align = 0; Type spirvType; };

// ArrayStride of an SSBO element: scalars and vectors only (what the shaders
// use), a vec3 taking 16 bytes like the old emitter's data layout.
std::optional<uint32_t> ssboStride(Type t) {
    if (isa<FloatType, IntegerType>(t) && t.getIntOrFloatBitWidth() >= 32) return t.getIntOrFloatBitWidth() / 8;
    if (auto vt = dyn_cast<VectorType>(t); vt && vt.getElementTypeBitWidth() >= 32) {
        unsigned n = vt.getNumElements();
        return (n == 3 ? 4 : n) * (vt.getElementTypeBitWidth() / 8);
    }
    return std::nullopt;
}

std::optional<MemberLayout> pushLayout(Type t, const TypeConverter& tc) {
    if (isa<FloatType, IntegerType>(t)) {
        unsigned bytes = t.getIntOrFloatBitWidth() / 8;
        if (bytes < 4) return std::nullopt;  // bool uniforms have no block layout here
        return MemberLayout{bytes, bytes, t};
    }
    if (auto vt = dyn_cast<VectorType>(t)) {
        unsigned es = vt.getElementTypeBitWidth() / 8, n = vt.getNumElements();
        if (es < 4) return std::nullopt;
        uint32_t sz = (n == 3 ? 4 : n) * es;
        return MemberLayout{sz, sz, t};
    }
    if (auto m = dyn_cast<MatrixType>(t)) {
        uint32_t stride = (m.getRows() == 3 ? 4 : m.getRows()) * 4;
        return MemberLayout{m.getCols() * stride, stride, matrixSPIRVType(m)};
    }
    if (auto a = dyn_cast<ArrayType>(t)) {
        auto e = pushLayout(a.getElementType(), tc);
        if (!e || isa<ArrayType>(a.getElementType())) return std::nullopt;
        return MemberLayout{a.getSize() * e->size, e->align, spirv::ArrayType::get(e->spirvType, a.getSize(), e->size)};
    }
    return std::nullopt;
}

struct EntryInfo {
    std::string name;
    Stage stage;
    std::optional<SmallVector<int32_t, 3>> workgroupSize;
    bool writesFragDepth = false;
};

LogicalResult buildInterface(ModuleOp module, spirv::ModuleOp spv, const TypeConverter& tc, Interface& io,
                             EntryInfo& entry) {
    MLIRContext* ctx = module.getContext();
    OpBuilder b(ctx);
    b.setInsertionPointToStart(spv.getBody());
    Location loc = module.getLoc();

    uint32_t inLoc = 0, outLoc = 0;
    // Samplers and storage images share one positional binding counter in
    // declaration order; an explicit layout(binding=N) is used as given and
    // does not advance it (the hosts were written against this rule).
    uint32_t resourceBinding = 0, ssboBinding = 0;
    SmallVector<UniformOp> pushUniforms;
    for (Operation& op : module.getBody()->getOperations()) {
        if (auto in = dyn_cast<InputOp>(&op)) {
            Type t = tc.convertType(in.getType());
            if (!t) return in.emitError("cannot lower input type");
            auto g = spirv::GlobalVariableOp::create(b, in.getLoc(), spirv::PointerType::get(t, spirv::StorageClass::Input),
                                                     in.getSymName());
            if (in.getBuiltin()) {
                auto bi = spirvBuiltin(*in.getBuiltin());
                if (!bi) return in.emitError("builtin has no SPIR-V equivalent");
                g->setAttr("built_in", b.getStringAttr(spirv::stringifyBuiltIn(*bi)));
            } else {
                uint32_t l = in.getLocation() ? *in.getLocation() : inLoc;
                if (!in.getLocation()) inLoc += locationSlots(in.getType());
                g->setAttr("location", b.getI32IntegerAttr(l));
                // Integer fragment inputs cannot be interpolated.
                if (entry.stage == Stage::Fragment && isa<IntegerType>(getElementTypeOrSelf(in.getType())))
                    g->setAttr("flat", b.getUnitAttr());
            }
            io.inputs[in.getSymName()] = g;
        } else if (auto out = dyn_cast<OutputOp>(&op)) {
            Type t = tc.convertType(out.getType());
            if (!t) return out.emitError("cannot lower output type");
            std::optional<spirv::BuiltIn> bi;
            if (out.getBuiltin()) {
                bi = spirvBuiltin(*out.getBuiltin());
                if (!bi) return out.emitError("builtin has no SPIR-V equivalent");
            }
            // A vertex shader's gl_Position goes into a gl_PerVertex block
            // { vec4 Position; float PointSize; }, as glslang emits it, rather
            // than a lone BuiltIn variable. Both are valid, but the PowerVR
            // driver (BXE-2-32, K1) runs vertex shaders ~5 % slower without a
            // PointSize member in the block (IP1 T1.10: ico6/teddy 3-5 % of
            // frame time; a Position-only block is no better). PointSize stays
            // unwritten, which is legal outside point topologies. ClipDistance
            // and CullDistance are left out: they would need capabilities.
            bool perVertex = bi && *bi == spirv::BuiltIn::Position && entry.stage == Stage::Vertex;
            Type varType = t;
            if (perVertex) {
                using MD = spirv::StructType::MemberDecorationInfo;
                auto builtinAttr = [&](spirv::BuiltIn x) { return b.getI32IntegerAttr(static_cast<int32_t>(x)); };
                varType = spirv::StructType::get(
                    {t, b.getF32Type()}, {},
                    {MD(0, spirv::Decoration::BuiltIn, builtinAttr(spirv::BuiltIn::Position)),
                     MD(1, spirv::Decoration::BuiltIn, builtinAttr(spirv::BuiltIn::PointSize))},
                    {spirv::StructType::StructDecorationInfo(spirv::Decoration::Block, UnitAttr::get(ctx))});
            }
            auto g = spirv::GlobalVariableOp::create(
                b, out.getLoc(), spirv::PointerType::get(varType, spirv::StorageClass::Output), out.getSymName());
            if (bi) {
                if (!perVertex) g->setAttr("built_in", b.getStringAttr(spirv::stringifyBuiltIn(*bi)));
                if (*bi == spirv::BuiltIn::FragDepth) entry.writesFragDepth = true;
                if (*bi == spirv::BuiltIn::Position) {
                    io.positionOutput = out.getSymName().str();
                    io.positionInBlock = perVertex;
                }
            } else {
                uint32_t l = out.getLocation() ? *out.getLocation() : outLoc;
                if (!out.getLocation()) outLoc += locationSlots(out.getType());
                g->setAttr("location", b.getI32IntegerAttr(l));
            }
            io.outputs[out.getSymName()] = g;
        } else if (auto u = dyn_cast<UniformOp>(&op)) {
            if (isa<SamplerType, ImageType>(u.getType())) {
                Type t = tc.convertType(u.getType());
                if (!t) return u.emitError("cannot lower sampler/image type");
                uint32_t slot = u.getBinding() ? *u.getBinding() : resourceBinding++;
                auto g = spirv::GlobalVariableOp::create(
                    b, u.getLoc(), spirv::PointerType::get(t, spirv::StorageClass::UniformConstant), u.getSymName(),
                    /*descriptorSet=*/0, slot);
                io.resources[u.getSymName()] = g;
                continue;
            }
            pushUniforms.push_back(u);
        } else if (auto s = dyn_cast<StorageBufferOp>(&op)) {
            // struct { T data[]; } in the StorageBuffer class (SPIR-V 1.3; the
            // old emitter, on 1.0, used Uniform + BufferBlock). ArrayStride is
            // the element size with a vec3 taking 16 bytes, as before; SSBOs
            // keep their own positional binding counter, as before.
            auto stride = ssboStride(s.getType());
            if (!stride) return s.emitError("storage buffer element type has no SPIR-V layout here (scalar/vector only)");
            // No NonWritable for `readonly`: the parser marks a buffer without
            // a qualifier readonly as well (it knows only readonly/writeonly),
            // so the flag is not reliable — see MLIR_PLAN.md §8. NonWritable
            // is only an optimisation hint; leaving it out is always correct.
            Type elem = tc.convertType(s.getType());
            auto block = spirv::StructType::get(
                {spirv::RuntimeArrayType::get(elem, *stride)}, {0}, {},
                {spirv::StructType::StructDecorationInfo(spirv::Decoration::Block, UnitAttr::get(ctx))});
            // The builder stores -1 when the source gave no layout(binding=N).
            int64_t explicitBinding = s.getBindingAttr().getValue().getSExtValue();
            uint32_t slot = explicitBinding >= 0 ? static_cast<uint32_t>(explicitBinding) : ssboBinding++;
            io.ssbos[s.getSymName()] = spirv::GlobalVariableOp::create(
                b, s.getLoc(), spirv::PointerType::get(block, spirv::StorageClass::StorageBuffer), s.getSymName(),
                /*descriptorSet=*/0, slot);
        }
    }

    if (!pushUniforms.empty()) {
        SmallVector<Type> members;
        SmallVector<spirv::StructType::OffsetInfo> offsets;
        SmallVector<spirv::StructType::MemberDecorationInfo> decorations;
        uint32_t offset = 0;
        for (auto [i, u] : llvm::enumerate(pushUniforms)) {
            auto l = pushLayout(u.getType(), tc);
            if (!l) return u.emitError("uniform type has no push-constant layout");
            offset = (offset + l->align - 1) / l->align * l->align;
            members.push_back(l->spirvType);
            offsets.push_back(offset);
            if (isa<MatrixType>(u.getType())) {
                decorations.emplace_back(i, spirv::Decoration::ColMajor, UnitAttr::get(ctx));
                decorations.emplace_back(i, spirv::Decoration::MatrixStride, b.getI32IntegerAttr(l->align));
            }
            io.pushMember[u.getSymName()] = static_cast<int32_t>(i);
            offset += l->size;
        }
        auto block = spirv::StructType::get(members, offsets, decorations,
                                            {spirv::StructType::StructDecorationInfo(spirv::Decoration::Block, UnitAttr::get(ctx))});
        io.pushBlock = spirv::GlobalVariableOp::create(
            b, loc, spirv::PointerType::get(block, spirv::StorageClass::PushConstant), "__push_constants");
    }

    // The discard flag of a fragment shader (Private: one per invocation).
    if (entry.stage == Stage::Fragment &&
        module.walk([](DiscardOp) { return WalkResult::interrupt(); }).wasInterrupted())
        io.discarded = spirv::GlobalVariableOp::create(
            b, loc, spirv::PointerType::get(b.getI1Type(), spirv::StorageClass::Private), "__discarded");

    // Functions move into the spirv.module; the declarations are done with.
    for (Operation& op : llvm::make_early_inc_range(module.getBody()->getOperations())) {
        if (isa<InputOp, OutputOp, UniformOp, StorageBufferOp>(op)) op.erase();
        else if (isa<func::FuncOp>(op)) op.moveBefore(spv.getBody(), spv.getBody()->end());
    }
    return success();
}

// After the conversion: clear the discard flag on entry (after the leading
// OpVariables, which must come first) and, before every return of the entry
// function, kill the invocation if the flag is set:
//   spirv.mlir.selection { BranchConditional %d, ^kill, ^merge
//                          ^kill: spirv.Kill   ^merge: spirv.mlir.merge }
void addDiscardKill(spirv::FuncOp fn, spirv::GlobalVariableOp flag) {
    OpBuilder b(fn.getContext());
    Location loc = fn.getLoc();
    Block& entryBlock = fn.getBody().front();
    auto it = entryBlock.begin();
    while (it != entryBlock.end() && isa<spirv::VariableOp>(*it)) ++it;
    b.setInsertionPoint(&entryBlock, it);
    spirv::StoreOp::create(b, loc, spirv::AddressOfOp::create(b, loc, flag),
                           spirv::ConstantOp::create(b, loc, b.getI1Type(), b.getBoolAttr(false)));

    SmallVector<spirv::ReturnOp> returns;
    fn.walk([&](spirv::ReturnOp r) { returns.push_back(r); });
    for (spirv::ReturnOp ret : returns) {
        Location rl = ret.getLoc();
        b.setInsertionPoint(ret);
        Value d = spirv::LoadOp::create(b, rl, spirv::AddressOfOp::create(b, rl, flag));
        auto sel = spirv::SelectionOp::create(b, rl, spirv::SelectionControl::None);
        Region& body = sel.getBody();
        Block* header = new Block(); body.push_back(header);
        Block* kill = new Block();   body.push_back(kill);
        Block* merge = new Block();  body.push_back(merge);
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToEnd(header);
        spirv::BranchConditionalOp::create(b, rl, d, kill, ValueRange{}, merge, ValueRange{}, std::nullopt);
        b.setInsertionPointToEnd(kill);
        spirv::KillOp::create(b, rl);
        b.setInsertionPointToEnd(merge);
        spirv::MergeOp::create(b, rl);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// The pass
// ─────────────────────────────────────────────────────────────────────────────

struct ConvertShaderToSPIRVPass
    : PassWrapper<ConvertShaderToSPIRVPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertShaderToSPIRVPass)
    StringRef getArgument() const final { return "convert-shader-to-spirv"; }
    StringRef getDescription() const final {
        return "Lower the shader dialect to a Vulkan spirv.module with the old emitter's interface";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<spirv::SPIRVDialect>();
    }

    void runOnOperation() override {
        ModuleOp module = getOperation();
        MLIRContext* ctx = &getContext();

        EntryInfo entry;
        func::FuncOp entryFn;
        for (auto f : module.getOps<func::FuncOp>())
            if (f->hasAttr(kStageAttrName)) { entryFn = f; break; }
        if (!entryFn) {
            module.emitError("no entry point (func.func with shader.stage)");
            return signalPassFailure();
        }
        entry.name = entryFn.getSymName().str();
        entry.stage = cast<StageAttr>(entryFn->getAttr(kStageAttrName)).getValue();
        if (auto wg = entryFn->getAttrOfType<DenseI32ArrayAttr>(kWorkgroupSizeAttrName))
            entry.workgroupSize = SmallVector<int32_t, 3>(wg.asArrayRef());
        entryFn->removeAttr(kStageAttrName);
        entryFn->removeAttr(kWorkgroupSizeAttrName);

        // Vulkan 1.1 hosts: SPIR-V 1.3 at most. spirv-update-vce later trims
        // the version and capabilities to what the module actually uses.
        // The capabilities allowed are the ones the old emitter could emit
        // (the hosts' devices support them); the conversion rejects types
        // that need anything else, e.g. an imageBuffer without ImageBuffer.
        // Float64 is only used by a shader that has `double` (the language
        // allows it, e.g. a 64-bit vertex attribute); such a module needs a
        // device with shaderFloat64, which no animation host requires.
        auto triple = spirv::VerCapExtAttr::get(
            spirv::Version::V_1_3,
            {spirv::Capability::Shader, spirv::Capability::ImageBuffer,
             spirv::Capability::StorageImageReadWithoutFormat, spirv::Capability::StorageImageWriteWithoutFormat,
             spirv::Capability::Float64},
            {}, ctx);
        auto targetEnv = spirv::TargetEnvAttr::get(triple, spirv::getDefaultResourceLimits(ctx));
        module->setAttr(spirv::getTargetEnvAttrName(), targetEnv);

        OpBuilder b(ctx);
        b.setInsertionPointToEnd(module.getBody());
        auto spv = spirv::ModuleOp::create(b, module.getLoc(), spirv::AddressingModel::Logical,
                                           spirv::MemoryModel::GLSL450);

        SPIRVConversionOptions options;
        SPIRVTypeConverter tc(targetEnv, options);
        addShaderTypeConversions(tc);

        Interface io;
        io.stage = entry.stage;
        if (failed(buildInterface(module, spv, tc, io, entry))) return signalPassFailure();

        std::unique_ptr<ConversionTarget> target = SPIRVConversionTarget::get(targetEnv);

        RewritePatternSet patterns(ctx);
        patterns.add<LoadInputLowering, StoreOutputLowering, LoadUniformLowering, TextureLowering,
                     SsboLoadLowering, SsboStoreLowering>(tc, ctx, io);
        patterns.add<BarrierLowering>(tc, ctx);
        patterns.add<DiscardLowering>(tc, ctx, io);
        patterns.add<TextureLodLowering, ImageLoadLowering, ImageStoreLowering>(tc, ctx);
        // Above the stock memref patterns (which are not added anyway) and
        // explicit about the 0-d form.
        patterns.add<AllocaLowering, LoadLowering, StoreLowering>(tc, ctx);
        patterns.add<DirectLowering<FractOp, spirv::GLFractOp>, DirectLowering<SignOp, spirv::GLFSignOp>,
                     DirectLowering<NormalizeOp, spirv::GLNormalizeOp>, DirectLowering<ModOp, spirv::FModOp>,
                     DirectLowering<ReflectOp, spirv::GLReflectOp>, DirectLowering<CrossOp, spirv::GLCrossOp>,
                     DirectLowering<LengthOp, spirv::GLLengthOp>, DirectLowering<DistanceOp, spirv::GLDistanceOp>,
                     DotLowering, StepLowering, SmoothstepLowering, RefractLowering, FaceForwardLowering,
                     MixLowering, ClampLowering>(tc, ctx);
        patterns.add<MatTimesVecLowering, VecTimesMatLowering, MatTimesMatLowering,
                     MatElementwiseLowering<MatAddOp, EW::Add>, MatElementwiseLowering<MatSubOp, EW::Sub>,
                     MatElementwiseLowering<MatMulElemOp, EW::Mul>, MatElementwiseLowering<MatDivOp, EW::Div>,
                     MatNegLowering, MatTransposeLowering, MatDeterminantLowering, MatInverseLowering,
                     MatOuterProductLowering, MatColumnLowering, MatInsertColumnLowering, MatConstructLowering,
                     MatSplatLowering, MatConvertLowering>(tc, ctx);
        patterns.add<ArrayExtractLowering, ArrayInsertLowering, ArrayConstructLowering,
                     StructExtractLowering, StructInsertLowering, StructConstructLowering>(tc, ctx);
        patterns.add<BoolReductionLowering>(tc, ctx, /*benefit=*/2);
        // pow -> plain GLSL.std.450 Pow, ahead of the stock math pattern. That
        // one wraps Pow in negative-base handling (|x|, an integer test of y
        // with FRem/ConvertFToS, the sign from y's parity, two Selects) to give
        // C semantics; the shader language follows GLSL, where pow is
        // undefined for x < 0 (and for x == 0, y <= 0), so the plain op is
        // correct and what glslang emits. The wrapper cost 3-7 % of GPU time
        // on the mesh shaders against the GLSL baseline (IP1 T1.10, PowerVR).
        patterns.add<DirectLowering<math::PowFOp, spirv::GLPowOp>>(tc, ctx, /*benefit=*/2);
        populateBuiltinFuncToSPIRVPatterns(tc, patterns);  // func.func itself
        populateFuncToSPIRVPatterns(tc, patterns);         // call / return
        arith::populateArithToSPIRVPatterns(tc, patterns);
        populateMathToSPIRVPatterns(tc, patterns);
        populateVectorToSPIRVPatterns(tc, patterns);
        ub::populateUBToSPIRVConversionPatterns(tc, patterns);
        ScfToSPIRVContext scfCtx;
        populateSCFToSPIRVPatterns(tc, scfCtx, patterns);

        if (failed(applyFullConversion(spv, *target, std::move(patterns)))) return signalPassFailure();

        // Entry point and execution modes.
        auto fn = spv.lookupSymbol<spirv::FuncOp>(entry.name);
        if (!fn) {
            spv.emitError("entry function was not converted");
            return signalPassFailure();
        }
        if (io.discarded) addDiscardKill(fn, io.discarded);
        SmallVector<Attribute> iface;
        for (auto g : spv.getOps<spirv::GlobalVariableOp>()) {
            auto sc = cast<spirv::PointerType>(g.getType()).getStorageClass();
            if (sc == spirv::StorageClass::Input || sc == spirv::StorageClass::Output)
                iface.push_back(SymbolRefAttr::get(g.getSymNameAttr()));
        }
        b.setInsertionPointToEnd(spv.getBody());
        spirv::ExecutionModel model = entry.stage == Stage::Vertex     ? spirv::ExecutionModel::Vertex
                                      : entry.stage == Stage::Fragment ? spirv::ExecutionModel::Fragment
                                                                       : spirv::ExecutionModel::GLCompute;
        spirv::EntryPointOp::create(b, fn.getLoc(), model, fn, iface);
        if (entry.stage == Stage::Fragment) {
            spirv::ExecutionModeOp::create(b, fn.getLoc(), fn, spirv::ExecutionMode::OriginUpperLeft, {});
            if (entry.writesFragDepth)
                spirv::ExecutionModeOp::create(b, fn.getLoc(), fn, spirv::ExecutionMode::DepthReplacing, {});
        } else if (entry.stage == Stage::Compute) {
            SmallVector<int32_t, 3> wg = entry.workgroupSize.value_or(SmallVector<int32_t, 3>{1, 1, 1});
            spirv::ExecutionModeOp::create(b, fn.getLoc(), fn, spirv::ExecutionMode::LocalSize, wg);
        }
    }
};

// Adds three image capabilities that spirv-update-vce (MLIR 22) does not
// deduce for the storage images this lowering emits; everything else it
// deduces is left as is:
//   StorageImageReadWithoutFormat  — spirv.ImageRead  on a storage image
//                                    (Sampled=2) whose format is Unknown,
//   StorageImageWriteWithoutFormat — spirv.ImageWrite on such an image,
//   ImageBuffer                    — a storage image with Dim=Buffer.
// A sampled image, or a storage image with an explicit format, adds nothing.
// Runs after spirv-update-vce on each spirv.module; a capability the triple
// already lists is not added again.
struct AddImageCapabilitiesPass
    : PassWrapper<AddImageCapabilitiesPass, OperationPass<spirv::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AddImageCapabilitiesPass)
    StringRef getArgument() const final { return "shader-spirv-image-capabilities"; }
    StringRef getDescription() const final {
        return "Add the storage-image capabilities spirv-update-vce does not deduce for format-less storage images";
    }

    static spirv::ImageType storageImage(Type t) {
        auto img = dyn_cast<spirv::ImageType>(t);
        if (!img || img.getSamplerUseInfo() != spirv::ImageSamplerUseInfo::NoSampler) return {};
        return img;
    }
    static bool formatless(Value v) {
        auto img = storageImage(v.getType());
        return img && img.getImageFormat() == spirv::ImageFormat::Unknown;
    }

    void runOnOperation() override {
        spirv::ModuleOp spv = getOperation();
        auto vce = spv.getVceTriple();
        if (!vce) {
            spv.emitError("shader-spirv-image-capabilities needs a vce triple (run spirv-update-vce first)");
            return signalPassFailure();
        }
        llvm::SetVector<spirv::Capability> add;
        spv.walk([&](Operation* op) {
            if (auto rd = dyn_cast<spirv::ImageReadOp>(op)) {
                if (formatless(rd.getImage())) add.insert(spirv::Capability::StorageImageReadWithoutFormat);
            } else if (auto wr = dyn_cast<spirv::ImageWriteOp>(op)) {
                if (formatless(wr.getImage())) add.insert(spirv::Capability::StorageImageWriteWithoutFormat);
            } else if (auto g = dyn_cast<spirv::GlobalVariableOp>(op)) {
                auto ptr = dyn_cast<spirv::PointerType>(g.getType());
                auto img = ptr ? storageImage(ptr.getPointeeType()) : spirv::ImageType();
                if (img && img.getDim() == spirv::Dim::Buffer) add.insert(spirv::Capability::ImageBuffer);
            }
        });
        SmallVector<spirv::Capability> caps(vce->getCapabilities());
        bool changed = false;
        for (spirv::Capability c : add)
            if (!llvm::is_contained(caps, c)) { caps.push_back(c); changed = true; }
        if (!changed) return;
        SmallVector<spirv::Extension> exts(vce->getExtensions());
        spv.setVceTripleAttr(spirv::VerCapExtAttr::get(vce->getVersion(), caps, exts, &getContext()));
    }
};

}  // namespace

std::unique_ptr<Pass> mlir::shader::createConvertShaderToSPIRVPass() {
    return std::make_unique<ConvertShaderToSPIRVPass>();
}

void mlir::shader::registerShaderToSPIRVPass() {
    static PassRegistration<ConvertShaderToSPIRVPass> reg;
    static PassRegistration<AddImageCapabilitiesPass> regCaps;
    (void)reg;
    (void)regCaps;
}

LogicalResult mlir::shader::buildShaderToSPIRVPipeline(PassManager& pm) {
    // Textual so the sequence can be reproduced with shader-opt 1:1.
    //
    // No mem2reg: the SPIR-V lowering needs the structured form (scf →
    // spirv.mlir.loop/selection), and on that form MLIR's promoter treats
    // every use inside a region as blocking. Locals stay Function variables,
    // which is also what glslang emits; the driver's compiler promotes them.
    return parsePassPipeline(
        "canonicalize,inline,symbol-dce,canonicalize,cse,"
        "convert-shader-to-spirv,"
        "spirv.module(canonicalize,spirv-update-vce,shader-spirv-image-capabilities)",
        pm);
}
