// ShaderBuilder.cpp — AST → MLIR. See ShaderBuilder.h for the design.

#include "ShaderBuilder.h"
#include "ShaderDialect.h"

#include "../common/error_utils_fmt.h"
#include "../frontend/ast/ast.h"
#include "../frontend/ast/ast_context.h"
#include "../frontend/ast/type.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Verifier.h>

#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace mlir;
using GTy = const glsl::Type*;

namespace {

// ─────────────────────────────────────────────────────────────────────────────
// AST predicates used to decide where flags and guards are needed
// ─────────────────────────────────────────────────────────────────────────────

using K = ExprAST::Kind;

template <typename Pred>
bool anyNode(const ExprAST* e, Pred pred, bool intoLoops) {
    if (!e) return false;
    if (pred(e)) return true;
    switch (e->getKind()) {
        case K::Block:
            for (auto* s : llvm::cast<BlockExprAST>(e)->Statements)
                if (anyNode(s, pred, intoLoops)) return true;
            return false;
        case K::If: {
            auto* i = llvm::cast<IfExprAST>(e);
            return anyNode(i->ThenExpr, pred, intoLoops) || anyNode(i->ElseExpr, pred, intoLoops);
        }
        case K::While:
            return intoLoops && anyNode(llvm::cast<WhileExprAST>(e)->Body, pred, intoLoops);
        case K::For:
            return intoLoops && anyNode(llvm::cast<ForExprAST>(e)->Body, pred, intoLoops);
        default:
            return false;
    }
}

bool isReturnLike(const ExprAST* e) { return e->getKind() == K::Return || e->getKind() == K::Discard; }
bool containsReturn(const ExprAST* e) { return anyNode(e, isReturnLike, /*intoLoops=*/true); }
bool containsBreak(const ExprAST* body) {
    return anyNode(body, [](const ExprAST* e) { return e->getKind() == K::Break; }, false);
}
bool containsContinue(const ExprAST* body) {
    return anyNode(body, [](const ExprAST* e) { return e->getKind() == K::Continue; }, false);
}
// A statement after which the rest of the enclosing block may not run.
bool mayAbort(const ExprAST* s) {
    if (!s) return false;
    switch (s->getKind()) {
        case K::Return: case K::Discard: case K::Break: case K::Continue: return true;
        case K::Block: case K::If:
            return anyNode(s, [](const ExprAST* e) {
                return e->getKind() == K::Return || e->getKind() == K::Discard ||
                       e->getKind() == K::Break || e->getKind() == K::Continue;
            }, /*intoLoops=*/false) || containsReturn(s);
        case K::While: case K::For:
            return containsReturn(s);  // break/continue inside the loop stay inside it
        default:
            return false;
    }
}

unsigned swizzleIndex(char c) {
    switch (c) {
        case 'x': case 'r': case 's': return 0;
        case 'y': case 'g': case 't': return 1;
        case 'z': case 'b': case 'p': return 2;
        case 'w': case 'a': case 'q': return 3;
        default: return ~0u;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// The builder
// ─────────────────────────────────────────────────────────────────────────────

class ShaderBuilder {
 public:
    ShaderBuilder(MLIRContext& ctx, ASTContext& ast)
        : ctx_(ctx), ast_(ast), b_(&ctx), loc_(UnknownLoc::get(&ctx)) {
        ctx.loadDialect<shader::ShaderDialect, func::FuncDialect, arith::ArithDialect,
                        math::MathDialect, scf::SCFDialect, memref::MemRefDialect,
                        vector::VectorDialect>();
    }

    OwningOpRef<ModuleOp> build(const std::vector<ExprAST*>& program, StringRef name);

 private:
    // ── state ────────────────────────────────────────────────────────────────
    MLIRContext& ctx_;
    ASTContext& ast_;
    OpBuilder b_;
    Location loc_;
    ModuleOp module_;
    bool failed_ = false;

    std::map<std::string, StructDeclExprAST*> structDecls_;
    bool hasEntryPoint_ = false;

    enum class GlobalKind { Input, Output, Uniform, StorageBuffer };
    struct GlobalInfo {
        GlobalKind kind;
        GTy ty;  // value type (element type for an SSBO)
    };
    std::map<std::string, GlobalInfo> globals_;

    struct FuncInfo {
        FunctionAST* ast = nullptr;
        func::FuncOp op;
        GTy ret = nullptr;               // nullptr = void
        std::vector<GTy> params;
        std::vector<uint8_t> dirs;       // 0 in, 1 out, 2 inout
    };
    std::map<std::string, FuncInfo> funcs_;

    struct VarInfo {
        Value mem;    // memref<T>
        GTy ty;
    };
    struct LoopCtx {
        Value brk, cont;  // memref<i1> or null when the body has no break/continue
    };
    struct FnCtx {
        func::FuncOp op;
        Block* entry = nullptr;
        bool isEntryPoint = false;
        std::optional<ShaderStage> stage;
        GTy retTy = nullptr;
        Value retFlag;  // memref<i1>, null when no early return exists
        Value retVal;   // memref<T>, null for void
        std::vector<LoopCtx> loops;
        std::vector<std::map<std::string, VarInfo>> scopes;
        // Entry point outputs: (symbol name, local) written back at the exit.
        std::vector<std::pair<std::string, VarInfo>> outputs;
    };
    FnCtx* fn_ = nullptr;

    // ── diagnostics ──────────────────────────────────────────────────────────
    Value fail(const ExprAST* at, const std::string& msg) {
        logErrorAt(at ? at->loc : SourceLocation{}, msg);
        failed_ = true;
        return Value();
    }
    template <typename... Args>
    Value failf(const ExprAST* at, const char* f, Args&&... args) {
        return fail(at, fmt::format(fmt::runtime(f), std::forward<Args>(args)...));
    }

    // ── types ────────────────────────────────────────────────────────────────
    GTy resolveTypeName(StringRef n);
    Type toMlir(GTy t);
    GTy glslScalarOf(GTy t) { return t->isVector() ? t->elementType() : t; }
    GTy memberType(GTy objTy, StringRef member);
    GTy indexOnce(GTy t);
    int fieldIndex(GTy structTy, StringRef member);
    GTy fieldType(GTy structTy, unsigned i);

    // ── constants / conversions ──────────────────────────────────────────────
    Value constInt(Type t, int64_t v) { return arith::ConstantOp::create(b_, loc_, b_.getIntegerAttr(t, v)); }
    Value constFloat(Type t, double v) { return arith::ConstantOp::create(b_, loc_, b_.getFloatAttr(t, v)); }
    Value constBool(bool v) { return arith::ConstantOp::create(b_, loc_, b_.getBoolAttr(v)); }
    Value i32(int64_t v) { return constInt(b_.getI32Type(), v); }
    Value zeroOf(GTy t);
    Value splatConst(GTy vecTy, double v);
    Value broadcast(Value s, Type vecTy) { return vector::BroadcastOp::create(b_, loc_, vecTy, s); }
    Value convertScalar(Value v, GTy from, GTy to);
    Value convert(Value v, GTy from, GTy to, const ExprAST* at);
    Value toBool(Value v, GTy t, const ExprAST* at);
    Value toIndex(Value i) { return arith::IndexCastOp::create(b_, loc_, b_.getIndexType(), i); }
    Value notI1(Value v) { return arith::XOrIOp::create(b_, loc_, v, constBool(true)); }
    Value andI1(Value a, Value b) { return a ? (b ? arith::AndIOp::create(b_, loc_, a, b) : a) : b; }

    // ── memory helpers ───────────────────────────────────────────────────────
    Value allocaAtEntry(Type elemTy);
    Value load(Value mem) { return memref::LoadOp::create(b_, loc_, mem); }
    void store(Value v, Value mem) { memref::StoreOp::create(b_, loc_, v, mem); }
    Value allocaFlag(bool init) {
        Value m = allocaAtEntry(b_.getI1Type());
        store(constBool(init), m);
        return m;
    }

    // ── scopes ───────────────────────────────────────────────────────────────
    void pushScope() { fn_->scopes.emplace_back(); }
    void popScope() { fn_->scopes.pop_back(); }
    VarInfo* lookupLocal(StringRef name) {
        for (auto it = fn_->scopes.rbegin(); it != fn_->scopes.rend(); ++it)
            if (auto f = it->find(name.str()); f != it->end()) return &f->second;
        return nullptr;
    }
    void bindLocal(StringRef name, VarInfo v) { fn_->scopes.back()[name.str()] = v; }
    GlobalInfo* lookupGlobal(StringRef name) {
        auto it = globals_.find(name.str());
        return it == globals_.end() ? nullptr : &it->second;
    }

    // ── module-level ─────────────────────────────────────────────────────────
    void collectDeclarations(const std::vector<ExprAST*>& program);
    void declareBuiltinVar(StringRef name);
    void emitFunction(FunctionAST* f);

    // ── statements ───────────────────────────────────────────────────────────
    Value liveFlag();
    void emitBlock(ArrayRef<ExprAST*> stmts);
    void emitStmt(ExprAST* s);
    void emitIf(IfExprAST* s);
    void emitLoop(ExprAST* init, ExprAST* cond, ExprAST* body, ExprAST* incr);
    void emitReturn(ReturnStmtAST* s);
    void emitVarDecl(AssignmentExprAST* s);
    void emitArrayDecl(ArrayDeclExprAST* s);
    void emitAssignment(AssignmentExprAST* s);

    // ── lvalues ──────────────────────────────────────────────────────────────
    void storeLValue(ExprAST* target, Value v, GTy vTy);
    void storeMember(ExprAST* obj, StringRef member, Value v, GTy vTy, const ExprAST* at);
    void storeIndex(ExprAST* obj, ExprAST* idx, ExprAST* idx2, Value v, GTy vTy, const ExprAST* at);
    Value insertAtIndex(Value base, GTy baseTy, Value idx, ExprAST* idx2, Value v, GTy vTy,
                        const ExprAST* at);

    // ── expressions ──────────────────────────────────────────────────────────
    Value emit(ExprAST* e);
    Value emitVariable(VariableExprAST* e);
    Value emitUnary(UnaryExprAST* e);
    Value emitBinary(BinaryExprAST* e);
    Value emitMatrixBinary(TokenKind op, Value l, GTy lt, Value r, GTy rt, GTy resTy, const ExprAST* at);
    Value emitTernary(TernaryExprAST* e);
    Value emitMember(MemberAccessExprAST* e);
    Value emitIndex(MatrixAccessExprAST* e);
    Value emitCall(CallExprAST* e);
    Value emitConstructor(CallExprAST* e, GTy ctorTy);
    Value emitBuiltin(CallExprAST* e, ArrayRef<Value> args, ArrayRef<GTy> argTys);
    Value emitIncrDecr(IncrDecrExprAST* e);
    Value emitArrayInit(ArrayInitExprAST* e, GTy arrTy);
    void appendComponents(Value v, GTy t, GTy elemTy, unsigned want, SmallVectorImpl<Value>& out);
    Value swizzle(Value vec, GTy vecTy, StringRef member, const ExprAST* at);
    Value extractDynamic(Value vec, Value idx) {
        return vector::ExtractOp::create(b_, loc_, vec, ArrayRef<OpFoldResult>{toIndex(idx)});
    }
    Value insertDynamic(Value vec, Value elem, Value idx) {
        return vector::InsertOp::create(b_, loc_, elem, vec, ArrayRef<OpFoldResult>{toIndex(idx)});
    }
    Value extractStatic(Value vec, int64_t i) {
        return vector::ExtractOp::create(b_, loc_, vec, ArrayRef<OpFoldResult>{b_.getI64IntegerAttr(i)});
    }
    Value insertStatic(Value vec, Value elem, int64_t i) {
        return vector::InsertOp::create(b_, loc_, elem, vec, ArrayRef<OpFoldResult>{b_.getI64IntegerAttr(i)});
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

GTy ShaderBuilder::resolveTypeName(StringRef n) {
    if (n == "void") return ast_.getVoidTy();
    if (auto lb = n.find('['); lb != StringRef::npos && n.ends_with("]")) {
        StringRef numStr = n.substr(lb + 1, n.size() - lb - 2);
        int cnt = 0;
        if (!numStr.getAsInteger(10, cnt) && cnt > 0)
            if (GTy elem = resolveTypeName(n.substr(0, lb)))
                return ast_.getArrayTy(elem, static_cast<unsigned>(cnt));
        return nullptr;
    }
    using SK = glsl::Type::SamplerKind;
#define BTYPE_SCALAR(Tok, Spelling, GlslKind, LlvmGetter) \
    if (n == Spelling) return ast_.get##GlslKind##Ty();
#define BTYPE_VECTOR(Tok, Spelling, GlslElem, LlvmElem, N) \
    if (n == Spelling) return ast_.getVectorTy(ast_.get##GlslElem##Ty(), N);
#define BTYPE_MATRIX(Tok, Spelling, Cols, Rows) \
    if (n == Spelling) return ast_.getMatrixTy(Cols, Rows);
#define BTYPE_SAMPLER(Tok, Spelling, Kind, Dim, Arrayed, IsImage) \
    if (n == Spelling) return ast_.getSamplerTy(SK::Kind);
#include "../frontend/ast/builtin_types.def"
    if (structDecls_.count(n.str())) return ast_.getStructTy(n);
    return nullptr;
}

Type ShaderBuilder::toMlir(GTy t) {
    using GK = glsl::Type::Kind;
    switch (t->kind()) {
        case GK::Void:   return NoneType::get(&ctx_);
        case GK::Bool:   return b_.getI1Type();
        case GK::Int:
        case GK::Uint:   return b_.getI32Type();
        case GK::Float:  return b_.getF32Type();
        case GK::Double: return b_.getF64Type();
        case GK::Vector: return VectorType::get({static_cast<int64_t>(t->vectorSize())}, toMlir(t->elementType()));
        case GK::Matrix: return shader::MatrixType::get(&ctx_, t->matrixCols(), t->matrixRows(), b_.getF32Type());
        case GK::Array:  return shader::ArrayType::get(&ctx_, t->arraySize(), toMlir(t->arrayElementType()));
        case GK::Sampler: {
            using SK = glsl::Type::SamplerKind;
            switch (t->samplerKind()) {
                case SK::Sampler2D:      return shader::SamplerType::get(&ctx_, shader::SamplerKind::D2);
                case SK::Sampler3D:      return shader::SamplerType::get(&ctx_, shader::SamplerKind::D3);
                case SK::SamplerCube:    return shader::SamplerType::get(&ctx_, shader::SamplerKind::Cube);
                case SK::Sampler2DArray: return shader::SamplerType::get(&ctx_, shader::SamplerKind::D2Array);
                case SK::Image2D:        return shader::ImageType::get(&ctx_, shader::ImageKind::D2);
                case SK::ImageBuffer:    return shader::ImageType::get(&ctx_, shader::ImageKind::Buffer);
            }
            return Type();
        }
        case GK::Struct: {
            auto it = structDecls_.find(t->structName().str());
            SmallVector<Type> members;
            if (it != structDecls_.end())
                for (auto& [fty, fname] : it->second->Fields) {
                    GTy ft = resolveTypeName(fty);
                    if (!ft) return Type();
                    members.push_back(toMlir(ft));
                }
            return shader::StructType::get(&ctx_, t->structName(), members);
        }
    }
    return Type();
}

GTy ShaderBuilder::memberType(GTy objTy, StringRef member) {
    if (!objTy) return nullptr;
    if (objTy->isVector()) {
        if (member.size() == 1) return objTy->elementType();
        if (member.size() >= 2 && member.size() <= 4)
            return ast_.getVectorTy(objTy->elementType(), static_cast<unsigned>(member.size()));
        return nullptr;
    }
    if (objTy->isStruct()) {
        int i = fieldIndex(objTy, member);
        return i < 0 ? nullptr : fieldType(objTy, static_cast<unsigned>(i));
    }
    return nullptr;
}

GTy ShaderBuilder::indexOnce(GTy t) {
    if (!t) return nullptr;
    if (t->isArray()) return t->arrayElementType();
    if (t->isMatrix()) return ast_.getVectorTy(ast_.getFloatTy(), t->matrixRows());
    if (t->isVector()) return t->elementType();
    return nullptr;
}

int ShaderBuilder::fieldIndex(GTy structTy, StringRef member) {
    auto it = structDecls_.find(structTy->structName().str());
    if (it == structDecls_.end()) return -1;
    const auto& fields = it->second->Fields;
    for (size_t i = 0; i < fields.size(); ++i)
        if (fields[i].second == member) return static_cast<int>(i);
    return -1;
}

GTy ShaderBuilder::fieldType(GTy structTy, unsigned i) {
    auto it = structDecls_.find(structTy->structName().str());
    if (it == structDecls_.end() || i >= it->second->Fields.size()) return nullptr;
    return resolveTypeName(it->second->Fields[i].first);
}

// ─────────────────────────────────────────────────────────────────────────────
// Constants and conversions
// ─────────────────────────────────────────────────────────────────────────────

Value ShaderBuilder::splatConst(GTy vecTy, double v) {
    auto vt = cast<VectorType>(toMlir(vecTy));
    Attribute elem = vecTy->elementType()->isFloatingPoint()
                         ? Attribute(b_.getFloatAttr(vt.getElementType(), v))
                         : Attribute(b_.getIntegerAttr(vt.getElementType(), static_cast<int64_t>(v)));
    return arith::ConstantOp::create(b_, loc_, DenseElementsAttr::get(vt, elem));
}

Value ShaderBuilder::zeroOf(GTy t) {
    Type mt = toMlir(t);
    if (t->isBool()) return constBool(false);
    if (t->isIntegral()) return constInt(mt, 0);
    if (t->isFloatingPoint()) return constFloat(mt, 0.0);
    if (t->isVector()) return splatConst(t, 0.0);
    if (t->isMatrix())
        return shader::MatSplatOp::create(b_, loc_, mt, constFloat(b_.getF32Type(), 0.0));
    if (t->isArray()) {
        SmallVector<Value> elems(t->arraySize(), Value());
        Value z = zeroOf(t->arrayElementType());
        for (auto& e : elems) e = z;
        return shader::ArrayConstructOp::create(b_, loc_, mt, elems);
    }
    if (t->isStruct()) {
        SmallVector<Value> members;
        auto st = cast<shader::StructType>(mt);
        for (unsigned i = 0; i < st.getMembers().size(); ++i) members.push_back(zeroOf(fieldType(t, i)));
        return shader::StructConstructOp::create(b_, loc_, mt, members);
    }
    return Value();
}

// Scalar-to-scalar numeric conversion between GLSL scalar kinds. `from`/`to`
// are the *scalar* kinds; the value may be a vector of them.
Value ShaderBuilder::convertScalar(Value v, GTy from, GTy to) {
    if (from == to) return v;
    Type dst = toMlir(to);
    if (auto vt = dyn_cast<VectorType>(v.getType())) dst = VectorType::get(vt.getShape(), dst);

    const bool fromInt = from->isIntegral() || from->isBool();
    const bool fromUns = from->isUint() || from->isBool();
    if (to->isBool()) {
        Value zero = zeroOf(from);
        if (isa<VectorType>(v.getType())) zero = broadcast(zero, v.getType());
        return from->isFloatingPoint()
                   ? Value(arith::CmpFOp::create(b_, loc_, arith::CmpFPredicate::UNE, v, zero))
                   : Value(arith::CmpIOp::create(b_, loc_, arith::CmpIPredicate::ne, v, zero));
    }
    if (to->isFloatingPoint()) {
        if (fromInt)
            return fromUns ? Value(arith::UIToFPOp::create(b_, loc_, dst, v))
                           : Value(arith::SIToFPOp::create(b_, loc_, dst, v));
        if (from->isFloat() && to->isDouble()) return arith::ExtFOp::create(b_, loc_, dst, v);
        if (from->isDouble() && to->isFloat()) return arith::TruncFOp::create(b_, loc_, dst, v);
        return v;
    }
    // integer target (int / uint share i32)
    if (from->isFloatingPoint())
        return to->isUint() ? Value(arith::FPToUIOp::create(b_, loc_, dst, v))
                            : Value(arith::FPToSIOp::create(b_, loc_, dst, v));
    if (from->isBool()) return arith::ExtUIOp::create(b_, loc_, dst, v);
    return v;  // int <-> uint: same bits
}

Value ShaderBuilder::convert(Value v, GTy from, GTy to, const ExprAST* at) {
    if (!v || !from || !to || from == to) return v;
    if (to->isVector()) {
        if (from->isVector()) {
            if (from->vectorSize() != to->vectorSize())
                return failf(at, "cannot convert '{}' to '{}'", from->toString(), to->toString());
            return convertScalar(v, from->elementType(), to->elementType());
        }
        if (from->isScalar()) {
            Value s = convertScalar(v, from, to->elementType());
            return broadcast(s, toMlir(to));
        }
        return failf(at, "cannot convert '{}' to '{}'", from->toString(), to->toString());
    }
    if (to->isScalar() && from->isScalar()) return convertScalar(v, from, to);
    if (to->isMatrix() && from->isMatrix()) {
        if (from->matrixCols() == to->matrixCols() && from->matrixRows() == to->matrixRows()) return v;
        return shader::MatConvertOp::create(b_, loc_, toMlir(to), v);
    }
    return failf(at, "cannot convert '{}' to '{}'", from->toString(), to->toString());
}

Value ShaderBuilder::toBool(Value v, GTy t, const ExprAST* at) {
    if (!v) return v;
    if (t && t->isBool()) return v;
    if (t && t->isScalar()) return convertScalar(v, t, ast_.getBoolTy());
    return fail(at, "condition must be a scalar");
}

Value ShaderBuilder::allocaAtEntry(Type elemTy) {
    OpBuilder::InsertionGuard g(b_);
    b_.setInsertionPointToStart(fn_->entry);
    return memref::AllocaOp::create(b_, loc_, MemRefType::get({}, elemTy));
}

// ─────────────────────────────────────────────────────────────────────────────
// Module level
// ─────────────────────────────────────────────────────────────────────────────

OwningOpRef<ModuleOp> ShaderBuilder::build(const std::vector<ExprAST*>& program, StringRef name) {
    module_ = ModuleOp::create(loc_, name);
    b_.setInsertionPointToEnd(module_.getBody());

    collectDeclarations(program);
    if (failed_) return nullptr;

    for (auto* n : program) {
        if (auto* f = llvm::dyn_cast_or_null<FunctionAST>(n)) emitFunction(f);
        if (failed_) return nullptr;
    }

    if (failed(verify(module_))) {
        failed_ = true;
        return nullptr;
    }
    return OwningOpRef<ModuleOp>(module_);
}

void ShaderBuilder::collectDeclarations(const std::vector<ExprAST*>& program) {
    // Struct names first so field types can reference each other.
    for (auto* n : program) {
        if (auto* sd = llvm::dyn_cast_or_null<StructDeclExprAST>(n)) structDecls_[sd->Name] = sd;
        if (auto* f = llvm::dyn_cast_or_null<FunctionAST>(n); f && f->Attrs.isEntry) hasEntryPoint_ = true;
    }

    auto symName = [&](const std::string& s) { return b_.getStringAttr(s); };
    auto i32Attr = [&](int v) { return b_.getI32IntegerAttr(v); };

    for (auto* n : program) {
        if (!n) continue;
        switch (n->getKind()) {
            case K::StageVarDecl: {
                auto* s = llvm::cast<StageVarDeclAST>(n);
                GTy t = resolveTypeName(s->TypeName);
                if (!t) { fail(s, fmt::format("unknown type '{}'", s->TypeName)); break; }
                IntegerAttr locAttr = s->location >= 0 ? i32Attr(s->location) : IntegerAttr();
                if (s->isInput)
                    shader::InputOp::create(b_, loc_, symName(s->Name), TypeAttr::get(toMlir(t)), locAttr,
                                            shader::BuiltinAttr());
                else
                    shader::OutputOp::create(b_, loc_, symName(s->Name), TypeAttr::get(toMlir(t)), locAttr,
                                             shader::BuiltinAttr());
                globals_[s->Name] = {s->isInput ? GlobalKind::Input : GlobalKind::Output, t};
                break;
            }
            case K::UniformDecl: {
                auto* u = llvm::cast<UniformDeclExprAST>(n);
                GTy t = resolveTypeName(u->TypeName);
                if (!t) { fail(u, fmt::format("unknown type '{}'", u->TypeName)); break; }
                shader::UniformOp::create(b_, loc_, symName(u->Name), TypeAttr::get(toMlir(t)),
                                          u->binding >= 0 ? i32Attr(u->binding) : IntegerAttr());
                globals_[u->Name] = {GlobalKind::Uniform, t};
                break;
            }
            case K::UniformArrayDecl: {
                auto* u = llvm::cast<UniformArrayDeclExprAST>(n);
                GTy e = resolveTypeName(u->TypeName);
                if (!e) { fail(u, fmt::format("unknown type '{}'", u->TypeName)); break; }
                GTy t = ast_.getArrayTy(e, static_cast<unsigned>(u->Size));
                shader::UniformOp::create(b_, loc_, symName(u->Name), TypeAttr::get(toMlir(t)),
                                          u->binding >= 0 ? i32Attr(u->binding) : IntegerAttr());
                globals_[u->Name] = {GlobalKind::Uniform, t};
                break;
            }
            case K::StorageBufferDecl: {
                auto* s = llvm::cast<StorageBufferDeclAST>(n);
                GTy e = resolveTypeName(s->ElemType);
                if (!e) { fail(s, fmt::format("unknown type '{}'", s->ElemType)); break; }
                shader::StorageBufferOp::create(b_, loc_, symName(s->Name), TypeAttr::get(toMlir(e)),
                                                i32Attr(s->binding),
                                                s->isReadOnly ? b_.getUnitAttr() : UnitAttr());
                globals_[s->Name] = {GlobalKind::StorageBuffer, e};
                break;
            }
            case K::Function: {
                auto* f = llvm::cast<FunctionAST>(n);
                FuncInfo fi;
                fi.ast = f;
                GTy rt = resolveTypeName(f->Proto->RetType);
                if (!rt) { fail(f, fmt::format("unknown return type '{}'", f->Proto->RetType)); break; }
                fi.ret = rt->isVoid() ? nullptr : rt;
                for (size_t i = 0; i < f->Proto->Args.size(); ++i) {
                    GTy pt = resolveTypeName(f->Proto->Args[i].first);
                    if (!pt) { fail(f, fmt::format("unknown parameter type '{}'", f->Proto->Args[i].first)); break; }
                    fi.params.push_back(pt);
                    fi.dirs.push_back(i < f->Proto->ArgDir.size() ? f->Proto->ArgDir[i] : 0);
                }
                funcs_[f->Proto->Name] = fi;
                break;
            }
            default:
                break;
        }
    }
}

// gl_* variables are declared on first use, as module-level symbols carrying
// the `builtin` attribute.
void ShaderBuilder::declareBuiltinVar(StringRef name) {
    if (globals_.count(name.str())) return;
    struct Spec { const char* name; shader::Builtin b; bool input; GTy ty; };
    GTy vec4 = ast_.getVec4Ty();
    GTy uvec3 = ast_.getVectorTy(ast_.getUintTy(), 3);
    const Spec specs[] = {
        {"gl_Position",           shader::Builtin::Position,           false, vec4},
        {"gl_FragCoord",          shader::Builtin::FragCoord,          true,  vec4},
        {"gl_FragDepth",          shader::Builtin::FragDepth,          false, ast_.getFloatTy()},
        {"gl_VertexID",           shader::Builtin::VertexId,           true,  ast_.getIntTy()},
        {"gl_InstanceID",         shader::Builtin::InstanceId,         true,  ast_.getIntTy()},
        {"gl_GlobalInvocationID", shader::Builtin::GlobalInvocationId, true,  uvec3},
        {"gl_LocalInvocationID",  shader::Builtin::LocalInvocationId,  true,  uvec3},
        {"gl_WorkGroupID",        shader::Builtin::WorkgroupId,        true,  uvec3},
        {"gl_NumWorkgroups",      shader::Builtin::NumWorkgroups,      true,  uvec3},
        {"gl_LocalInvocationIndex", shader::Builtin::LocalInvocationIndex, true, ast_.getUintTy()},
    };
    for (const Spec& s : specs) {
        if (name != s.name) continue;
        OpBuilder::InsertionGuard g(b_);
        b_.setInsertionPointToStart(module_.getBody());
        auto attr = shader::BuiltinAttr::get(&ctx_, s.b);
        if (s.input)
            shader::InputOp::create(b_, loc_, b_.getStringAttr(s.name), TypeAttr::get(toMlir(s.ty)),
                                    IntegerAttr(), attr);
        else
            shader::OutputOp::create(b_, loc_, b_.getStringAttr(s.name), TypeAttr::get(toMlir(s.ty)),
                                     IntegerAttr(), attr);
        globals_[s.name] = {s.input ? GlobalKind::Input : GlobalKind::Output, s.ty};
        return;
    }
}

void ShaderBuilder::emitFunction(FunctionAST* f) {
    FuncInfo& fi = funcs_[f->Proto->Name];
    FnCtx ctx;
    fn_ = &ctx;
    ctx.isEntryPoint = f->Attrs.isEntry;
    ctx.stage = f->Attrs.stage;
    ctx.retTy = fi.ret;

    // Signature: in → by value, out/inout → memref<T>.
    SmallVector<Type> paramTys;
    for (size_t i = 0; i < fi.params.size(); ++i) {
        Type t = toMlir(fi.params[i]);
        paramTys.push_back(fi.dirs[i] ? Type(MemRefType::get({}, t)) : t);
    }
    SmallVector<Type> resTys;
    if (fi.ret) resTys.push_back(toMlir(fi.ret));

    b_.setInsertionPointToEnd(module_.getBody());
    auto fnOp = func::FuncOp::create(b_, loc_, f->Proto->Name, b_.getFunctionType(paramTys, resTys));
    fi.op = fnOp;
    ctx.op = fnOp;
    // In a module with an entry point every other function is inlined into it
    // and then dropped by symbol-dce; library modules keep theirs public.
    if (!ctx.isEntryPoint && hasEntryPoint_) fnOp.setPrivate();
    if (ctx.isEntryPoint && ctx.stage) {
        shader::Stage st = *ctx.stage == ShaderStage::Vertex     ? shader::Stage::Vertex
                           : *ctx.stage == ShaderStage::Fragment ? shader::Stage::Fragment
                                                                 : shader::Stage::Compute;
        fnOp->setAttr(shader::kStageAttrName, shader::StageAttr::get(&ctx_, st));
        if (f->Attrs.workgroupSize) {
            auto& ws = *f->Attrs.workgroupSize;
            fnOp->setAttr(shader::kWorkgroupSizeAttrName,
                          b_.getDenseI32ArrayAttr({static_cast<int32_t>(ws[0]), static_cast<int32_t>(ws[1]),
                                                   static_cast<int32_t>(ws[2])}));
        }
    }

    ctx.entry = fnOp.addEntryBlock();
    b_.setInsertionPointToStart(ctx.entry);
    pushScope();

    // Parameters: by-value ones get a local so they are assignable.
    for (size_t i = 0; i < fi.params.size(); ++i) {
        Value arg = ctx.entry->getArgument(i);
        if (fi.dirs[i]) {
            bindLocal(f->Proto->Args[i].second, {arg, fi.params[i]});
        } else {
            Value m = allocaAtEntry(toMlir(fi.params[i]));
            store(arg, m);
            bindLocal(f->Proto->Args[i].second, {m, fi.params[i]});
        }
    }

    // Return machinery. A single tail `return` needs no flag.
    const bool anyReturn = containsReturn(f->Body);
    bool tailOnly = false;
    if (auto* blk = llvm::dyn_cast_or_null<BlockExprAST>(f->Body); blk && !blk->Statements.empty()) {
        unsigned count = 0;
        std::function<void(const ExprAST*)> countReturns = [&](const ExprAST* e) {
            if (!e) return;
            if (isReturnLike(e)) ++count;
            if (auto* bb = llvm::dyn_cast<BlockExprAST>(e)) for (auto* s : bb->Statements) countReturns(s);
            else if (auto* i = llvm::dyn_cast<IfExprAST>(e)) { countReturns(i->ThenExpr); countReturns(i->ElseExpr); }
            else if (auto* w = llvm::dyn_cast<WhileExprAST>(e)) countReturns(w->Body);
            else if (auto* fo = llvm::dyn_cast<ForExprAST>(e)) countReturns(fo->Body);
        };
        countReturns(blk);
        tailOnly = count == 1 && blk->Statements.back()->getKind() == K::Return;
    }
    if (anyReturn && !tailOnly) ctx.retFlag = allocaFlag(false);
    if (fi.ret) ctx.retVal = allocaAtEntry(toMlir(fi.ret));

    // Entry point outputs become zero-initialised locals, written back at exit.
    if (ctx.isEntryPoint) {
        for (auto& [name, g] : globals_) {
            if (g.kind != GlobalKind::Output) continue;
            Value m = allocaAtEntry(toMlir(g.ty));
            store(zeroOf(g.ty), m);
            ctx.outputs.push_back({name, {m, g.ty}});
        }
    }

    if (auto* blk = llvm::dyn_cast_or_null<BlockExprAST>(f->Body)) emitBlock(blk->Statements);
    else if (f->Body) emitStmt(f->Body);
    if (failed_) { fn_ = nullptr; return; }

    // Single exit.
    b_.setInsertionPointToEnd(&fnOp.getBody().back());
    if (ctx.isEntryPoint) {
        for (auto& [name, var] : ctx.outputs)
            shader::StoreOutputOp::create(b_, loc_, FlatSymbolRefAttr::get(&ctx_, name), load(var.mem));
        // Builtin outputs declared during the body (gl_Position) were added to
        // globals_ after the output locals were created; they are in outputs
        // only if declared before. Handle the late ones: see emitVariable.
    }
    if (fi.ret) {
        if (!anyReturn) fail(f, fmt::format("function '{}' must return a value", f->Proto->Name));
        func::ReturnOp::create(b_, loc_, ValueRange{load(ctx.retVal)});
    } else {
        func::ReturnOp::create(b_, loc_, ValueRange{});
    }
    popScope();
    fn_ = nullptr;
}

// ─────────────────────────────────────────────────────────────────────────────
// Statements
// ─────────────────────────────────────────────────────────────────────────────

// i1 that is true while the current straight-line code is still live, or null
// when nothing can have aborted it.
Value ShaderBuilder::liveFlag() {
    Value live;
    if (fn_->retFlag) live = andI1(live, notI1(load(fn_->retFlag)));
    if (!fn_->loops.empty()) {
        const LoopCtx& lc = fn_->loops.back();
        if (lc.brk) live = andI1(live, notI1(load(lc.brk)));
        if (lc.cont) live = andI1(live, notI1(load(lc.cont)));
    }
    return live;
}

void ShaderBuilder::emitBlock(ArrayRef<ExprAST*> stmts) {
    for (size_t i = 0; i < stmts.size(); ++i) {
        emitStmt(stmts[i]);
        if (failed_) return;
        if (i + 1 < stmts.size() && mayAbort(stmts[i])) {
            Value live = liveFlag();
            if (!live) continue;  // nothing to guard on (should not happen)
            auto ifOp = scf::IfOp::create(b_, loc_, TypeRange{}, live, /*addThenBlock=*/true,
                                          /*addElseBlock=*/false);
            Block* then = ifOp.thenBlock();
            if (!then->empty() && then->back().hasTrait<OpTrait::IsTerminator>()) then->back().erase();
            b_.setInsertionPointToEnd(then);
            emitBlock(stmts.drop_front(i + 1));
            if (failed_) return;
            scf::YieldOp::create(b_, loc_);
            b_.setInsertionPointAfter(ifOp);
            return;
        }
    }
}

void ShaderBuilder::emitStmt(ExprAST* s) {
    if (!s || failed_) return;
    switch (s->getKind()) {
        case K::Block: {
            pushScope();
            emitBlock(llvm::cast<BlockExprAST>(s)->Statements);
            popScope();
            return;
        }
        case K::Assignment: {
            auto* a = llvm::cast<AssignmentExprAST>(s);
            if (a->VarType.empty()) emitAssignment(a); else emitVarDecl(a);
            return;
        }
        case K::ArrayDecl: emitArrayDecl(llvm::cast<ArrayDeclExprAST>(s)); return;
        case K::MemberAssignment: {
            auto* m = llvm::cast<MemberAssignmentExprAST>(s);
            Value v = emit(m->Init);
            if (!v) return;
            storeMember(m->Object, m->Member, v, m->Init->getType(), m);
            return;
        }
        case K::MatrixAssignment: {
            auto* m = llvm::cast<MatrixAssignmentExprAST>(s);
            Value v = emit(m->RHS);
            if (!v) return;
            storeIndex(m->Object, m->Index, m->Index2, v, m->RHS->getType(), m);
            return;
        }
        case K::If: emitIf(llvm::cast<IfExprAST>(s)); return;
        case K::While: {
            auto* w = llvm::cast<WhileExprAST>(s);
            emitLoop(nullptr, w->Condition, w->Body, nullptr);
            return;
        }
        case K::For: {
            auto* f = llvm::cast<ForExprAST>(s);
            pushScope();
            emitLoop(f->Init, f->Condition, f->Body, f->Increment);
            popScope();
            return;
        }
        case K::Return: emitReturn(llvm::cast<ReturnStmtAST>(s)); return;
        case K::Break: {
            if (fn_->loops.empty() || !fn_->loops.back().brk) { fail(s, "break outside of a loop"); return; }
            store(constBool(true), fn_->loops.back().brk);
            return;
        }
        case K::Continue: {
            if (fn_->loops.empty() || !fn_->loops.back().cont) { fail(s, "continue outside of a loop"); return; }
            store(constBool(true), fn_->loops.back().cont);
            return;
        }
        case K::Discard: {
            shader::DiscardOp::create(b_, loc_);
            if (fn_->retFlag) store(constBool(true), fn_->retFlag);
            return;
        }
        case K::StructDecl:
        case K::Prototype:
            return;
        default:
            emit(s);  // expression statement (call, ++/--, ...)
            return;
    }
}

void ShaderBuilder::emitIf(IfExprAST* s) {
    Value c = toBool(emit(s->Condition), s->Condition->getType(), s->Condition);
    if (!c) return;
    auto ifOp = scf::IfOp::create(b_, loc_, TypeRange{}, c, /*addThenBlock=*/true,
                                  /*addElseBlock=*/s->ElseExpr != nullptr);
    auto fill = [&](Block* blk, ExprAST* body) {
        if (!blk->empty() && blk->back().hasTrait<OpTrait::IsTerminator>()) blk->back().erase();
        b_.setInsertionPointToEnd(blk);
        pushScope();
        if (auto* bb = llvm::dyn_cast<BlockExprAST>(body)) emitBlock(bb->Statements);
        else emitStmt(body);
        popScope();
        if (!failed_) scf::YieldOp::create(b_, loc_);
    };
    fill(ifOp.thenBlock(), s->ThenExpr);
    if (s->ElseExpr && !failed_) fill(ifOp.elseBlock(), s->ElseExpr);
    b_.setInsertionPointAfter(ifOp);
}

// while / for as scf.while. Flags make break/continue/return structured:
//   cond:  user condition && !brk && !ret
//   body:  cont = false; statements (guarded after any break/continue/return);
//          increment unless brk/ret
void ShaderBuilder::emitLoop(ExprAST* init, ExprAST* cond, ExprAST* body, ExprAST* incr) {
    if (init) { emitStmt(init); if (failed_) return; }
    LoopCtx lc;
    if (containsBreak(body)) lc.brk = allocaFlag(false);
    if (containsContinue(body)) lc.cont = allocaFlag(false);

    auto whileOp = scf::WhileOp::create(b_, loc_, TypeRange{}, ValueRange{});
    // before: condition
    Block* before = b_.createBlock(&whileOp.getBefore());
    b_.setInsertionPointToStart(before);
    Value c = cond ? toBool(emit(cond), cond->getType(), cond) : constBool(true);
    if (failed_) return;
    if (lc.brk) c = andI1(c, notI1(load(lc.brk)));
    if (fn_->retFlag) c = andI1(c, notI1(load(fn_->retFlag)));
    scf::ConditionOp::create(b_, loc_, c, ValueRange{});
    // after: body
    Block* after = b_.createBlock(&whileOp.getAfter());
    b_.setInsertionPointToStart(after);
    if (lc.cont) store(constBool(false), lc.cont);
    fn_->loops.push_back(lc);
    pushScope();
    if (auto* bb = llvm::dyn_cast_or_null<BlockExprAST>(body)) emitBlock(bb->Statements);
    else if (body) emitStmt(body);
    popScope();
    fn_->loops.pop_back();
    if (failed_) return;
    if (incr) {
        Value guard;
        if (lc.brk) guard = andI1(guard, notI1(load(lc.brk)));
        if (fn_->retFlag) guard = andI1(guard, notI1(load(fn_->retFlag)));
        if (guard) {
            auto g = scf::IfOp::create(b_, loc_, TypeRange{}, guard, true, false);
            Block* then = g.thenBlock();
            if (!then->empty() && then->back().hasTrait<OpTrait::IsTerminator>()) then->back().erase();
            b_.setInsertionPointToEnd(then);
            emitStmt(incr);
            if (failed_) return;
            scf::YieldOp::create(b_, loc_);
            b_.setInsertionPointAfter(g);
        } else {
            emitStmt(incr);
            if (failed_) return;
        }
    }
    scf::YieldOp::create(b_, loc_);
    b_.setInsertionPointAfter(whileOp);
}

void ShaderBuilder::emitReturn(ReturnStmtAST* s) {
    if (fn_->retTy) {
        if (!s->Expr) { fail(s, "non-void function must return a value"); return; }
        Value v = emit(s->Expr);
        if (!v) return;
        v = convert(v, s->Expr->getType(), fn_->retTy, s);
        if (!v) return;
        store(v, fn_->retVal);
    } else if (s->Expr) {
        fail(s, "cannot return a value from a void function");
        return;
    }
    if (fn_->retFlag) store(constBool(true), fn_->retFlag);
}

void ShaderBuilder::emitVarDecl(AssignmentExprAST* s) {
    GTy t = resolveTypeName(s->VarType);
    if (!t) { fail(s, fmt::format("unknown type '{}'", s->VarType)); return; }
    Value init = s->Init ? emit(s->Init) : zeroOf(t);
    if (!init) return;
    if (s->Init) init = convert(init, s->Init->getType(), t, s);
    if (!init) return;
    Value m = allocaAtEntry(toMlir(t));
    store(init, m);
    bindLocal(s->VarName, {m, t});
}

void ShaderBuilder::emitArrayDecl(ArrayDeclExprAST* s) {
    GTy e = resolveTypeName(s->ElementType);
    if (!e) { fail(s, fmt::format("unknown type '{}'", s->ElementType)); return; }
    GTy t = ast_.getArrayTy(e, static_cast<unsigned>(s->Size));
    Value init;
    if (auto* ai = llvm::dyn_cast_or_null<ArrayInitExprAST>(s->Init)) init = emitArrayInit(ai, t);
    else init = zeroOf(t);
    if (!init) return;
    Value m = allocaAtEntry(toMlir(t));
    store(init, m);
    bindLocal(s->Name, {m, t});
}

void ShaderBuilder::emitAssignment(AssignmentExprAST* s) {
    Value v = emit(s->Init);
    if (!v) return;
    if (VarInfo* var = lookupLocal(s->VarName)) {
        v = convert(v, s->Init->getType(), var->ty, s);
        if (v) store(v, var->mem);
        return;
    }
    if (GlobalInfo* g = lookupGlobal(s->VarName)) {
        if (g->kind == GlobalKind::Output && fn_->isEntryPoint) {
            for (auto& [name, var] : fn_->outputs)
                if (name == s->VarName) {
                    v = convert(v, s->Init->getType(), var.ty, s);
                    if (v) store(v, var.mem);
                    return;
                }
        }
        fail(s, fmt::format("'{}' is not assignable", s->VarName));
        return;
    }
    // gl_Position / gl_FragDepth: declare on first write.
    declareBuiltinVar(s->VarName);
    if (GlobalInfo* g = lookupGlobal(s->VarName); g && g->kind == GlobalKind::Output) {
        Value m = allocaAtEntry(toMlir(g->ty));
        {
            OpBuilder::InsertionGuard guard(b_);
            b_.setInsertionPointAfterValue(m);
            store(zeroOf(g->ty), m);
        }
        fn_->outputs.push_back({s->VarName, {m, g->ty}});
        v = convert(v, s->Init->getType(), g->ty, s);
        if (v) store(v, m);
        return;
    }
    fail(s, fmt::format("undefined variable '{}'", s->VarName));
}

// ─────────────────────────────────────────────────────────────────────────────
// L-values: functional read-modify-write up the access chain
// ─────────────────────────────────────────────────────────────────────────────

void ShaderBuilder::storeLValue(ExprAST* target, Value v, GTy vTy) {
    if (auto* var = llvm::dyn_cast<VariableExprAST>(target)) {
        AssignmentExprAST tmp("", var->Name, nullptr);
        tmp.loc = target->loc;
        // Reuse the assignment path with an already-emitted value.
        if (VarInfo* lv = lookupLocal(var->Name)) {
            Value c = convert(v, vTy, lv->ty, target);
            if (c) store(c, lv->mem);
            return;
        }
        for (auto& [name, out] : fn_->outputs)
            if (name == var->Name) {
                Value c = convert(v, vTy, out.ty, target);
                if (c) store(c, out.mem);
                return;
            }
        fail(target, fmt::format("'{}' is not assignable", var->Name));
        return;
    }
    if (auto* mem = llvm::dyn_cast<MemberAccessExprAST>(target)) {
        storeMember(mem->Object, mem->Member, v, vTy, target);
        return;
    }
    if (auto* idx = llvm::dyn_cast<MatrixAccessExprAST>(target)) {
        storeIndex(idx->Object, idx->Index, idx->Index2, v, vTy, target);
        return;
    }
    fail(target, "expression is not assignable");
}

void ShaderBuilder::storeMember(ExprAST* obj, StringRef member, Value v, GTy vTy, const ExprAST* at) {
    GTy objTy = obj->getType();
    if (!objTy) { fail(at, "untyped member target"); return; }
    Value base = emit(obj);
    if (!base) return;
    Value nb;
    if (objTy->isVector()) {
        GTy elemTy = objTy->elementType();
        if (member.size() == 1) {
            unsigned i = swizzleIndex(member[0]);
            if (i == ~0u || i >= objTy->vectorSize()) { fail(at, "invalid swizzle"); return; }
            Value s = convert(v, vTy, elemTy, at);
            if (!s) return;
            nb = insertStatic(base, s, i);
        } else {
            GTy target = ast_.getVectorTy(elemTy, static_cast<unsigned>(member.size()));
            Value rv = convert(v, vTy, target, at);
            if (!rv) return;
            nb = base;
            for (size_t k = 0; k < member.size(); ++k) {
                unsigned i = swizzleIndex(member[k]);
                if (i == ~0u || i >= objTy->vectorSize()) { fail(at, "invalid swizzle"); return; }
                nb = insertStatic(nb, extractStatic(rv, k), i);
            }
        }
    } else if (objTy->isStruct()) {
        int fi = fieldIndex(objTy, member);
        if (fi < 0) { fail(at, fmt::format("struct has no field '{}'", member.str())); return; }
        Value c = convert(v, vTy, fieldType(objTy, fi), at);
        if (!c) return;
        nb = shader::StructInsertOp::create(b_, loc_, c, base, b_.getI32IntegerAttr(fi));
    } else {
        fail(at, "member assignment on a non-vector, non-struct value");
        return;
    }
    storeLValue(obj, nb, objTy);
}

// base[idx] (= v)  or  base[idx][idx2] (= v), returning the updated base.
Value ShaderBuilder::insertAtIndex(Value base, GTy baseTy, Value idx, ExprAST* idx2, Value v, GTy vTy,
                                   const ExprAST* at) {
    if (baseTy->isArray()) {
        GTy elemTy = baseTy->arrayElementType();
        Value elem;
        if (idx2) {
            Value old = shader::ArrayExtractOp::create(b_, loc_, toMlir(elemTy), base, idx);
            Value j = emit(idx2);
            if (!j) return Value();
            elem = insertAtIndex(old, elemTy, j, nullptr, v, vTy, at);
        } else {
            elem = convert(v, vTy, elemTy, at);
        }
        if (!elem) return Value();
        return shader::ArrayInsertOp::create(b_, loc_, elem, base, idx);
    }
    if (baseTy->isMatrix()) {
        GTy colTy = indexOnce(baseTy);
        Value col;
        if (idx2) {
            Value old = shader::MatColumnOp::create(b_, loc_, toMlir(colTy), base, idx);
            Value j = emit(idx2);
            if (!j) return Value();
            Value s = convert(v, vTy, ast_.getFloatTy(), at);
            if (!s) return Value();
            col = insertDynamic(old, s, j);
        } else {
            col = convert(v, vTy, colTy, at);
        }
        if (!col) return Value();
        return shader::MatInsertColumnOp::create(b_, loc_, base, col, idx);
    }
    if (baseTy->isVector()) {
        if (idx2) { fail(at, "too many subscripts"); return Value(); }
        Value s = convert(v, vTy, baseTy->elementType(), at);
        if (!s) return Value();
        return insertDynamic(base, s, idx);
    }
    fail(at, "subscript assignment on a non-indexable value");
    return Value();
}

void ShaderBuilder::storeIndex(ExprAST* obj, ExprAST* idx, ExprAST* idx2, Value v, GTy vTy, const ExprAST* at) {
    // SSBO write: dst[i] = v
    if (auto* var = llvm::dyn_cast<VariableExprAST>(obj))
        if (GlobalInfo* g = lookupGlobal(var->Name); g && g->kind == GlobalKind::StorageBuffer && !lookupLocal(var->Name)) {
            if (idx2) { fail(at, "storage buffers are one-dimensional"); return; }
            Value i = emit(idx);
            Value c = convert(v, vTy, g->ty, at);
            if (!i || !c) return;
            shader::SsboStoreOp::create(b_, loc_, FlatSymbolRefAttr::get(&ctx_, var->Name), i, c);
            return;
        }
    GTy objTy = obj->getType();
    if (!objTy) { fail(at, "untyped subscript target"); return; }
    Value base = emit(obj);
    Value i = emit(idx);
    if (!base || !i) return;
    Value nb = insertAtIndex(base, objTy, i, idx2, v, vTy, at);
    if (!nb) return;
    storeLValue(obj, nb, objTy);
}

// ─────────────────────────────────────────────────────────────────────────────
// Expressions
// ─────────────────────────────────────────────────────────────────────────────

Value ShaderBuilder::emit(ExprAST* e) {
    if (!e || failed_) return Value();
    switch (e->getKind()) {
        case K::Number: {
            auto* n = llvm::cast<NumberExprAST>(e);
            GTy t = n->getType();
            if (t && t->isIntegral()) return constInt(b_.getI32Type(), static_cast<int64_t>(static_cast<uint64_t>(n->Val)));
            if (t && t->isDouble()) return constFloat(b_.getF64Type(), n->Val);
            return constFloat(b_.getF32Type(), n->Val);
        }
        case K::Boolean: return constBool(llvm::cast<BooleanExprAST>(e)->Val);
        case K::Variable: return emitVariable(llvm::cast<VariableExprAST>(e));
        case K::ImplicitCast: {
            auto* c = llvm::cast<ImplicitCastExprAST>(e);
            Value v = emit(c->Operand);
            return v ? convert(v, c->Operand->getType(), c->getType(), e) : v;
        }
        case K::Unary: return emitUnary(llvm::cast<UnaryExprAST>(e));
        case K::Binary: return emitBinary(llvm::cast<BinaryExprAST>(e));
        case K::Ternary: return emitTernary(llvm::cast<TernaryExprAST>(e));
        case K::MemberAccess: return emitMember(llvm::cast<MemberAccessExprAST>(e));
        case K::MatrixAccess: return emitIndex(llvm::cast<MatrixAccessExprAST>(e));
        case K::Call: return emitCall(llvm::cast<CallExprAST>(e));
        case K::IncrDecr: return emitIncrDecr(llvm::cast<IncrDecrExprAST>(e));
        case K::ArrayInit: {
            auto* ai = llvm::cast<ArrayInitExprAST>(e);
            GTy t = ai->getType();
            if (!t || !t->isArray()) {
                if (ai->Elements.empty() || !ai->Elements[0]->getType())
                    return fail(e, "untyped array initializer");
                t = ast_.getArrayTy(ai->Elements[0]->getType(), static_cast<unsigned>(ai->Elements.size()));
            }
            return emitArrayInit(ai, t);
        }
        case K::RawValue: return fail(e, "internal: RawValue node reached the MLIR builder");
        case K::Assignment: {
            // Assignment used as an expression (for-init / for-increment).
            auto* a = llvm::cast<AssignmentExprAST>(e);
            if (a->VarType.empty()) emitAssignment(a); else emitVarDecl(a);
            return failed_ ? Value() : constBool(false);
        }
        case K::MemberAssignment: case K::MatrixAssignment: case K::ArrayDecl:
            emitStmt(e);
            return failed_ ? Value() : constBool(false);
        default:
            return failf(e, "unsupported expression kind {}", static_cast<int>(e->getKind()));
    }
}

Value ShaderBuilder::emitVariable(VariableExprAST* e) {
    if (VarInfo* v = lookupLocal(e->Name)) return load(v->mem);
    if (fn_->isEntryPoint)
        for (auto& [name, out] : fn_->outputs)
            if (name == e->Name) return load(out.mem);
    if (!lookupGlobal(e->Name)) declareBuiltinVar(e->Name);
    GlobalInfo* g = lookupGlobal(e->Name);
    if (!g) return failf(e, "undefined variable '{}'", e->Name);
    auto sym = FlatSymbolRefAttr::get(&ctx_, e->Name);
    switch (g->kind) {
        case GlobalKind::Input:
            return shader::LoadInputOp::create(b_, loc_, toMlir(g->ty), sym);
        case GlobalKind::Uniform:
            return shader::LoadUniformOp::create(b_, loc_, toMlir(g->ty), sym);
        case GlobalKind::Output: {
            // First touch of a builtin output (gl_Position) from a read.
            Value m = allocaAtEntry(toMlir(g->ty));
            {
                OpBuilder::InsertionGuard guard(b_);
                b_.setInsertionPointAfterValue(m);
                store(zeroOf(g->ty), m);
            }
            fn_->outputs.push_back({e->Name, {m, g->ty}});
            return load(m);
        }
        case GlobalKind::StorageBuffer:
            return failf(e, "storage buffer '{}' must be indexed", e->Name);
    }
    return Value();
}

Value ShaderBuilder::emitUnary(UnaryExprAST* e) {
    Value v = emit(e->Operand);
    if (!v) return v;
    GTy t = e->Operand->getType();
    if (!t) return fail(e, "untyped unary operand");
    switch (e->Op) {
        case TokenKind::Minus:
            if (t->isMatrix()) return shader::MatNegOp::create(b_, loc_, v);
            if (glslScalarOf(t)->isFloatingPoint()) return arith::NegFOp::create(b_, loc_, v);
            if (glslScalarOf(t)->isIntegral()) return arith::SubIOp::create(b_, loc_, zeroOf(t), v);
            return fail(e, "negation on a non-numeric value");
        case TokenKind::Not:
            if (!t->isBool()) return fail(e, "logical not requires bool");
            return notI1(v);
        case TokenKind::BitwiseNot:
            if (!glslScalarOf(t)->isIntegral()) return fail(e, "bitwise not requires an integer");
            return arith::XOrIOp::create(b_, loc_, v, t->isVector() ? splatConst(t, -1) : constInt(v.getType(), -1));
        default:
            return failf(e, "unknown unary operator {}", tokenKindName(e->Op));
    }
}

Value ShaderBuilder::emitMatrixBinary(TokenKind op, Value l, GTy lt, Value r, GTy rt, GTy resTy,
                                      const ExprAST* at) {
    const bool lm = lt->isMatrix(), rm = rt->isMatrix();
    if (op == TokenKind::Multiply) {
        if (lm && rm) return shader::MatTimesMatOp::create(b_, loc_, toMlir(resTy), l, r);
        if (lm && rt->isVector()) return shader::MatTimesVecOp::create(b_, loc_, toMlir(resTy), l, r);
        if (lt->isVector() && rm) return shader::VecTimesMatOp::create(b_, loc_, toMlir(resTy), l, r);
        return shader::MatMulElemOp::create(b_, loc_, toMlir(resTy), l, r);
    }
    if (op == TokenKind::Plus) return shader::MatAddOp::create(b_, loc_, toMlir(resTy), l, r);
    if (op == TokenKind::Minus) return shader::MatSubOp::create(b_, loc_, toMlir(resTy), l, r);
    if (op == TokenKind::Divide) return shader::MatDivOp::create(b_, loc_, toMlir(resTy), l, r);
    if ((op == TokenKind::Equal || op == TokenKind::NotEqual) && lm && rm) {
        // All components equal: and-reduce the per-column comparisons.
        Value acc;
        GTy colTy = indexOnce(lt);
        for (unsigned c = 0; c < lt->matrixCols(); ++c) {
            Value lc = shader::MatColumnOp::create(b_, loc_, toMlir(colTy), l, i32(c));
            Value rc = shader::MatColumnOp::create(b_, loc_, toMlir(colTy), r, i32(c));
            Value eq = arith::CmpFOp::create(b_, loc_, arith::CmpFPredicate::OEQ, lc, rc);
            Value red = vector::ReductionOp::create(b_, loc_, vector::CombiningKind::AND, eq);
            acc = andI1(acc, red);
        }
        return op == TokenKind::Equal ? acc : notI1(acc);
    }
    return fail(at, "unsupported matrix operation");
}

Value ShaderBuilder::emitBinary(BinaryExprAST* e) {
    GTy lt = e->LHS->getType(), rt = e->RHS->getType(), resTy = e->getType();
    if (!lt || !rt || !resTy) return fail(e, "untyped binary operand");

    // Short-circuit && / ||.
    if (e->Op == TokenKind::And || e->Op == TokenKind::Or) {
        Value l = toBool(emit(e->LHS), lt, e->LHS);
        if (!l) return l;
        auto ifOp = scf::IfOp::create(b_, loc_, TypeRange{b_.getI1Type()}, l, true, true);
        auto clear = [](Block* blk) {
            if (!blk->empty() && blk->back().hasTrait<OpTrait::IsTerminator>()) blk->back().erase();
        };
        clear(ifOp.thenBlock());
        clear(ifOp.elseBlock());
        Block* evalBlk = e->Op == TokenKind::And ? ifOp.thenBlock() : ifOp.elseBlock();
        Block* constBlk = e->Op == TokenKind::And ? ifOp.elseBlock() : ifOp.thenBlock();
        b_.setInsertionPointToEnd(evalBlk);
        Value r = toBool(emit(e->RHS), rt, e->RHS);
        if (!r) return r;
        scf::YieldOp::create(b_, loc_, ValueRange{r});
        b_.setInsertionPointToEnd(constBlk);
        scf::YieldOp::create(b_, loc_, ValueRange{constBool(e->Op == TokenKind::Or)});
        b_.setInsertionPointAfter(ifOp);
        return ifOp.getResult(0);
    }

    Value l = emit(e->LHS);
    Value r = emit(e->RHS);
    if (!l || !r) return Value();

    if (lt->isMatrix() || rt->isMatrix()) return emitMatrixBinary(e->Op, l, lt, r, rt, resTy, e);

    // Sema inserts the casts; int and uint share i32 (shifts may legally mix
    // them), so compare the lowered types rather than the GLSL ones.
    if (l.getType() != r.getType())
        return failf(e, "operands of {} have types '{}' and '{}'", tokenKindName(e->Op), lt->toString(),
                     rt->toString());
    GTy st = glslScalarOf(lt);
    const bool fp = st->isFloatingPoint();
    // Signedness lives in the operation: unsigned if either side is uint, except
    // a right shift, which follows its left operand (GLSL semantics).
    const bool uns = e->Op == TokenKind::ShiftRight ? st->isUint()
                                                    : (st->isUint() || glslScalarOf(rt)->isUint());
    using CF = arith::CmpFPredicate;
    using CI = arith::CmpIPredicate;
    switch (e->Op) {
        case TokenKind::Plus:     return fp ? Value(arith::AddFOp::create(b_, loc_, l, r)) : Value(arith::AddIOp::create(b_, loc_, l, r));
        case TokenKind::Minus:    return fp ? Value(arith::SubFOp::create(b_, loc_, l, r)) : Value(arith::SubIOp::create(b_, loc_, l, r));
        case TokenKind::Multiply: return fp ? Value(arith::MulFOp::create(b_, loc_, l, r)) : Value(arith::MulIOp::create(b_, loc_, l, r));
        case TokenKind::Divide:
            if (fp) return arith::DivFOp::create(b_, loc_, l, r);
            return uns ? Value(arith::DivUIOp::create(b_, loc_, l, r)) : Value(arith::DivSIOp::create(b_, loc_, l, r));
        case TokenKind::Percent:
            if (fp) return fail(e, "% requires integer operands");
            return uns ? Value(arith::RemUIOp::create(b_, loc_, l, r)) : Value(arith::RemSIOp::create(b_, loc_, l, r));
        case TokenKind::BitwiseAnd: return arith::AndIOp::create(b_, loc_, l, r);
        case TokenKind::BitwiseOr:  return arith::OrIOp::create(b_, loc_, l, r);
        case TokenKind::BitwiseXor: return arith::XOrIOp::create(b_, loc_, l, r);
        case TokenKind::ShiftLeft:  return arith::ShLIOp::create(b_, loc_, l, r);
        case TokenKind::ShiftRight:
            return uns ? Value(arith::ShRUIOp::create(b_, loc_, l, r)) : Value(arith::ShRSIOp::create(b_, loc_, l, r));
        case TokenKind::Less:
            return fp ? Value(arith::CmpFOp::create(b_, loc_, CF::OLT, l, r))
                      : Value(arith::CmpIOp::create(b_, loc_, uns ? CI::ult : CI::slt, l, r));
        case TokenKind::LessEqual:
            return fp ? Value(arith::CmpFOp::create(b_, loc_, CF::OLE, l, r))
                      : Value(arith::CmpIOp::create(b_, loc_, uns ? CI::ule : CI::sle, l, r));
        case TokenKind::Greater:
            return fp ? Value(arith::CmpFOp::create(b_, loc_, CF::OGT, l, r))
                      : Value(arith::CmpIOp::create(b_, loc_, uns ? CI::ugt : CI::sgt, l, r));
        case TokenKind::GreaterEqual:
            return fp ? Value(arith::CmpFOp::create(b_, loc_, CF::OGE, l, r))
                      : Value(arith::CmpIOp::create(b_, loc_, uns ? CI::uge : CI::sge, l, r));
        case TokenKind::Equal:
            return fp ? Value(arith::CmpFOp::create(b_, loc_, CF::OEQ, l, r))
                      : Value(arith::CmpIOp::create(b_, loc_, CI::eq, l, r));
        case TokenKind::NotEqual:
            return fp ? Value(arith::CmpFOp::create(b_, loc_, CF::ONE, l, r))
                      : Value(arith::CmpIOp::create(b_, loc_, CI::ne, l, r));
        default:
            return failf(e, "unsupported binary operator {}", tokenKindName(e->Op));
    }
}

Value ShaderBuilder::emitTernary(TernaryExprAST* e) {
    GTy resTy = e->getType();
    if (!resTy) return fail(e, "untyped ternary");
    Value c = toBool(emit(e->Cond), e->Cond->getType(), e->Cond);
    if (!c) return c;
    auto ifOp = scf::IfOp::create(b_, loc_, TypeRange{toMlir(resTy)}, c, true, true);
    auto fill = [&](Block* blk, ExprAST* arm) {
        if (!blk->empty() && blk->back().hasTrait<OpTrait::IsTerminator>()) blk->back().erase();
        b_.setInsertionPointToEnd(blk);
        Value v = emit(arm);
        if (!v) return;
        v = convert(v, arm->getType(), resTy, arm);
        if (v) scf::YieldOp::create(b_, loc_, ValueRange{v});
    };
    fill(ifOp.thenBlock(), e->ThenExpr);
    if (!failed_) fill(ifOp.elseBlock(), e->ElseExpr);
    b_.setInsertionPointAfter(ifOp);
    return failed_ ? Value() : ifOp.getResult(0);
}

Value ShaderBuilder::swizzle(Value vec, GTy vecTy, StringRef member, const ExprAST* at) {
    SmallVector<int64_t> idx;
    for (char ch : member) {
        unsigned i = swizzleIndex(ch);
        if (i == ~0u || i >= vecTy->vectorSize()) return failf(at, "invalid swizzle '{}'", member.str());
        idx.push_back(i);
    }
    if (idx.size() == 1) return extractStatic(vec, idx[0]);
    return vector::ShuffleOp::create(b_, loc_, vec, vec, idx);
}

Value ShaderBuilder::emitMember(MemberAccessExprAST* e) {
    GTy objTy = e->Object->getType();
    if (!objTy) return fail(e, "untyped member base");
    Value base = emit(e->Object);
    if (!base) return base;
    if (objTy->isVector()) return swizzle(base, objTy, e->Member, e);
    if (objTy->isStruct()) {
        int fi = fieldIndex(objTy, e->Member);
        if (fi < 0) return failf(e, "struct has no field '{}'", e->Member);
        return shader::StructExtractOp::create(b_, loc_, toMlir(fieldType(objTy, fi)), base,
                                               b_.getI32IntegerAttr(fi));
    }
    return fail(e, "member access on a non-vector, non-struct value");
}

Value ShaderBuilder::emitIndex(MatrixAccessExprAST* e) {
    // SSBO read: src[i]
    if (auto* var = llvm::dyn_cast<VariableExprAST>(e->Object))
        if (GlobalInfo* g = lookupGlobal(var->Name); g && g->kind == GlobalKind::StorageBuffer && !lookupLocal(var->Name)) {
            if (e->Index2) return fail(e, "storage buffers are one-dimensional");
            Value i = emit(e->Index);
            if (!i) return i;
            return shader::SsboLoadOp::create(b_, loc_, toMlir(g->ty), FlatSymbolRefAttr::get(&ctx_, var->Name), i);
        }
    GTy objTy = e->Object->getType();
    if (!objTy) return fail(e, "untyped subscript base");
    Value base = emit(e->Object);
    Value i = emit(e->Index);
    if (!base || !i) return Value();

    GTy elemTy = indexOnce(objTy);
    if (!elemTy) return fail(e, "subscript on a non-indexable value");
    Value elem;
    if (objTy->isArray()) elem = shader::ArrayExtractOp::create(b_, loc_, toMlir(elemTy), base, i);
    else if (objTy->isMatrix()) elem = shader::MatColumnOp::create(b_, loc_, toMlir(elemTy), base, i);
    else elem = extractDynamic(base, i);
    if (!e->Index2) return elem;

    Value j = emit(e->Index2);
    if (!j) return j;
    GTy elem2Ty = indexOnce(elemTy);
    if (!elem2Ty) return fail(e, "too many subscripts");
    if (elemTy->isMatrix()) return shader::MatColumnOp::create(b_, loc_, toMlir(elem2Ty), elem, j);
    if (elemTy->isVector()) return extractDynamic(elem, j);
    return shader::ArrayExtractOp::create(b_, loc_, toMlir(elem2Ty), elem, j);
}

void ShaderBuilder::appendComponents(Value v, GTy t, GTy elemTy, unsigned want, SmallVectorImpl<Value>& out) {
    if (t->isMatrix()) {
        GTy colTy = indexOnce(t);
        for (unsigned c = 0; c < t->matrixCols() && out.size() < want; ++c) {
            Value col = shader::MatColumnOp::create(b_, loc_, toMlir(colTy), v, i32(c));
            for (unsigned r = 0; r < t->matrixRows() && out.size() < want; ++r)
                out.push_back(convertScalar(extractStatic(col, r), ast_.getFloatTy(), elemTy));
        }
        return;
    }
    if (t->isVector()) {
        for (unsigned k = 0; k < t->vectorSize() && out.size() < want; ++k)
            out.push_back(convertScalar(extractStatic(v, k), t->elementType(), elemTy));
        return;
    }
    if (out.size() < want) out.push_back(convertScalar(v, t, elemTy));
}

Value ShaderBuilder::emitArrayInit(ArrayInitExprAST* e, GTy arrTy) {
    GTy elemTy = arrTy->arrayElementType();
    if (e->Elements.size() != arrTy->arraySize())
        return failf(e, "array initializer has {} elements, expected {}", e->Elements.size(), arrTy->arraySize());
    SmallVector<Value> elems;
    for (auto* el : e->Elements) {
        Value v = emit(el);
        if (!v) return v;
        v = convert(v, el->getType(), elemTy, el);
        if (!v) return v;
        elems.push_back(v);
    }
    return shader::ArrayConstructOp::create(b_, loc_, toMlir(arrTy), elems);
}

Value ShaderBuilder::emitConstructor(CallExprAST* e, GTy ctorTy) {
    SmallVector<Value> args;
    SmallVector<GTy> argTys;
    for (auto* a : e->Args) {
        Value v = emit(a);
        if (!v) return v;
        if (!a->getType()) return fail(a, "untyped constructor argument");
        args.push_back(v);
        argTys.push_back(a->getType());
    }
    Type mt = toMlir(ctorTy);

    if (ctorTy->isScalar()) {
        if (args.size() != 1) return failf(e, "constructor '{}' takes one argument", e->Callee);
        Value v = args[0];
        GTy t = argTys[0];
        if (t->isMatrix()) {
            Value col = shader::MatColumnOp::create(b_, loc_, toMlir(indexOnce(t)), v, i32(0));
            v = extractStatic(col, 0);
            t = ast_.getFloatTy();
        } else if (t->isVector()) {
            v = extractStatic(v, 0);
            t = t->elementType();
        }
        return convertScalar(v, t, ctorTy);
    }

    if (ctorTy->isVector()) {
        const unsigned n = ctorTy->vectorSize();
        GTy elemTy = ctorTy->elementType();
        if (args.empty()) return failf(e, "constructor '{}' requires an argument", e->Callee);
        if (args.size() == 1 && argTys[0]->isScalar())
            return broadcast(convertScalar(args[0], argTys[0], elemTy), mt);
        SmallVector<Value> comps;
        for (size_t i = 0; i < args.size(); ++i) {
            if (comps.size() == n) return failf(e, "constructor '{}': too many components", e->Callee);
            appendComponents(args[i], argTys[i], elemTy, n, comps);
        }
        while (comps.size() < n) comps.push_back(zeroOf(elemTy));
        if (n == 4 && comps.size() == 4 && args.size() > 0) {
            // GLSL: a missing w defaults to 1. Detect the pad by recounting.
            unsigned supplied = 0;
            for (GTy t : argTys) supplied += t->isMatrix() ? t->matrixCols() * t->matrixRows()
                                                           : t->isVector() ? t->vectorSize() : 1;
            if (supplied < 4)
                comps[3] = elemTy->isFloatingPoint() ? constFloat(toMlir(elemTy), 1.0) : constInt(toMlir(elemTy), 1);
        }
        return vector::FromElementsOp::create(b_, loc_, cast<VectorType>(mt), comps);
    }

    if (ctorTy->isMatrix()) {
        const unsigned cols = ctorTy->matrixCols(), rows = ctorTy->matrixRows();
        GTy f32 = ast_.getFloatTy();
        GTy colTy = indexOnce(ctorTy);
        if (args.empty()) return shader::MatSplatOp::create(b_, loc_, mt, constFloat(b_.getF32Type(), 1.0));
        if (args.size() == 1) {
            if (argTys[0]->isMatrix()) return shader::MatConvertOp::create(b_, loc_, mt, args[0]);
            if (argTys[0]->isScalar())
                return shader::MatSplatOp::create(b_, loc_, mt, convertScalar(args[0], argTys[0], f32));
            return failf(e, "constructor '{}': a single argument must be a scalar or a matrix", e->Callee);
        }
        bool allColumns = args.size() == cols;
        for (GTy t : argTys)
            if (!(t->isVector() && t->vectorSize() == rows)) allColumns = false;
        SmallVector<Value> columns;
        if (allColumns) {
            for (size_t i = 0; i < args.size(); ++i) columns.push_back(convert(args[i], argTys[i], colTy, e));
        } else {
            const unsigned want = cols * rows;
            SmallVector<Value> comps;
            unsigned supplied = 0;
            for (size_t i = 0; i < args.size(); ++i) {
                supplied += argTys[i]->isMatrix() ? argTys[i]->matrixCols() * argTys[i]->matrixRows()
                            : argTys[i]->isVector() ? argTys[i]->vectorSize() : 1;
                appendComponents(args[i], argTys[i], f32, want, comps);
            }
            if (supplied != want)
                return failf(e, "constructor '{}': expected {} components, got {}", e->Callee, want, supplied);
            for (unsigned c = 0; c < cols; ++c)
                columns.push_back(vector::FromElementsOp::create(
                    b_, loc_, cast<VectorType>(toMlir(colTy)), ArrayRef<Value>(comps).slice(c * rows, rows)));
        }
        return shader::MatConstructOp::create(b_, loc_, mt, columns);
    }

    if (ctorTy->isStruct()) {
        auto st = cast<shader::StructType>(mt);
        const unsigned n = st.getMembers().size();
        if (args.empty()) return zeroOf(ctorTy);
        if (args.size() != n) return failf(e, "struct constructor '{}' expects {} arguments, got {}", e->Callee, n, args.size());
        SmallVector<Value> members;
        for (unsigned i = 0; i < n; ++i) {
            Value v = convert(args[i], argTys[i], fieldType(ctorTy, i), e->Args[i]);
            if (!v) return v;
            members.push_back(v);
        }
        return shader::StructConstructOp::create(b_, loc_, mt, members);
    }
    return failf(e, "cannot construct '{}'", e->Callee);
}

Value ShaderBuilder::emitCall(CallExprAST* e) {
    // Constructors: the callee names a type.
    if (GTy ctorTy = resolveTypeName(e->Callee); ctorTy && !ctorTy->isVoid() && !ctorTy->isSampler())
        return emitConstructor(e, ctorTy);

    // User function.
    if (auto fit = funcs_.find(e->Callee); fit != funcs_.end()) {
        FuncInfo& fi = fit->second;
        if (e->Args.size() != fi.params.size())
            return failf(e, "'{}' expects {} arguments, got {}", e->Callee, fi.params.size(), e->Args.size());
        SmallVector<Value> args;
        for (size_t i = 0; i < e->Args.size(); ++i) {
            if (fi.dirs[i]) {
                auto* var = llvm::dyn_cast<VariableExprAST>(e->Args[i]);
                VarInfo* lv = var ? lookupLocal(var->Name) : nullptr;
                if (!lv) return failf(e, "argument {} of '{}' is out/inout and must be a local variable", i, e->Callee);
                if (lv->ty != fi.params[i])
                    return failf(e, "argument {} of '{}': out/inout type mismatch", i, e->Callee);
                args.push_back(lv->mem);
            } else {
                Value v = emit(e->Args[i]);
                if (!v) return v;
                v = convert(v, e->Args[i]->getType(), fi.params[i], e->Args[i]);
                if (!v) return v;
                args.push_back(v);
            }
        }
        if (!fi.op) return failf(e, "'{}' is called before its definition is emitted", e->Callee);
        auto call = func::CallOp::create(b_, loc_, fi.op, args);
        return fi.ret ? call.getResult(0) : constBool(false);
    }

    // Builtin.
    SmallVector<Value> args;
    SmallVector<GTy> argTys;
    for (auto* a : e->Args) {
        Value v = emit(a);
        if (!v) return v;
        if (!a->getType()) return fail(a, "untyped builtin argument");
        args.push_back(v);
        argTys.push_back(a->getType());
    }
    return emitBuiltin(e, args, argTys);
}

Value ShaderBuilder::emitBuiltin(CallExprAST* e, ArrayRef<Value> args, ArrayRef<GTy> argTys) {
    const std::string& n = e->Callee;
    GTy rt = e->getType();
    auto arity = [&](size_t k) -> bool {
        if (args.size() == k) return true;
        failf(e, "'{}' expects {} arguments, got {}", n, k, args.size());
        return false;
    };
    // Broadcast / convert argument i to the call's result type.
    auto toRes = [&](size_t i) -> Value { return convert(args[i], argTys[i], rt, e->Args[i]); };
    // Scalar-or-result-typed argument (mix a, clamp bounds, smoothstep edges).
    auto scalarOrRes = [&](size_t i) -> Value {
        if (argTys[i]->isScalar() && rt->isVector())
            return convertScalar(args[i], argTys[i], rt->elementType());
        return toRes(i);
    };
    Type mrt = rt ? toMlir(rt) : Type();
    const bool fpRes = rt && glslScalarOf(rt)->isFloatingPoint();

#define UNARY_MATH(NAME, OP) \
    if (n == NAME) { if (!arity(1)) return Value(); Value x = toRes(0); return x ? Value(math::OP::create(b_, loc_, x)) : x; }
    UNARY_MATH("sin", SinOp) UNARY_MATH("cos", CosOp) UNARY_MATH("tan", TanOp)
    UNARY_MATH("floor", FloorOp) UNARY_MATH("ceil", CeilOp) UNARY_MATH("round", RoundOp)
    UNARY_MATH("trunc", TruncOp) UNARY_MATH("exp", ExpOp) UNARY_MATH("log", LogOp)
    UNARY_MATH("exp2", Exp2Op) UNARY_MATH("log2", Log2Op) UNARY_MATH("sqrt", SqrtOp)
#undef UNARY_MATH
    if (n == "abs") {
        if (!arity(1)) return Value();
        Value x = toRes(0);
        if (!x) return x;
        return fpRes ? Value(math::AbsFOp::create(b_, loc_, x)) : Value(math::AbsIOp::create(b_, loc_, x));
    }
    if (n == "pow") {
        if (!arity(2)) return Value();
        Value x = toRes(0), y = toRes(1);
        return (x && y) ? Value(math::PowFOp::create(b_, loc_, x, y)) : Value();
    }
    if (n == "fma") {
        if (!arity(3)) return Value();
        Value a = toRes(0), b = toRes(1), c = toRes(2);
        return (a && b && c) ? Value(math::FmaOp::create(b_, loc_, a, b, c)) : Value();
    }
    if (n == "min" || n == "max") {
        if (!arity(2)) return Value();
        Value x = toRes(0), y = toRes(1);
        if (!x || !y) return Value();
        const bool mn = n == "min";
        if (fpRes) return mn ? Value(arith::MinNumFOp::create(b_, loc_, x, y)) : Value(arith::MaxNumFOp::create(b_, loc_, x, y));
        if (glslScalarOf(rt)->isUint()) return mn ? Value(arith::MinUIOp::create(b_, loc_, x, y)) : Value(arith::MaxUIOp::create(b_, loc_, x, y));
        return mn ? Value(arith::MinSIOp::create(b_, loc_, x, y)) : Value(arith::MaxSIOp::create(b_, loc_, x, y));
    }
    if (n == "clamp") {
        if (!arity(3)) return Value();
        Value x = toRes(0);
        if (!x) return x;
        if (fpRes) {
            Value lo = scalarOrRes(1), hi = scalarOrRes(2);
            if (!lo || !hi) return Value();
            if (lo.getType() != hi.getType()) { lo = toRes(1); hi = toRes(2); }
            return shader::ClampOp::create(b_, loc_, mrt, x, lo, hi);
        }
        Value lo = toRes(1), hi = toRes(2);
        if (!lo || !hi) return Value();
        const bool uns = glslScalarOf(rt)->isUint();
        Value m = uns ? Value(arith::MaxUIOp::create(b_, loc_, x, lo)) : Value(arith::MaxSIOp::create(b_, loc_, x, lo));
        return uns ? Value(arith::MinUIOp::create(b_, loc_, m, hi)) : Value(arith::MinSIOp::create(b_, loc_, m, hi));
    }
    if (n == "mix") {
        if (!arity(3)) return Value();
        Value x = toRes(0), y = toRes(1), a = scalarOrRes(2);
        return (x && y && a) ? Value(shader::MixOp::create(b_, loc_, mrt, x, y, a)) : Value();
    }
    if (n == "smoothstep") {
        if (!arity(3)) return Value();
        Value e0 = scalarOrRes(0), e1 = scalarOrRes(1), x = toRes(2);
        if (!e0 || !e1 || !x) return Value();
        if (e0.getType() != e1.getType()) { e0 = toRes(0); e1 = toRes(1); }
        return shader::SmoothstepOp::create(b_, loc_, mrt, e0, e1, x);
    }
    if (n == "step") {
        if (!arity(2)) return Value();
        Value edge = toRes(0), x = toRes(1);
        return (edge && x) ? Value(shader::StepOp::create(b_, loc_, mrt, edge, x)) : Value();
    }
    if (n == "mod") {
        if (!arity(2)) return Value();
        Value x = toRes(0), y = toRes(1);
        if (!x || !y) return Value();
        if (fpRes) return shader::ModOp::create(b_, loc_, mrt, x, y);
        return glslScalarOf(rt)->isUint() ? Value(arith::RemUIOp::create(b_, loc_, x, y)) : Value(arith::RemSIOp::create(b_, loc_, x, y));
    }
    if (n == "fract") { if (!arity(1)) return Value(); Value x = toRes(0); return x ? Value(shader::FractOp::create(b_, loc_, mrt, x)) : x; }
    if (n == "sign") {
        if (!arity(1)) return Value();
        Value x = toRes(0);
        if (!x) return x;
        if (fpRes) return shader::SignOp::create(b_, loc_, mrt, x);
        Value zero = zeroOf(rt);
        Value one = rt->isVector() ? splatConst(rt, 1) : constInt(mrt, 1);
        Value neg = rt->isVector() ? splatConst(rt, -1) : constInt(mrt, -1);
        Value gt = arith::CmpIOp::create(b_, loc_, arith::CmpIPredicate::sgt, x, zero);
        Value lt = arith::CmpIOp::create(b_, loc_, arith::CmpIPredicate::slt, x, zero);
        Value r = arith::SelectOp::create(b_, loc_, gt, one, zero);
        return arith::SelectOp::create(b_, loc_, lt, neg, r);
    }
    if (n == "normalize") { if (!arity(1)) return Value(); Value x = toRes(0); return x ? Value(shader::NormalizeOp::create(b_, loc_, mrt, x)) : x; }
    if (n == "reflect") {
        if (!arity(2)) return Value();
        Value i = toRes(0), nn = toRes(1);
        return (i && nn) ? Value(shader::ReflectOp::create(b_, loc_, mrt, i, nn)) : Value();
    }
    if (n == "refract") {
        if (!arity(3)) return Value();
        Value i = toRes(0), nn = toRes(1);
        Value eta = convertScalar(args[2], argTys[2], ast_.getFloatTy());
        return (i && nn) ? Value(shader::RefractOp::create(b_, loc_, mrt, i, nn, eta)) : Value();
    }
    if (n == "faceforward") {
        if (!arity(3)) return Value();
        Value a = toRes(0), b = toRes(1), c = toRes(2);
        return (a && b && c) ? Value(shader::FaceForwardOp::create(b_, loc_, mrt, a, b, c)) : Value();
    }
    if (n == "dot" || n == "distance") {
        if (!arity(2)) return Value();
        if (!argTys[0]->isVector()) return failf(e, "'{}' expects vectors", n);
        Value a = args[0], b = convert(args[1], argTys[1], argTys[0], e->Args[1]);
        if (!b) return b;
        Type st = toMlir(argTys[0]->elementType());
        return n == "dot" ? Value(shader::DotOp::create(b_, loc_, st, a, b)) : Value(shader::DistanceOp::create(b_, loc_, st, a, b));
    }
    if (n == "length") {
        if (!arity(1)) return Value();
        if (!argTys[0]->isVector()) return math::AbsFOp::create(b_, loc_, convertScalar(args[0], argTys[0], ast_.getFloatTy()));
        return shader::LengthOp::create(b_, loc_, toMlir(argTys[0]->elementType()), args[0]);
    }
    if (n == "cross") {
        if (!arity(2)) return Value();
        GTy v3 = ast_.getVec3Ty();
        Value a = convert(args[0], argTys[0], v3, e->Args[0]), b = convert(args[1], argTys[1], v3, e->Args[1]);
        return (a && b) ? Value(shader::CrossOp::create(b_, loc_, toMlir(v3), a, b)) : Value();
    }
    if (n == "transpose") { if (!arity(1)) return Value(); return shader::MatTransposeOp::create(b_, loc_, mrt, args[0]); }
    if (n == "inverse") { if (!arity(1)) return Value(); return shader::MatInverseOp::create(b_, loc_, args[0]); }
    if (n == "determinant") { if (!arity(1)) return Value(); return shader::MatDeterminantOp::create(b_, loc_, mrt, args[0]); }
    if (n == "matrixCompMult") { if (!arity(2)) return Value(); return shader::MatMulElemOp::create(b_, loc_, mrt, args[0], args[1]); }
    if (n == "outerProduct") { if (!arity(2)) return Value(); return shader::MatOuterProductOp::create(b_, loc_, mrt, args[0], args[1]); }
    if (n == "dFdx" || n == "dFdy" || n == "fwidth") { if (!arity(1)) return Value(); return zeroOf(rt); }
    if (n == "barrier" || n == "memoryBarrier" || n == "groupMemoryBarrier") {
        shader::BarrierOp::create(b_, loc_, b_.getStringAttr(n));
        return constBool(false);
    }
    if (n == "texture" || n == "textureLod") {
        if (!arity(n == "texture" ? 2 : 3)) return Value();
        if (!argTys[0]->isSampler()) return failf(e, "'{}' expects a sampler", n);
        GTy coordTy = ast_.getVectorTy(ast_.getFloatTy(), argTys[0]->samplerKind() == glsl::Type::SamplerKind::Sampler2D ? 2 : 3);
        Value uv = convert(args[1], argTys[1], coordTy, e->Args[1]);
        if (!uv) return uv;
        if (n == "texture") return shader::TextureOp::create(b_, loc_, args[0], uv);
        Value lod = convertScalar(args[2], argTys[2], ast_.getFloatTy());
        return shader::TextureLodOp::create(b_, loc_, args[0], uv, lod);
    }
    if (n == "imageLoad" || n == "imageStore") {
        if (!arity(n == "imageLoad" ? 2 : 3)) return Value();
        if (!argTys[0]->isSampler()) return failf(e, "'{}' expects an image", n);
        const bool buffer = argTys[0]->samplerKind() == glsl::Type::SamplerKind::ImageBuffer;
        GTy coordTy = buffer ? ast_.getIntTy() : ast_.getVectorTy(ast_.getIntTy(), 2);
        Value coord = convert(args[1], argTys[1], coordTy, e->Args[1]);
        if (!coord) return coord;
        if (n == "imageLoad") return shader::ImageLoadOp::create(b_, loc_, args[0], coord);
        Value texel = convert(args[2], argTys[2], ast_.getVec4Ty(), e->Args[2]);
        if (!texel) return texel;
        shader::ImageStoreOp::create(b_, loc_, args[0], coord, texel);
        return constBool(false);
    }
    return failf(e, "unknown function '{}'", n);
}

Value ShaderBuilder::emitIncrDecr(IncrDecrExprAST* e) {
    GTy t = e->Target->getType();
    if (!t) return fail(e, "untyped ++/-- target");
    Value old = emit(e->Target);
    if (!old) return old;
    Value nv;
    if (t->isMatrix()) {
        Value one = constFloat(b_.getF32Type(), 1.0);
        nv = e->isDecrement ? Value(shader::MatSubOp::create(b_, loc_, toMlir(t), old, one))
                            : Value(shader::MatAddOp::create(b_, loc_, toMlir(t), old, one));
    } else if (glslScalarOf(t)->isFloatingPoint()) {
        Value one = t->isVector() ? splatConst(t, 1.0) : constFloat(toMlir(t), 1.0);
        nv = e->isDecrement ? Value(arith::SubFOp::create(b_, loc_, old, one)) : Value(arith::AddFOp::create(b_, loc_, old, one));
    } else if (glslScalarOf(t)->isIntegral()) {
        Value one = t->isVector() ? splatConst(t, 1) : constInt(toMlir(t), 1);
        nv = e->isDecrement ? Value(arith::SubIOp::create(b_, loc_, old, one)) : Value(arith::AddIOp::create(b_, loc_, old, one));
    } else {
        return fail(e, "++/-- on a non-numeric value");
    }
    storeLValue(e->Target, nv, t);
    return failed_ ? Value() : (e->isPrefix ? nv : old);
}

}  // namespace

namespace mlir::shader {

OwningOpRef<ModuleOp> buildShaderModule(MLIRContext& ctx, ASTContext& astCtx,
                                        const std::vector<ExprAST*>& program, StringRef moduleName) {
    ShaderBuilder builder(ctx, astCtx);
    return builder.build(program, moduleName);
}

}  // namespace mlir::shader
