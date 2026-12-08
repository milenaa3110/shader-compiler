// emit_fs_packet.h — SPMD-on-SIMD packetizer for fragment and vertex shaders.
#pragma once

#include "../codegen_state/codegen_state.h"
#include "../../frontend/ast/ast.h"
#include "../../frontend/ast/type.h"
#include "../../common/packet_width.h"

#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Intrinsics.h>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace fspacket {

using namespace llvm;

// SPMD packet width (f32 lanes) — single source of truth in packet_width.h,
// set from the target RVV VLEN at build time (VLEN/32). MUST equal the runtime's
// PACKET_W (same SoA stride); a build-width guard checks this at startup.
static constexpr unsigned kW = SHADER_PACKET_WIDTH;

// Vectorized representation of a GLSL value (SoA layout: K separate <W x T> variables)
struct PacketValue {
    std::vector<Value*> comps;
    const glsl::Type* ty = nullptr;
    bool valid() const { return ty != nullptr && !comps.empty(); }
};

class PacketEmitter {
 public:
    // Main entry point: converts scalar AST into a vectorized LLVM function
    bool run(const std::vector<ExprAST*>& program);
    // Why the last run() fell back to scalar code: the first bail() site
    // (later ones only cascade), or a setup check in run(). Empty on success.
    const std::string& bailReason() const { return bailReason_; }

 private:
    struct Slot {
        unsigned off;
        unsigned ncomp;
        const glsl::Type* ty;
    };
    std::map<std::string, Slot> varyings_;  // FS inputs / VS outputs
    std::map<std::string, Slot> outputs_;   // FS outputs

    ShaderStage stage_ = ShaderStage::Fragment;
    Value* varySoa_ = nullptr;  // Pointer to input SoA region
    Value* fragSoa_ = nullptr;  // Fragment coordinates (gl_FragCoord)
    Value* outSoa_ = nullptr;   // Pointer to output SoA region
    Value* vidBase_ = nullptr;  // VS gl_VertexID base for lane 0
    Value* iid_ = nullptr;      // VS gl_InstanceID

    // Allocation trackers for mutable data promoted via mem2reg
    struct LocalVar {
        std::vector<AllocaInst*> slots;
        const glsl::Type* ty = nullptr;
        // Uniform locals hold ONE scalar per component instead of <W x T>. Reads
        // splat it back, so every consumer stays unchanged; the splat/extract
        // round-trip folds away in InstCombine, leaving scalar arithmetic that
        // SCEV can actually reason about.
        bool uniform = false;
    };
    std::map<std::string, LocalVar> localVars_;
    std::map<std::string, std::vector<AllocaInst*>> outAlloca_;
    BasicBlock* entryBB_ = nullptr;
    bool bailed_ = false;
    std::string bailReason_;

    // Masking machinery for predicated execution (if-conversion / SPMD-on-SIMD)
    Value* mask_ = nullptr;       // Structural mask (<W x i1>)
    Value* entryMask_ = nullptr;  // Identity mask (all-true)
    Value* live_ = nullptr;       // Liveness mask modified by discard
    // live_ carried through memory across a loop whose body contains a
    // discard (see emitLoop); null outside such a loop.
    AllocaInst* liveSlot_ = nullptr;
    Value* liveSoa_ = nullptr;    // Pointer to live_out mask

    // Active tracking masks for loops to handle divergent break/continue
    AllocaInst* la_ = nullptr;  // Lanes active in future loop iterations
    AllocaInst* em_ = nullptr;  // Lanes executing the current loop statement

    Type* f32_ = nullptr;
    Type* i32_ = nullptr;
    Type* i1_ = nullptr;

    // Computes intersecting active lanes (structural mask & control-flow mask)
    Value* effMask() {
        if (!em_) return mask_;
        return Builder->CreateAnd(mask_, Builder->CreateLoad(vty(i1_), em_, "em"), "eff");
    }

    // Blends updates under the current mask: select(mask, new, old)
    Value* blend(Value* newv, Value* oldv) {
        Value* m = effMask();
        return (m == entryMask_) ? newv : Builder->CreateSelect(m, newv, oldv, "msel");
    }

    // Creates an alloca in the entry block to satisfy mem2reg constraints
    AllocaInst* allocaEntry(Type* ty, const char* nm) {
        IRBuilder<> tmp(entryBB_, entryBB_->begin());
        return tmp.CreateAlloca(ty, nullptr, nm);
    }

    // Core type and vectorization layout helpers
    Type* velem(const glsl::Type* t);
    VectorType* vty(Type* elem) { return FixedVectorType::get(elem, kW); }
    Value* splat(Value* scalar) { return Builder->CreateVectorSplat(kW, scalar); }
    unsigned compCount(const glsl::Type* t);
    void bail(const std::string& why = {}, int line = __builtin_LINE()) {
        if (!bailed_ && bailReason_.empty())
            bailReason_ = (why.empty() ? "" : why + " ") + "[emit_fs_packet.h:" + std::to_string(line) + "]";
        bailed_ = true;
    }
    bool fail(const std::string& why) {
        bailReason_ = why;
        return false;
    }

    Value* loadComp(Value* soa, unsigned slot);
    void storeComp(Value* soa, unsigned slot, Value* v);

    // Expression vectorization passes
    PacketValue emit(ExprAST* e);
    PacketValue emitNumber(NumberExprAST* n);
    PacketValue emitVariable(VariableExprAST* v);
    PacketValue emitBinary(BinaryExprAST* b);
    PacketValue emitUnary(UnaryExprAST* u);
    PacketValue emitMember(MemberAccessExprAST* m);
    PacketValue emitTernary(TernaryExprAST* t);
    PacketValue emitCtor(CallExprAST* c);
    PacketValue emitTexture(CallExprAST* c);
    PacketValue emitBuiltin(CallExprAST* c);
    PacketValue emitSsboLoad(MatrixAccessExprAST* e);

    // ── Uniformity (divergence) analysis ─────────────────────────────────────
    // Values that provably hold the same result in every lane do not need to be
    // vectorized, and a loop whose trip count is lane-independent does not need
    // the mask/or-reduce latch. That latch is what hides the trip count from
    // SCEV: the exit test becomes a reduction over a loop-carried mask instead
    // of an affine expression, so LLVM cannot unroll and nothing constant-folds.
    //
    // The analysis is a maximal fixpoint: every local starts optimistically
    // uniform and divergence is propagated until the set stops growing. It only
    // ever grows over a finite set of names, so the loop terminates.
    std::set<std::string> divergentVars_;    // locals proven lane-dependent
    std::set<const ExprAST*> uniformLoops_;  // loops with a lane-independent trip count

    bool isUniformExpr(const ExprAST* e) const;
    bool hasBreakOrContinue(const ExprAST* s) const;
    void scanUniformity(const ExprAST* s, bool divergentCF, bool& changed);
    void analyzeUniformity(const ExprAST* body);

    // ── Branch-on-any-active ─────────────────────────────────────────────────
    // If-conversion computes both arms unconditionally and blends. That is the
    // right trade for a couple of arithmetic ops, but not for an arm holding
    // transcendentals or a loop that no lane in this packet even wants.
    bool containsDiscard(const ExprAST* s) const;
    bool armWorthBranching(const ExprAST* s) const;

    // Structural generation passes
    void emitStmt(ExprAST* s);
    void emitMaskedArm(ExprAST* arm, const char* tag);
    void emitLoop(const ExprAST* node, ExprAST* cond, ExprAST* body, ExprAST* incr);
    void emitUniformLoop(ExprAST* cond, ExprAST* body, ExprAST* incr);
};

// An expression is uniform when nothing lane-dependent reaches it. Anything the
// switch does not model is reported divergent, so a new node kind degrades to
// today's behaviour rather than to a miscompile.
inline bool PacketEmitter::isUniformExpr(const ExprAST* e) const {
    if (!e) return true;
    using K = ExprAST::Kind;
    switch (e->getKind()) {
        case K::Number:
        case K::Boolean:
            return true;
        case K::Variable: {
            const auto* v = llvm::cast<VariableExprAST>(e);
            // Per-lane sources: shader inputs, the fragment/vertex position
            // builtins, and outputs (written through masked blends).
            if (varyings_.count(v->Name) || outputs_.count(v->Name)) return false;
            if (v->Name == "gl_FragCoord" || v->Name == "gl_VertexID") return false;
            // gl_InstanceID and module-level `uniform`s are lane-invariant.
            return !divergentVars_.count(v->Name);
        }
        case K::Unary:
            return isUniformExpr(llvm::cast<UnaryExprAST>(e)->Operand);
        case K::Binary: {
            const auto* b = llvm::cast<BinaryExprAST>(e);
            return isUniformExpr(b->LHS) && isUniformExpr(b->RHS);
        }
        case K::Ternary: {
            const auto* t = llvm::cast<TernaryExprAST>(e);
            return isUniformExpr(t->Cond) && isUniformExpr(t->ThenExpr) &&
                   isUniformExpr(t->ElseExpr);
        }
        case K::MemberAccess:
            return isUniformExpr(llvm::cast<MemberAccessExprAST>(e)->Object);
        case K::Call: {
            const auto* c = llvm::cast<CallExprAST>(e);
            for (const ExprAST* a : c->Args)
                if (!isUniformExpr(a)) return false;
            return true;
        }
        default:
            return false;
    }
}

// Break/continue make the trip count lane-dependent once they sit under a
// divergent condition. Rather than prove that case, any loop carrying either is
// left on the masked path. Nested loops own their own, so they are not searched.
inline bool PacketEmitter::hasBreakOrContinue(const ExprAST* s) const {
    if (!s) return false;
    using K = ExprAST::Kind;
    switch (s->getKind()) {
        case K::Break:
        case K::Continue:
            return true;
        case K::Block:
            for (const ExprAST* st : llvm::cast<BlockExprAST>(s)->Statements)
                if (hasBreakOrContinue(st)) return true;
            return false;
        case K::If: {
            const auto* i = llvm::cast<IfExprAST>(s);
            return hasBreakOrContinue(i->ThenExpr) || hasBreakOrContinue(i->ElseExpr);
        }
        default:
            return false;
    }
}

inline void PacketEmitter::scanUniformity(const ExprAST* s, bool divergentCF, bool& changed) {
    if (!s) return;
    using K = ExprAST::Kind;
    auto markDivergent = [&](const std::string& n) {
        if (divergentVars_.insert(n).second) changed = true;
    };
    switch (s->getKind()) {
        case K::Block:
            for (const ExprAST* st : llvm::cast<BlockExprAST>(s)->Statements)
                scanUniformity(st, divergentCF, changed);
            return;
        case K::Assignment: {
            const auto* a = llvm::cast<AssignmentExprAST>(s);
            if (divergentCF || !isUniformExpr(a->Init)) markDivergent(a->VarName);
            return;
        }
        case K::If: {
            // Assignments inside either arm keep their masked select, which a
            // scalar slot cannot express — so both arms count as divergent
            // control flow even when the condition itself is uniform.
            const auto* i = llvm::cast<IfExprAST>(s);
            scanUniformity(i->ThenExpr, true, changed);
            scanUniformity(i->ElseExpr, true, changed);
            return;
        }
        case K::For: {
            const auto* f = llvm::cast<ForExprAST>(s);
            scanUniformity(f->Init, divergentCF, changed);
            const bool uni =
                !divergentCF && isUniformExpr(f->Condition) && !hasBreakOrContinue(f->Body);
            if (uni) uniformLoops_.insert(s);
            else uniformLoops_.erase(s);
            scanUniformity(f->Body, !uni, changed);
            scanUniformity(f->Increment, !uni, changed);
            return;
        }
        case K::While: {
            const auto* w = llvm::cast<WhileExprAST>(s);
            const bool uni =
                !divergentCF && isUniformExpr(w->Condition) && !hasBreakOrContinue(w->Body);
            if (uni) uniformLoops_.insert(s);
            else uniformLoops_.erase(s);
            scanUniformity(w->Body, !uni, changed);
            return;
        }
        default:
            // MemberAssignment only ever targets outputs, which are lane-dependent
            // regardless; everything else declares nothing.
            return;
    }
}

inline void PacketEmitter::analyzeUniformity(const ExprAST* body) {
    divergentVars_.clear();
    uniformLoops_.clear();
    bool changed = true;
    while (changed) {
        changed = false;
        scanUniformity(body, false, changed);
    }
}

// `discard` updates live_, which is a plain SSA value rather than an alloca, so
// a definition inside a conditionally-executed block would not dominate the
// merge. Arms containing one keep the unconditional blended form.
inline bool PacketEmitter::containsDiscard(const ExprAST* s) const {
    if (!s) return false;
    using K = ExprAST::Kind;
    switch (s->getKind()) {
        case K::Discard:
            return true;
        case K::Block:
            for (const ExprAST* st : llvm::cast<BlockExprAST>(s)->Statements)
                if (containsDiscard(st)) return true;
            return false;
        case K::If: {
            const auto* i = llvm::cast<IfExprAST>(s);
            return containsDiscard(i->ThenExpr) || containsDiscard(i->ElseExpr);
        }
        case K::For:
            return containsDiscard(llvm::cast<ForExprAST>(s)->Body);
        case K::While:
            return containsDiscard(llvm::cast<WhileExprAST>(s)->Body);
        default:
            return false;
    }
}

// Guarding costs a mask reduction plus a branch, so it only pays when the arm
// holds real work: a call (transcendental, sqrt, texture fetch) or a loop. A
// handful of arithmetic ops stays cheaper as a straight blend.
inline bool PacketEmitter::armWorthBranching(const ExprAST* s) const {
    if (!s) return false;
    using K = ExprAST::Kind;
    switch (s->getKind()) {
        case K::Call:
        case K::For:
        case K::While:
            return true;
        case K::Block:
            for (const ExprAST* st : llvm::cast<BlockExprAST>(s)->Statements)
                if (armWorthBranching(st)) return true;
            return false;
        case K::Assignment:
            return armWorthBranching(llvm::cast<AssignmentExprAST>(s)->Init);
        case K::MemberAssignment:
            return armWorthBranching(llvm::cast<MemberAssignmentExprAST>(s)->Init);
        case K::If: {
            const auto* i = llvm::cast<IfExprAST>(s);
            return armWorthBranching(i->Condition) || armWorthBranching(i->ThenExpr) ||
                   armWorthBranching(i->ElseExpr);
        }
        case K::Unary:
            return armWorthBranching(llvm::cast<UnaryExprAST>(s)->Operand);
        case K::Binary: {
            const auto* b = llvm::cast<BinaryExprAST>(s);
            return armWorthBranching(b->LHS) || armWorthBranching(b->RHS);
        }
        case K::Ternary: {
            const auto* t = llvm::cast<TernaryExprAST>(s);
            return armWorthBranching(t->Cond) || armWorthBranching(t->ThenExpr) ||
                   armWorthBranching(t->ElseExpr);
        }
        case K::MemberAccess:
            return armWorthBranching(llvm::cast<MemberAccessExprAST>(s)->Object);
        default:
            return false;
    }
}

inline Type* PacketEmitter::velem(const glsl::Type* t) {
    // Matrices are held as rows*cols separate <W x float> slots, column-major,
    // so their element type is just float.
    if (t->isMatrix()) return f32_;
    const glsl::Type* e = t->isVector() ? t->elementType() : t;
    if (e->isFloat() || e->isDouble()) return f32_;
    if (e->isBool()) return i1_;
    return i32_;
}

inline unsigned PacketEmitter::compCount(const glsl::Type* t) {
    if (!t) return 0;
    if (t->isScalar()) return 1;
    if (t->isVector()) return t->vectorSize();
    // Column-major flat layout: element (row, col) lives at comps[col*rows + row],
    // matching the order GLSL passes columns to the constructor.
    if (t->isMatrix()) return t->matrixRows() * t->matrixCols();
    return 0;
}

inline Value* PacketEmitter::loadComp(Value* soa, unsigned slot) {
    Value* p = Builder->CreateInBoundsGEP(vty(f32_), soa, Builder->getInt32(slot), "vp");
    return Builder->CreateLoad(vty(f32_), p, "vload");
}

inline void PacketEmitter::storeComp(Value* soa, unsigned slot, Value* v) {
    Value* p = Builder->CreateInBoundsGEP(vty(f32_), soa, Builder->getInt32(slot), "op");
    Builder->CreateStore(v, p);
}

inline int swizzleIndex(char c) {
    switch (c) {
        case 'x':
        case 'r':
        case 's':
            return 0;
        case 'y':
        case 'g':
        case 't':
            return 1;
        case 'z':
        case 'b':
        case 'p':
            return 2;
        case 'w':
        case 'a':
        case 'q':
            return 3;
        default:
            return -1;
    }
}

inline PacketValue PacketEmitter::emitNumber(NumberExprAST* n) {
    const glsl::Type* t = n->getType();
    if (!t || !t->isScalar()) {
        bail();
        return {};
    }
    Value* s;
    if (t->isFloat())
        s = ConstantFP::get(f32_, n->Val);
    else if (t->isBool())
        s = ConstantInt::get(i1_, n->Val != 0.0);
    else
        s = ConstantInt::get(i32_, (int64_t)n->Val);
    return { { splat(s) }, t };
}

inline PacketValue PacketEmitter::emitVariable(VariableExprAST* v) {
    if (auto it = localVars_.find(v->Name); it != localVars_.end()) {
        LocalVar& lv = it->second;
        PacketValue pv;
        pv.ty = lv.ty;
        if (lv.uniform) {
            // Scalar slot, splatted back so every consumer sees the usual
            // <W x T>. The splat is folded away wherever the result is only
            // used uniformly again.
            Type* st = velem(lv.ty);
            for (AllocaInst* a : lv.slots)
                pv.comps.push_back(splat(Builder->CreateLoad(st, a, "uload")));
            return pv;
        }
        Type* et = vty(velem(lv.ty));
        for (AllocaInst* a : lv.slots)
            pv.comps.push_back(Builder->CreateLoad(et, a, "lload"));
        return pv;
    }
    if (auto it = varyings_.find(v->Name); it != varyings_.end()) {
        const Slot& s = it->second;
        PacketValue pv;
        pv.ty = v->getType();
        for (unsigned c = 0; c < s.ncomp; ++c)
            pv.comps.push_back(loadComp(varySoa_, s.off + c));
        return pv;
    }
    if (stage_ == ShaderStage::Fragment && v->Name == "gl_FragCoord") {
        PacketValue pv;
        pv.ty = v->getType();
        for (unsigned c = 0; c < 4; ++c)
            pv.comps.push_back(loadComp(fragSoa_, c));
        return pv;
    }
    if (stage_ == ShaderStage::Vertex && v->Name == "gl_VertexID") {
        std::vector<uint32_t> idx(kW);
        for (unsigned l = 0; l < kW; ++l)
            idx[l] = l;
        Value* iota = ConstantDataVector::get(*Context, idx);
        PacketValue pv;
        pv.ty = v->getType();
        pv.comps.push_back(Builder->CreateAdd(splat(vidBase_), iota, "vid"));
        return pv;
    }
    if (stage_ == ShaderStage::Vertex && v->Name == "gl_InstanceID") {
        return { { splat(iid_) }, v->getType() };
    }
    if (auto it = outAlloca_.find(v->Name); it != outAlloca_.end()) {
        PacketValue pv;
        pv.ty = v->getType();
        for (AllocaInst* slot : it->second)
            pv.comps.push_back(Builder->CreateLoad(vty(f32_), slot, "oload"));
        return pv;
    }
    if (TheModule) {
        if (auto* G = TheModule->getGlobalVariable(v->Name)) {
            const glsl::Type* t = v->getType();
            Value* loaded = Builder->CreateLoad(G->getValueType(), G, v->Name);
            PacketValue pv;
            pv.ty = t;
            unsigned nc = compCount(t);
            if (nc == 0) {
                bail("global '" + v->Name + "' of type " + (t ? t->toString() : std::string("?")));
                return {};
            }
            if (nc == 1) {
                pv.comps.push_back(splat(loaded));
            } else if (t->isMatrix()) {
                // A matrix global is %glsl.matCxR = { [C x <R x float>] }, not a
                // vector: peel the wrapper and the column array with
                // extractvalue, then read each column's lanes. The flat slot
                // order is column-major, comps[col*rows + row] (see compCount).
                // extractelement straight off the struct is ill-typed IR; LLVM
                // 18 happened to tolerate it, LLVM 22 crashes in the builder.
                unsigned rows = t->matrixRows(), cols = t->matrixCols();
                Value* colArr = Builder->CreateExtractValue(loaded, 0, "umat.cols");
                for (unsigned c = 0; c < cols; ++c) {
                    Value* col = Builder->CreateExtractValue(colArr, c, "umat.col");
                    for (unsigned r = 0; r < rows; ++r)
                        pv.comps.push_back(
                            splat(Builder->CreateExtractElement(col, Builder->getInt32(r))));
                }
            } else {
                for (unsigned c = 0; c < nc; ++c)
                    pv.comps.push_back(
                        splat(Builder->CreateExtractElement(loaded, Builder->getInt32(c))));
            }
            return pv;
        }
    }
    bail();
    return {};
}

inline PacketValue PacketEmitter::emitUnary(UnaryExprAST* u) {
    if (u->Op != TokenKind::Minus) {
        bail();
        return {};
    }
    PacketValue o = emit(u->Operand);
    if (bailed_ || !o.valid()) {
        bail();
        return {};
    }
    PacketValue r;
    r.ty = o.ty;
    // `-x` on an int lane (e.g. `int dy = -1;`) is an integer negate; fneg on
    // an integer vector is ill-typed IR that the module verifier rejects.
    for (Value* c : o.comps)
        r.comps.push_back(c->getType()->isFPOrFPVectorTy() ? Builder->CreateFNeg(c, "vneg")
                                                           : Builder->CreateNeg(c, "vneg"));
    return r;
}

inline PacketValue PacketEmitter::emitBinary(BinaryExprAST* b) {
    PacketValue l = emit(b->LHS);
    PacketValue r = emit(b->RHS);
    if (bailed_ || !l.valid() || !r.valid()) {
        bail();
        return {};
    }

    // ── Matrix products ──────────────────────────────────────────────────────
    // These are contractions, not element-wise pairings, so they have to be
    // intercepted before the broadcast/zip below — which would otherwise turn
    // mat3*mat3 into nine independent multiplies and silently give the wrong
    // answer. Matrix +/- matrix and matrix*scalar ARE element-wise and fall
    // through to the generic path unchanged.
    //
    // Layout is column-major: element (row, col) is comps[col*rows + row].
    // The dot products are emitted as fmul + fadd chains; each link consumes the
    // previous result, so the register allocator overlaps them instead of
    // keeping every slot of both operands live at once.
    if (b->Op == TokenKind::Multiply && (l.ty->isMatrix() || r.ty->isMatrix())) {
        auto at = [](const PacketValue& m, unsigned rows, unsigned row, unsigned col) {
            return m.comps[col * rows + row];
        };
        auto dot = [&](auto&& lhs, auto&& rhs, unsigned n) {
            Value* acc = nullptr;
            for (unsigned k = 0; k < n; ++k) {
                Value* p = Builder->CreateFMul(lhs(k), rhs(k), "mmul");
                acc = acc ? Builder->CreateFAdd(acc, p, "macc") : p;
            }
            return acc;
        };
        PacketValue out2;
        out2.ty = b->getType();

        if (l.ty->isMatrix() && r.ty->isMatrix()) {
            const unsigned lr = l.ty->matrixRows(), lc = l.ty->matrixCols();
            const unsigned rr = r.ty->matrixRows(), rc = r.ty->matrixCols();
            if (lc != rr || l.comps.size() != lr * lc || r.comps.size() != rr * rc) {
                bail();
                return {};
            }
            out2.comps.resize(lr * rc);
            for (unsigned col = 0; col < rc; ++col)
                for (unsigned row = 0; row < lr; ++row)
                    out2.comps[col * lr + row] =
                        dot([&](unsigned k) { return at(l, lr, row, k); },
                            [&](unsigned k) { return at(r, rr, k, col); }, lc);
            return out2;
        }
        if (l.ty->isMatrix() && r.ty->isVector()) {
            const unsigned lr = l.ty->matrixRows(), lc = l.ty->matrixCols();
            if (lc != r.comps.size() || l.comps.size() != lr * lc) {
                bail();
                return {};
            }
            out2.comps.resize(lr);
            for (unsigned row = 0; row < lr; ++row)
                out2.comps[row] = dot([&](unsigned k) { return at(l, lr, row, k); },
                                      [&](unsigned k) { return r.comps[k]; }, lc);
            return out2;
        }
        if (l.ty->isVector() && r.ty->isMatrix()) {
            // Row-vector product: result[col] = sum_k v[k] * M(k, col).
            const unsigned rr = r.ty->matrixRows(), rc = r.ty->matrixCols();
            if (rr != l.comps.size() || r.comps.size() != rr * rc) {
                bail();
                return {};
            }
            out2.comps.resize(rc);
            for (unsigned col = 0; col < rc; ++col)
                out2.comps[col] = dot([&](unsigned k) { return l.comps[k]; },
                                      [&](unsigned k) { return at(r, rr, k, col); }, rr);
            return out2;
        }
        // Remaining shape is matrix * scalar, which is element-wise; let the
        // generic broadcast below handle it.
    }

    auto broadcast = [](PacketValue& a, unsigned n) {
        if (a.comps.size() == 1 && n > 1) a.comps.assign(n, a.comps[0]);
    };
    unsigned n = std::max(l.comps.size(), r.comps.size());
    broadcast(l, n);
    broadcast(r, n);
    if (l.comps.size() != r.comps.size()) {
        bail();
        return {};
    }

    const glsl::Type* et = l.ty->isVector() ? l.ty->elementType() : l.ty;
    // Matrix slots are floats. Without this, mat+mat or mat*scalar — which are
    // element-wise and deliberately fall through to the generic path above —
    // would pick the integer opcode and emit an integer add on float vectors.
    bool isFloat = et->isFloat() || et->isDouble() || l.ty->isMatrix() || r.ty->isMatrix();

    PacketValue out;
    auto cmp = [&](CmpInst::Predicate fp, CmpInst::Predicate ip) {
        for (unsigned c = 0; c < n; ++c)
            out.comps.push_back(isFloat ? Builder->CreateFCmp(fp, l.comps[c], r.comps[c], "vcmp")
                                        : Builder->CreateICmp(ip, l.comps[c], r.comps[c], "vcmp"));
        out.ty = b->getType();
    };
    auto arith = [&](Instruction::BinaryOps fop, Instruction::BinaryOps iop) {
        for (unsigned c = 0; c < n; ++c)
            out.comps.push_back(
                Builder->CreateBinOp(isFloat ? fop : iop, l.comps[c], r.comps[c], "vbin"));
        out.ty = (l.ty->isVector() ? l.ty : r.ty);
    };
    switch (b->Op) {
        case TokenKind::Plus:
            arith(Instruction::FAdd, Instruction::Add);
            break;
        case TokenKind::Minus:
            arith(Instruction::FSub, Instruction::Sub);
            break;
        case TokenKind::Multiply:
            arith(Instruction::FMul, Instruction::Mul);
            break;
        case TokenKind::Divide:
            arith(Instruction::FDiv, Instruction::SDiv);
            break;
        case TokenKind::Less:
            cmp(CmpInst::FCMP_OLT, CmpInst::ICMP_SLT);
            break;
        case TokenKind::LessEqual:
            cmp(CmpInst::FCMP_OLE, CmpInst::ICMP_SLE);
            break;
        case TokenKind::Greater:
            cmp(CmpInst::FCMP_OGT, CmpInst::ICMP_SGT);
            break;
        case TokenKind::GreaterEqual:
            cmp(CmpInst::FCMP_OGE, CmpInst::ICMP_SGE);
            break;
        case TokenKind::Equal:
            cmp(CmpInst::FCMP_OEQ, CmpInst::ICMP_EQ);
            break;
        case TokenKind::NotEqual:
            cmp(CmpInst::FCMP_ONE, CmpInst::ICMP_NE);
            break;
        case TokenKind::And:
        case TokenKind::Or: {
            // Vector logical AND/OR (no short-circuiting). 
            // Since all expressions are pure and lanes may diverge, branching is 
            // inefficient. Both sides are fully evaluated, and the results are 
            // combined using bitwise operations.
            if (!et->isBool()) {
                bail();
                return {};
            }
            for (unsigned c = 0; c < n; ++c)
                out.comps.push_back(b->Op == TokenKind::And
                                        ? Builder->CreateAnd(l.comps[c], r.comps[c], "vand")
                                        : Builder->CreateOr(l.comps[c], r.comps[c], "vor"));
            out.ty = b->getType();
            break;
        }
        default:
            bail();
            return {};
    }
    return out;
}

inline PacketValue PacketEmitter::emitMember(MemberAccessExprAST* m) {
    PacketValue o = emit(m->Object);
    if (bailed_ || !o.valid()) {
        bail();
        return {};
    }
    PacketValue r;
    for (char c : m->Member) {
        int idx = swizzleIndex(c);
        if (idx < 0 || (unsigned)idx >= o.comps.size()) {
            bail();
            return {};
        }
        r.comps.push_back(o.comps[idx]);
    }
    r.ty = m->getType();
    return r;
}

inline PacketValue PacketEmitter::emitTernary(TernaryExprAST* t) {
    PacketValue cond = emit(t->Cond);
    PacketValue a = emit(t->ThenExpr);
    PacketValue e = emit(t->ElseExpr);
    if (bailed_ || !cond.valid() || !a.valid() || !e.valid()) {
        bail();
        return {};
    }
    if (cond.comps.size() != 1 || a.comps.size() != e.comps.size()) {
        bail();
        return {};
    }
    Value* mask = cond.comps[0];
    PacketValue r;
    r.ty = a.ty;
    for (unsigned c = 0; c < a.comps.size(); ++c)
        r.comps.push_back(Builder->CreateSelect(mask, a.comps[c], e.comps[c], "vsel"));
    return r;
}

inline PacketValue PacketEmitter::emitCtor(CallExprAST* c) {
    const std::string& C = c->Callee;
    unsigned want = (C == "float")  ? 1
                    : (C == "vec2") ? 2
                    : (C == "vec3") ? 3
                    : (C == "vec4") ? 4
                    : (C == "mat2") ? 4
                    : (C == "mat3") ? 9
                    : (C == "mat4") ? 16
                                    : 0;
    if (want == 0) {
        bail();
        return {};
    }
    // mat3(x) in GLSL is x on the diagonal, not x everywhere, so the
    // splat-a-single-scalar shortcut below would silently produce the wrong
    // matrix. Nothing in the suite uses it; refuse rather than guess.
    const bool isMat = (C == "mat2" || C == "mat3" || C == "mat4");
    if (isMat && c->Args.size() == 1) {
        bail();
        return {};
    }
    std::vector<Value*> comps;
    for (ExprAST* arg : c->Args) {
        PacketValue a = emit(arg);
        if (bailed_ || !a.valid()) {
            bail();
            return {};
        }
        const glsl::Type* ae = a.ty->isVector() ? a.ty->elementType() : a.ty;
        bool toFloat = ae && (ae->isInt() || ae->isUint());
        for (Value* cc : a.comps)
            comps.push_back(toFloat ? Builder->CreateSIToFP(cc, vty(f32_), "ctorf") : cc);
    }
    if (comps.size() == 1 && want > 1) comps.assign(want, comps[0]);
    if (comps.size() != want) {
        bail();
        return {};
    }
    PacketValue r;
    r.comps = std::move(comps);
    r.ty = c->getType();
    return r;
}

inline PacketValue PacketEmitter::emitBuiltin(CallExprAST* c) {
    const std::string& F = c->Callee;
    std::vector<PacketValue> a;
    for (ExprAST* arg : c->Args) {
        PacketValue p = emit(arg);
        if (bailed_ || !p.valid()) {
            bail();
            return {};
        }
        a.push_back(p);
    }
    auto bcast = [](PacketValue& p, unsigned n) {
        if (p.comps.size() == 1 && n > 1) p.comps.assign(n, p.comps[0]);
    };
    auto isF = [&](const PacketValue& p) {
        // A matrix is held as float slots, so it passes the float-argument gate
        // below. Without this, transpose/determinant/inverse are rejected by
        // that gate before the matrix block further down ever runs.
        if (p.ty->isMatrix()) return true;
        const glsl::Type* et = p.ty->isVector() ? p.ty->elementType() : p.ty;
        return et->isFloat() || et->isDouble();
    };
    // Every `unary` caller below passes the single argument c->Args[0], so this
    // is exactly the question "is the operand lane-invariant".
    const bool uniformArg = c->Args.size() == 1 && isUniformExpr(c->Args[0]);
    // Calls a <W x float> -> <W x float> helper from vec_math.bc. The body is
    // always_inline and the module is llvm-link'd in before opt -O3, so this
    // becomes straight-line vector arithmetic rather than a call.
    auto veclib = [&](const char* fn) -> PacketValue {
        // void (const <W x float>*, <W x float>*), matching vec_math.h. The
        // vector cannot cross the boundary by value: riscv64 does not
        // register-pass a 32-byte vector, so clang would emit
        // `void(ptr sret, ptr)` while this emitted `<W x float>(<W x float>)`.
        // llvm-link leaves those as two different functions, the definition
        // never binds to the call, and always_inline finds nothing to inline —
        // which is exactly what happened before, with 58 __vsinf calls surviving
        // into the optimized IR. SROA erases the store/load once inlined.
        Type* vt = vty(f32_);
        Type* ptrTy = PointerType::getUnqual(*Context);
        FunctionType* ft =
            FunctionType::get(Type::getVoidTy(*Context), { ptrTy, ptrTy }, false);
        FunctionCallee callee = TheModule->getOrInsertFunction(fn, ft);
        PacketValue r;
        r.ty = a[0].ty;
        for (Value* cc : a[0].comps) {
            AllocaInst* in = allocaEntry(vt, "vm.in");
            AllocaInst* out = allocaEntry(vt, "vm.out");
            Builder->CreateStore(cc, in);
            Builder->CreateCall(callee, { in, out });
            r.comps.push_back(Builder->CreateLoad(vt, out, "vm.r"));
        }
        return r;
    };
    auto unary = [&](Intrinsic::ID id) -> PacketValue {
        PacketValue r;
        r.ty = a[0].ty;
        for (Value* cc : a[0].comps) {
            if (uniformArg) {
                // Lane-invariant transcendental: compute it once on a scalar and
                // splat. The vector form is a trap on this backend — there is no
                // vector libm, so llvm.sin.v4f32 is scalarized into W separate
                // __sinf calls, W-1 of which recompute the same number.
                Value* s = Builder->CreateExtractElement(cc, Builder->getInt32(0), "uni.arg");
                r.comps.push_back(splat(Builder->CreateUnaryIntrinsic(id, s)));
            } else {
                r.comps.push_back(Builder->CreateUnaryIntrinsic(id, cc));
            }
        }
        return r;
    };
    auto binop = [&](auto make) -> PacketValue {
        unsigned n = std::max(a[0].comps.size(), a[1].comps.size());
        bcast(a[0], n);
        bcast(a[1], n);
        if (a[0].comps.size() != a[1].comps.size()) {
            bail();
            return {};
        }
        PacketValue r;
        r.ty = (a[0].ty->isVector() ? a[0].ty : a[1].ty);
        for (unsigned i = 0; i < n; ++i)
            r.comps.push_back(make(a[0].comps[i], a[1].comps[i]));
        return r;
    };
    auto dot = [&](const PacketValue& x, const PacketValue& y) -> Value* {
        Value* acc = nullptr;
        for (unsigned i = 0; i < x.comps.size(); ++i) {
            Value* p = Builder->CreateFMul(x.comps[i], y.comps[i]);
            acc = acc ? Builder->CreateFAdd(acc, p) : p;
        }
        return acc;
    };

    if (a.empty() || !isF(a[0])) {
        bail("builtin " + F + "() on a non-float argument");
        return {};
    }

    // Divergent sin/cos go to the vector implementations in vec_math.bc rather
    // than llvm.sin.vNf32, which llc would scalarize into W libm calls because
    // this target has no vector libm. A uniform argument still takes `unary`,
    // which emits one scalar call and splats — cheaper than any vector form.
    if (F == "sin" && a.size() == 1) return uniformArg ? unary(Intrinsic::sin) : veclib("__vsinf");
    if (F == "cos" && a.size() == 1) return uniformArg ? unary(Intrinsic::cos) : veclib("__vcosf");
    if (F == "sqrt" && a.size() == 1) return unary(Intrinsic::sqrt);
    if (F == "floor" && a.size() == 1) return unary(Intrinsic::floor);
    if (F == "exp" && a.size() == 1) return uniformArg ? unary(Intrinsic::exp) : veclib("__vexpf");
    if (F == "log" && a.size() == 1) return uniformArg ? unary(Intrinsic::log) : veclib("__vlogf");
    if (F == "abs" && a.size() == 1) return unary(Intrinsic::fabs);

    // ── Matrix builtins ──────────────────────────────────────────────────────
    // Written out on the column-major slots rather than reusing the scalar
    // codegen: every element here is genuinely per-lane (matrix_fs builds its
    // matrices from cos/sin of vUV), so there is no uniform matrix to compute
    // once and splat. determinant/inverse are given for mat2 and mat3 only;
    // mat4 inverse is ~100 operations and nothing in the suite asks for it.
    if ((F == "transpose" || F == "determinant" || F == "inverse") && a.size() == 1 &&
        a[0].ty && a[0].ty->isMatrix()) {
        const unsigned rows = a[0].ty->matrixRows(), cols = a[0].ty->matrixCols();
        if (a[0].comps.size() != rows * cols) {
            bail();
            return {};
        }
        auto m = [&](unsigned row, unsigned col) { return a[0].comps[col * rows + row]; };
        auto mul = [&](Value* x, Value* y) { return Builder->CreateFMul(x, y, "mm"); };
        auto sub = [&](Value* x, Value* y) { return Builder->CreateFSub(x, y, "ms"); };
        auto add = [&](Value* x, Value* y) { return Builder->CreateFAdd(x, y, "ma"); };
        // 2x2 minor, i.e. m(r0,c0)*m(r1,c1) - m(r0,c1)*m(r1,c0).
        auto minor2 = [&](unsigned r0, unsigned r1, unsigned c0, unsigned c1) {
            return sub(mul(m(r0, c0), m(r1, c1)), mul(m(r0, c1), m(r1, c0)));
        };

        if (F == "transpose") {
            PacketValue t;
            t.ty = c->getType();
            t.comps.resize(rows * cols);
            for (unsigned col = 0; col < cols; ++col)
                for (unsigned row = 0; row < rows; ++row)
                    t.comps[row * cols + col] = m(row, col);
            return t;
        }
        if (rows != cols || (rows != 2 && rows != 3)) {
            bail();
            return {};
        }
        Value* det = rows == 2 ? minor2(0, 1, 0, 1)
                               : add(sub(mul(m(0, 0), minor2(1, 2, 1, 2)),
                                         mul(m(0, 1), minor2(1, 2, 0, 2))),
                                     mul(m(0, 2), minor2(1, 2, 0, 1)));
        if (F == "determinant") return { { det }, c->getType() };

        // inverse = adjugate / det; the adjugate is the transposed cofactor
        // matrix, so the (row, col) entry below reads cofactor (col, row).
        PacketValue inv;
        inv.ty = c->getType();
        inv.comps.resize(rows * cols);
        // One reciprocal, then multiplies. Dividing each cofactor separately
        // would emit rows*cols vfdiv.vv, and vector divide is not pipelined on
        // this target the way multiply is — nine divides for one is a bad trade.
        Value* invDet =
            Builder->CreateFDiv(ConstantFP::get(det->getType(), 1.0), det, "mrcp");
        auto put = [&](unsigned row, unsigned col, Value* v) {
            inv.comps[col * rows + row] = Builder->CreateFMul(v, invDet, "minv");
        };
        if (rows == 2) {
            put(0, 0, m(1, 1));
            put(0, 1, Builder->CreateFNeg(m(0, 1), "mneg"));
            put(1, 0, Builder->CreateFNeg(m(1, 0), "mneg"));
            put(1, 1, m(0, 0));
        } else {
            put(0, 0, minor2(1, 2, 1, 2));
            put(0, 1, sub(mul(m(0, 2), m(2, 1)), mul(m(0, 1), m(2, 2))));
            put(0, 2, minor2(0, 1, 1, 2));
            put(1, 0, sub(mul(m(1, 2), m(2, 0)), mul(m(1, 0), m(2, 2))));
            put(1, 1, minor2(0, 2, 0, 2));
            put(1, 2, sub(mul(m(0, 2), m(1, 0)), mul(m(0, 0), m(1, 2))));
            put(2, 0, minor2(1, 2, 0, 1));
            put(2, 1, sub(mul(m(0, 1), m(2, 0)), mul(m(0, 0), m(2, 1))));
            put(2, 2, minor2(0, 1, 0, 1));
        }
        return inv;
    }
    // sign(x): -1 / 0 / +1, per GLSL. Two compares and two selects rather than
    // copysign, because copysign(1, -0.0) is -1 while GLSL requires 0.
    if (F == "sign" && a.size() == 1 && isF(a[0])) {
        PacketValue r;
        r.ty = a[0].ty;
        for (Value* cc : a[0].comps) {
            Type* vt = cc->getType();
            Value* zero = Constant::getNullValue(vt);
            Value* gt = Builder->CreateFCmpOGT(cc, zero, "sgn.gt");
            Value* lt = Builder->CreateFCmpOLT(cc, zero, "sgn.lt");
            Value* lo = Builder->CreateSelect(lt, ConstantFP::get(vt, -1.0), zero, "sgn.lo");
            r.comps.push_back(Builder->CreateSelect(gt, ConstantFP::get(vt, 1.0), lo, "sign"));
        }
        return r;
    }
    if (F == "fract" && a.size() == 1) {
        PacketValue r;
        r.ty = a[0].ty;
        for (Value* cc : a[0].comps)
            r.comps.push_back(Builder->CreateFSub(
                cc, Builder->CreateUnaryIntrinsic(Intrinsic::floor, cc), "fract"));
        return r;
    }
    if (F == "tan" && a.size() == 1) {
        PacketValue r;
        r.ty = a[0].ty;
        for (Value* cc : a[0].comps)
            r.comps.push_back(Builder->CreateFDiv(Builder->CreateUnaryIntrinsic(Intrinsic::sin, cc),
                                                  Builder->CreateUnaryIntrinsic(Intrinsic::cos, cc),
                                                  "tan"));
        return r;
    }
    if (F == "min" && a.size() == 2)
        return binop([&](Value* x, Value* y) {
            return Builder->CreateBinaryIntrinsic(Intrinsic::minnum, x, y);
        });
    if (F == "max" && a.size() == 2)
        return binop([&](Value* x, Value* y) {
            return Builder->CreateBinaryIntrinsic(Intrinsic::maxnum, x, y);
        });
    // pow(x, C) for a small whole C is a multiply chain, and RVV multiplies
    // vectors natively. Left as llvm.pow.vNf32 it is scalarized into W powf
    // calls — once sin was handled this was the single largest remaining libm
    // cost in the suite (20 of ocean's 41 calls, from exponents 48/3/256/8/16).
    // Repeated squaring rounds differently from powf, but these are specular
    // terms on values in [0,1] where the result is already near zero.
    if (F == "pow" && a.size() == 2) {
        if (auto* e = llvm::dyn_cast<NumberExprAST>(c->Args[1])) {
            const double v = e->Val;
            const long long n = (long long)v;
            // 1024 caps the expansion at ~20 multiplies; past that the libm
            // call is the better trade.
            if (v == (double)n && n >= 0 && n <= 1024) {
                PacketValue r;
                r.ty = a[0].ty;
                for (Value* base : a[0].comps) {
                    Value* acc = nullptr;
                    Value* cur = base;
                    for (long long k = n; k; k >>= 1) {
                        if (k & 1) acc = acc ? Builder->CreateFMul(acc, cur, "pow.acc") : cur;
                        if (k >> 1) cur = Builder->CreateFMul(cur, cur, "pow.sq");
                    }
                    r.comps.push_back(acc ? acc : ConstantFP::get(base->getType(), 1.0));
                }
                return r;
            }
        }
        return binop([&](Value* x, Value* y) {
            return Builder->CreateBinaryIntrinsic(Intrinsic::pow, x, y);
        });
    }
    if (F == "mod" && a.size() == 2)
        return binop([&](Value* x, Value* y) {
            Value* fl = Builder->CreateUnaryIntrinsic(Intrinsic::floor, Builder->CreateFDiv(x, y));
            return Builder->CreateFSub(x, Builder->CreateFMul(y, fl), "mod");
        });
    if (F == "clamp" && a.size() == 3) {
        unsigned n = a[0].comps.size();
        bcast(a[1], n);
        bcast(a[2], n);
        if (a[1].comps.size() != n || a[2].comps.size() != n) {
            bail();
            return {};
        }
        PacketValue r;
        r.ty = a[0].ty;
        for (unsigned i = 0; i < n; ++i) {
            Value* mx =
                Builder->CreateBinaryIntrinsic(Intrinsic::maxnum, a[0].comps[i], a[1].comps[i]);
            r.comps.push_back(Builder->CreateBinaryIntrinsic(Intrinsic::minnum, mx, a[2].comps[i]));
        }
        return r;
    }
    // fma(a, b, c): llvm.fma per component, as the scalar path emits it, so a
    // shader's explicit FMAs stay fused (RVV vfmadd) in packet mode too.
    if (F == "fma" && a.size() == 3) {
        unsigned n = std::max({a[0].comps.size(), a[1].comps.size(), a[2].comps.size()});
        bcast(a[0], n);
        bcast(a[1], n);
        bcast(a[2], n);
        if (a[0].comps.size() != n || a[1].comps.size() != n || a[2].comps.size() != n) {
            bail();
            return {};
        }
        PacketValue r;
        r.ty = c->getType();
        for (unsigned i = 0; i < n; ++i)
            r.comps.push_back(Builder->CreateIntrinsic(Intrinsic::fma, {a[0].comps[i]->getType()},
                                                       {a[0].comps[i], a[1].comps[i], a[2].comps[i]},
                                                       nullptr, "fma"));
        return r;
    }
    if (F == "mix" && a.size() == 3) {
        unsigned n = std::max(a[0].comps.size(), a[1].comps.size());
        bcast(a[0], n);
        bcast(a[1], n);
        bcast(a[2], n);
        if (a[0].comps.size() != n || a[1].comps.size() != n || a[2].comps.size() != n) {
            bail();
            return {};
        }
        PacketValue r;
        r.ty = (a[0].ty->isVector() ? a[0].ty : a[1].ty);
        for (unsigned i = 0; i < n; ++i) {
            Value* d = Builder->CreateFSub(a[1].comps[i], a[0].comps[i]);
            r.comps.push_back(
                Builder->CreateFAdd(a[0].comps[i], Builder->CreateFMul(d, a[2].comps[i]), "mix"));
        }
        return r;
    }
    if (F == "dot" && a.size() == 2 && a[0].comps.size() == a[1].comps.size()) {
        PacketValue r;
        r.ty = c->getType();
        r.comps.push_back(dot(a[0], a[1]));
        return r;
    }
    if (F == "length" && a.size() == 1) {
        PacketValue r;
        r.ty = c->getType();
        r.comps.push_back(Builder->CreateUnaryIntrinsic(Intrinsic::sqrt, dot(a[0], a[0])));
        return r;
    }
    if (F == "normalize" && a.size() == 1) {
        Value* len = Builder->CreateUnaryIntrinsic(Intrinsic::sqrt, dot(a[0], a[0]));
        PacketValue r;
        r.ty = a[0].ty;
        for (Value* cc : a[0].comps)
            r.comps.push_back(Builder->CreateFDiv(cc, len, "norm"));
        return r;
    }
    if (F == "step" && a.size() == 2) {
        unsigned n = a[1].comps.size();
        bcast(a[0], n);
        if (a[0].comps.size() != n) {
            bail();
            return {};
        }
        Value *one = ConstantFP::get(vty(f32_), 1.0), *zero = ConstantFP::get(vty(f32_), 0.0);
        PacketValue r;
        r.ty = a[1].ty;
        for (unsigned i = 0; i < n; ++i) {
            Value* ge = Builder->CreateFCmpOGE(a[1].comps[i], a[0].comps[i], "stepge");
            r.comps.push_back(Builder->CreateSelect(ge, one, zero, "step"));
        }
        return r;
    }
    if (F == "smoothstep" && a.size() == 3) {
        unsigned n = a[2].comps.size();
        bcast(a[0], n);
        bcast(a[1], n);
        if (a[0].comps.size() != n || a[1].comps.size() != n) {
            bail();
            return {};
        }
        Value *z = ConstantFP::get(vty(f32_), 0.0), *one = ConstantFP::get(vty(f32_), 1.0);
        Value *three = ConstantFP::get(vty(f32_), 3.0), *two = ConstantFP::get(vty(f32_), 2.0);
        PacketValue r;
        r.ty = a[2].ty;
        for (unsigned i = 0; i < n; ++i) {
            Value* num = Builder->CreateFSub(a[2].comps[i], a[0].comps[i]);
            Value* den = Builder->CreateFSub(a[1].comps[i], a[0].comps[i]);
            Value* t = Builder->CreateFDiv(num, den);
            t = Builder->CreateBinaryIntrinsic(Intrinsic::maxnum, t, z);
            t = Builder->CreateBinaryIntrinsic(Intrinsic::minnum, t, one);
            Value* p = Builder->CreateFSub(three, Builder->CreateFMul(two, t));
            r.comps.push_back(Builder->CreateFMul(Builder->CreateFMul(t, t), p, "smoothstep"));
        }
        return r;
    }
    bail("builtin " + F + "()");
    return {};
}

inline PacketValue PacketEmitter::emitTexture(CallExprAST* c) {
    if (c->Args.size() < 2) {
        bail();
        return {};
    }
    PacketValue uv = emit(c->Args[1]);
    if (bailed_ || !uv.valid() || (uv.comps.size() != 2 && uv.comps.size() != 3)) {
        bail();
        return {};
    }

    // A vec3 coordinate is ambiguous on its own — sampler3D, samplerCube and
    // sampler2DArray all take one — so the sampler's own type decides, exactly
    // as codegen_state.cpp does for the scalar path. Anything else (shadow
    // samplers, a sampler passed as a parameter rather than named) is refused
    // rather than guessed at.
    const char* fname = "__tex2d_sample";
    if (uv.comps.size() == 3) {
        const glsl::Type* st = c->Args[0]->getType();
        const std::string sn = st ? st->toString() : std::string();
        if (sn == "sampler3D") fname = "__tex3d_sample";
        else if (sn == "samplerCube") fname = "__texcube_sample";
        else if (sn == "sampler2DArray") fname = "__tex2darray_sample";
        else {
            bail();
            return {};
        }
    }

    auto* ptrTy = PointerType::getUnqual(*Context);
    auto* voidTy = Type::getVoidTy(*Context);
    // Signature matches codegen_state.cpp: (sampler, i32 slot, coords..., out).
    Function* fn = TheModule->getFunction(fname);
    if (!fn) {
        std::vector<Type*> params = { ptrTy, i32_, f32_, f32_ };
        if (uv.comps.size() == 3) params.push_back(f32_);
        params.push_back(ptrTy);
        auto* FT = FunctionType::get(voidTy, params, false);
        fn = Function::Create(FT, Function::ExternalLinkage, fname, TheModule.get());
    }
    // Binding slot of the sampler uniform, so the runtime reads the right texture.
    int slot = 0;
    if (auto* var = llvm::dyn_cast<VariableExprAST>(c->Args[0]))
        if (auto* g = TheModule->getGlobalVariable(var->Name))
            if (auto* md = g->getMetadata("shader.binding"))
                slot = (int)llvm::mdconst::extract<llvm::ConstantInt>(
                           md->getOperand(0))->getSExtValue();
    Value* slotV = Builder->getInt32(slot);

    // 2D: one call to vec_math's __vtex2d_sample for all lanes (vector
    // filter, one gather per neighbour and channel). Pointers rather than
    // vectors cross the call for the ABI reason given at `veclib`.
    if (uv.comps.size() == 2) {
        Type* vt = vty(f32_);
        FunctionType* ft = FunctionType::get(voidTy, { i32_, ptrTy, ptrTy, ptrTy }, false);
        FunctionCallee vfn = TheModule->getOrInsertFunction("__vtex2d_sample", ft);
        AllocaInst* u = allocaEntry(vt, "vtex.u");
        AllocaInst* v = allocaEntry(vt, "vtex.v");
        AllocaInst* out = allocaEntry(ArrayType::get(vt, 4), "vtex.out");
        Builder->CreateStore(uv.comps[0], u);
        Builder->CreateStore(uv.comps[1], v);
        Builder->CreateCall(vfn, { slotV, u, v, out });
        PacketValue r;
        r.ty = c->getType();
        for (unsigned k = 0; k < 4; ++k)
            r.comps.push_back(Builder->CreateLoad(
                vt, Builder->CreateConstInBoundsGEP2_32(ArrayType::get(vt, 4), out, 0, k), "vtex.c"));
        return r;
    }

    auto* vec4Ty = FixedVectorType::get(f32_, 4);
    AllocaInst* tmp = allocaEntry(vec4Ty, "tex.lane");
    Value* nullSampler = ConstantPointerNull::get(ptrTy);

    PacketValue r;
    r.ty = c->getType();
    for (unsigned k = 0; k < 4; ++k)
        r.comps.push_back(UndefValue::get(vty(f32_)));
    for (unsigned l = 0; l < kW; ++l) {
        // The sampler is scalar, so each lane is fetched separately and the
        // results are reassembled — the same shape the 2D path already used.
        std::vector<Value*> args = { nullSampler, slotV };
        for (Value* comp : uv.comps)
            args.push_back(Builder->CreateExtractElement(comp, Builder->getInt32(l), "tc"));
        args.push_back(tmp);
        Builder->CreateCall(fn, args);
        Value* rgba = Builder->CreateLoad(vec4Ty, tmp, "rgba");
        for (unsigned k = 0; k < 4; ++k)
            r.comps[k] = Builder->CreateInsertElement(
                r.comps[k], Builder->CreateExtractElement(rgba, Builder->getInt32(k)),
                Builder->getInt32(l));
    }
    return r;
}

// Read of a storage buffer element, buf[i], with a per-lane index: one
// masked gather per component. Only float scalars and vectors are handled
// (everything the IP1 STREAM shaders read); anything else bails to scalar.
// The buffer is the module's `external global ptr` named after it (see
// SsboLoadLowering in ShaderToLLVM.cpp), and the element stride is the
// LLVM alloc size of the element type the scalar path GEPs with:
// float 4, vec2 8, vec3/vec4 16 bytes. Inactive lanes (packet tails,
// outside the triangle, a branch not taken) may hold garbage indices, so
// the gather is masked with the effective mask and yields 0 there.
inline PacketValue PacketEmitter::emitSsboLoad(MatrixAccessExprAST* e) {
    auto* var = llvm::dyn_cast<VariableExprAST>(e->Object);
    const glsl::Type* t = e->getType();
    if (!var || e->Index2 || !t || !TheModule || localVars_.count(var->Name)) {
        bail();
        return {};
    }
    GlobalVariable* G = TheModule->getGlobalVariable(var->Name);
    if (!G || !G->isDeclaration() || !G->getValueType()->isPointerTy() ||
        G->getMetadata("shader.sampler.kind")) {
        bail();
        return {};
    }
    const glsl::Type* et = t->isVector() ? t->elementType() : t;
    const unsigned nc = t->isVector() ? compCount(t) : 1;
    if (!et || !et->isFloat() || t->isMatrix() || nc == 0 || nc > 4) {
        bail();
        return {};
    }
    const uint64_t stride = nc == 1 ? 4 : nc == 2 ? 8 : 16;
    PacketValue idx = emit(e->Index);
    if (bailed_ || idx.comps.size() != 1 || !idx.ty || !(idx.ty->isInt() || idx.ty->isUint())) {
        bail();
        return {};
    }
    Type* i8 = Type::getInt8Ty(*Context);
    Type* i64 = Type::getInt64Ty(*Context);
    Type* ptrTy = PointerType::getUnqual(*Context);
    LoadInst* base = Builder->CreateLoad(ptrTy, G, var->Name + ".base");
    base->setMetadata(LLVMContext::MD_invariant_load, MDNode::get(*Context, {}));
    Value* i = idx.ty->isUint() ? Builder->CreateZExt(idx.comps[0], vty(i64), "sidx")
                                : Builder->CreateSExt(idx.comps[0], vty(i64), "sidx");
    Value* byteOff = Builder->CreateMul(i, splat(ConstantInt::get(i64, stride)), "soff");
    Value* m = effMask();
    Value* zero = splat(ConstantFP::get(f32_, 0.0));
    PacketValue r;
    r.ty = t;
    for (unsigned c = 0; c < nc; ++c) {
        Value* off = c ? Builder->CreateAdd(byteOff, splat(ConstantInt::get(i64, 4 * c)), "soffc") : byteOff;
        Value* ptrs = Builder->CreateGEP(i8, base, off, "sptr");
        r.comps.push_back(Builder->CreateMaskedGather(vty(f32_), ptrs, Align(4), m, zero, "sload"));
    }
    return r;
}

inline PacketValue PacketEmitter::emit(ExprAST* e) {
    if (!e || bailed_) {
        bail();
        return {};
    }
    using K = ExprAST::Kind;
    switch (e->getKind()) {
        case K::Number:
            return emitNumber(llvm::cast<NumberExprAST>(e));
        case K::Boolean: {
            auto* be = llvm::cast<BooleanExprAST>(e);
            return { { splat(ConstantInt::get(i1_, be->Val)) }, e->getType() };
        }
        case K::Variable:
            return emitVariable(llvm::cast<VariableExprAST>(e));
        case K::Unary:
            return emitUnary(llvm::cast<UnaryExprAST>(e));
        case K::Binary:
            return emitBinary(llvm::cast<BinaryExprAST>(e));
        case K::MemberAccess:
            return emitMember(llvm::cast<MemberAccessExprAST>(e));
        case K::Ternary:
            return emitTernary(llvm::cast<TernaryExprAST>(e));
        case K::MatrixAccess:
            return emitSsboLoad(llvm::cast<MatrixAccessExprAST>(e));
        case K::Call: {
            auto* c = llvm::cast<CallExprAST>(e);
            const std::string& F = c->Callee;
            if (F == "texture") return emitTexture(c);
            if (F == "int" && c->Args.size() == 1) {
                // int(x): truncation toward zero per lane (fptosi), as GLSL.
                PacketValue a = emit(c->Args[0]);
                if (bailed_ || a.comps.size() != 1) {
                    bail();
                    return {};
                }
                const glsl::Type* at = a.ty;
                Value* v = a.comps[0];
                if (at && at->isFloat())
                    v = Builder->CreateFPToSI(v, vty(i32_), "toint");
                else if (!at || !(at->isInt() || at->isUint())) {
                    bail("int() of a non-numeric value");
                    return {};
                }
                return { { v }, e->getType() };
            }
            if (F == "float" || F == "vec2" || F == "vec3" || F == "vec4" || F == "mat2" ||
                F == "mat3" || F == "mat4")
                return emitCtor(c);
            return emitBuiltin(c);  // math builtins; bails if unknown
        }
        case K::ImplicitCast: {
            // Widening that doesn't change packet shape: pass through
            // float<-float; int->float per component.
            auto* ic = llvm::cast<ImplicitCastExprAST>(e);
            PacketValue in = emit(ic->Operand);
            if (bailed_ || !in.valid()) {
                bail();
                return {};
            }
            const glsl::Type* dt = ic->getType();
            const glsl::Type* de = dt->isVector() ? dt->elementType() : dt;
            const glsl::Type* se = in.ty->isVector() ? in.ty->elementType() : in.ty;
            if (se->isFloat() && de->isFloat()) {
                in.ty = dt;
                return in;
            }
            if ((se->isInt() || se->isUint()) && de->isFloat()) {
                PacketValue r;
                r.ty = dt;
                for (Value* cc : in.comps)
                    r.comps.push_back(Builder->CreateSIToFP(cc, vty(f32_), "vcvt"));
                return r;
            }
            bail("implicit cast " + in.ty->toString() + " -> " + dt->toString());
            return {};
        }
        default:
            bail("expression kind " + std::to_string(static_cast<int>(e->getKind())));
            return {};
    }
}

inline void PacketEmitter::emitStmt(ExprAST* s) {
    if (!s || bailed_) {
        bail();
        return;
    }
    using K = ExprAST::Kind;
    switch (s->getKind()) {
        case K::Block:
            for (ExprAST* st : llvm::cast<BlockExprAST>(s)->Statements)
                emitStmt(st);
            return;
        case K::Assignment: {
            auto* a = llvm::cast<AssignmentExprAST>(s);
            PacketValue v = emit(a->Init);
            if (bailed_ || !v.valid()) {
                bail();
                return;
            }
            if (auto it = outAlloca_.find(a->VarName); it != outAlloca_.end()) {
                std::vector<AllocaInst*>& acc = it->second;
                if (v.comps.size() != acc.size()) {
                    bail();
                    return;
                }
                Type* et = vty(f32_);
                for (unsigned c = 0; c < acc.size(); ++c)
                    Builder->CreateStore(blend(v.comps[c], Builder->CreateLoad(et, acc[c], "old")),
                                         acc[c]);
                return;
            }
            LocalVar& lv = localVars_[a->VarName];
            if (lv.slots.empty()) {
                lv.ty = v.ty;
                lv.uniform = !divergentVars_.count(a->VarName);
                Type* et = lv.uniform ? velem(v.ty) : static_cast<Type*>(vty(velem(v.ty)));
                for (unsigned c = 0; c < v.comps.size(); ++c) {
                    AllocaInst* slot = allocaEntry(et, lv.uniform ? "uloc" : "loc");
                    // Zero-init like the output allocas (see below): a masked-off
                    // lane in a boundary packet blends against the slot's prior
                    // value, which must be a defined 0, not undef.
                    Builder->CreateStore(Constant::getNullValue(et), slot);
                    lv.slots.push_back(slot);
                }
            }
            if (lv.slots.size() != v.comps.size()) {
                bail();
                return;
            }
            if (lv.uniform) {
                // The analysis only marks a local uniform when every assignment
                // to it sits outside any `if` and outside any divergent loop, so
                // the mask is all-ones here and no blend is needed. Lane 0 is
                // representative because the value is lane-invariant.
                for (unsigned c = 0; c < v.comps.size(); ++c)
                    Builder->CreateStore(
                        Builder->CreateExtractElement(v.comps[c], Builder->getInt32(0), "uni"),
                        lv.slots[c]);
                return;
            }
            Type* et = vty(velem(lv.ty));
            for (unsigned c = 0; c < v.comps.size(); ++c)
                Builder->CreateStore(blend(v.comps[c], Builder->CreateLoad(et, lv.slots[c], "old")),
                                     lv.slots[c]);
            return;
        }
        case K::MemberAssignment: {
            auto* ma = llvm::cast<MemberAssignmentExprAST>(s);
            auto* obj = llvm::dyn_cast<VariableExprAST>(ma->Object);
            if (!obj) {
                bail();
                return;
            }
            auto it = outAlloca_.find(obj->Name);
            if (it == outAlloca_.end()) {
                bail();
                return;
            }
            PacketValue v = emit(ma->Init);
            if (bailed_ || !v.valid() || v.comps.size() != ma->Member.size()) {
                bail();
                return;
            }
            std::vector<AllocaInst*>& acc = it->second;
            Type* et = vty(f32_);
            for (unsigned k = 0; k < ma->Member.size(); ++k) {
                int idx = swizzleIndex(ma->Member[k]);
                if (idx < 0 || (unsigned)idx >= acc.size()) {
                    bail();
                    return;
                }
                Builder->CreateStore(blend(v.comps[k], Builder->CreateLoad(et, acc[idx], "old")),
                                     acc[idx]);
            }
            return;
        }
        case K::If: {
            auto* iff = llvm::cast<IfExprAST>(s);
            PacketValue cond = emit(iff->Condition);
            if (bailed_ || !cond.valid() || cond.comps.size() != 1) {
                bail();
                return;
            }
            Value* condMask = cond.comps[0];
            Value* saved = mask_;
            mask_ = Builder->CreateAnd(saved, condMask, "then.mask");
            emitMaskedArm(iff->ThenExpr, "then");
            if (iff->ElseExpr) {
                mask_ =
                    Builder->CreateAnd(saved, Builder->CreateNot(condMask, "ncond"), "else.mask");
                emitMaskedArm(iff->ElseExpr, "else");
            }
            mask_ = saved;
            return;
        }
        case K::Discard: {
            live_ = Builder->CreateAnd(live_, Builder->CreateNot(effMask(), "ndisc"), "live");
            return;
        }
        case K::For: {
            auto* f = llvm::cast<ForExprAST>(s);
            emitStmt(f->Init);
            emitLoop(s, f->Condition, f->Body, f->Increment);
            return;
        }
        case K::While: {
            auto* w = llvm::cast<WhileExprAST>(s);
            emitLoop(s, w->Condition, w->Body, nullptr);
            return;
        }
        case K::Break: {
            if (!la_ || !em_) {
                bail();
                return;
            }
            Value* e = effMask();
            Value* ne = Builder->CreateNot(e, "nbrk");
            Builder->CreateStore(
                Builder->CreateAnd(Builder->CreateLoad(vty(i1_), em_, "em"), ne, "em.brk"), em_);
            Builder->CreateStore(
                Builder->CreateAnd(Builder->CreateLoad(vty(i1_), la_, "la"), ne, "la.brk"), la_);
            return;
        }
        case K::Continue: {
            if (!em_) {
                bail();
                return;
            }
            Value* ne = Builder->CreateNot(effMask(), "ncont");
            Builder->CreateStore(
                Builder->CreateAnd(Builder->CreateLoad(vty(i1_), em_, "em"), ne, "em.cont"), em_);
            return;
        }
        default:
            bail("statement kind " + std::to_string(static_cast<int>(s->getKind())));
            return;
    }
}

// Emits one arm of an `if`. Every store inside is select(mask, new, old), which
// is a no-op for an all-false mask — so when no lane wants the arm, the whole
// block can be jumped over and the result is observationally identical. The
// guard uses effMask(): break/continue and nested ifs only ever clear bits, so
// an all-false mask here stays all-false throughout the arm.
inline void PacketEmitter::emitMaskedArm(ExprAST* arm, const char* tag) {
    if (!arm || bailed_ || containsDiscard(arm) || !armWorthBranching(arm)) {
        emitStmt(arm);
        return;
    }
    Function* F = entryBB_->getParent();
    auto* runBB = BasicBlock::Create(*Context, std::string(tag) + ".run", F);
    auto* skipBB = BasicBlock::Create(*Context, std::string(tag) + ".skip", F);
    Builder->CreateCondBr(Builder->CreateOrReduce(effMask()), runBB, skipBB);

    Builder->SetInsertPoint(runBB);
    emitStmt(arm);
    if (!Builder->GetInsertBlock()->getTerminator()) Builder->CreateBr(skipBB);

    Builder->SetInsertPoint(skipBB);
}

// Lane-independent trip count: no per-iteration mask, no or-reduce latch. The
// condition is still emitted as <W x i1> (every consumer expects that shape) but
// the branch takes lane 0, and InstCombine folds extractelement(splat cmp, 0)
// back to a scalar compare over the scalar induction variable. That is the whole
// point — SCEV can then compute the trip count and LoopFullUnroll can fire,
// which is what makes the per-iteration constants fold.
inline void PacketEmitter::emitUniformLoop(ExprAST* cond, ExprAST* body, ExprAST* incr) {
    Function* F = entryBB_->getParent();
    auto* hdr = BasicBlock::Create(*Context, "uloop.header", F);
    auto* bodyBB = BasicBlock::Create(*Context, "uloop.body", F);
    auto* exitBB = BasicBlock::Create(*Context, "uloop.exit", F);
    Builder->CreateBr(hdr);

    Builder->SetInsertPoint(hdr);
    if (liveSlot_) live_ = Builder->CreateLoad(vty(i1_), liveSlot_, "live.hdr");
    PacketValue c = emit(cond);
    if (bailed_ || !c.valid() || c.comps.size() != 1) {
        bail();
        return;
    }
    Builder->CreateCondBr(
        Builder->CreateExtractElement(c.comps[0], Builder->getInt32(0), "uni.cond"), bodyBB,
        exitBB);

    // mask_ is deliberately left alone: every lane runs every iteration, so the
    // enclosing mask already describes exactly who is executing.
    Builder->SetInsertPoint(bodyBB);
    emitStmt(body);
    if (incr) emitStmt(incr);
    if (!Builder->GetInsertBlock()->getTerminator()) {
        if (liveSlot_) Builder->CreateStore(live_, liveSlot_);
        Builder->CreateBr(hdr);
    }

    Builder->SetInsertPoint(exitBB);
    if (liveSlot_) live_ = Builder->CreateLoad(vty(i1_), liveSlot_, "live.exit");
}

inline void PacketEmitter::emitLoop(const ExprAST* node, ExprAST* cond, ExprAST* body,
                                    ExprAST* incr) {
    if (bailed_) return;
    // live_ is a plain SSA value (see containsDiscard). A discard in the body
    // would redefine it inside the loop, where that definition dominates
    // neither the next iteration's header nor the exit — invalid IR. For such
    // a loop live_ goes through an alloca: stored before the loop and at the
    // back edge, reloaded in the header and at the exit. Loops without a
    // discard are emitted exactly as before.
    AllocaInst* savedLiveSlot = liveSlot_;
    if (containsDiscard(body)) {
        liveSlot_ = allocaEntry(vty(i1_), "live.loop");
        Builder->CreateStore(live_, liveSlot_);
    }
    struct RestoreLiveSlot {
        AllocaInst*& slot; AllocaInst* saved;
        ~RestoreLiveSlot() { slot = saved; }
    } restoreLiveSlot{liveSlot_, savedLiveSlot};
    if (uniformLoops_.count(node)) {
        emitUniformLoop(cond, body, incr);
        return;
    }
    Value* enterMask = mask_;
    AllocaInst* la = allocaEntry(vty(i1_), "loop.active");
    AllocaInst* em = allocaEntry(vty(i1_), "loop.iter");
    Builder->CreateStore(enterMask, la);
    AllocaInst *savedLa = la_, *savedEm = em_;
    la_ = la;
    em_ = em;

    Function* F = entryBB_->getParent();
    auto* hdr = BasicBlock::Create(*Context, "loop.header", F);
    auto* bodyBB = BasicBlock::Create(*Context, "loop.body", F);
    auto* exitBB = BasicBlock::Create(*Context, "loop.exit", F);
    Builder->CreateBr(hdr);

    Builder->SetInsertPoint(hdr);
    if (liveSlot_) live_ = Builder->CreateLoad(vty(i1_), liveSlot_, "live.hdr");
    Value* active = Builder->CreateLoad(vty(i1_), la, "active");
    mask_ = active;
    em_ = nullptr;
    PacketValue c = emit(cond);
    em_ = em;
    if (bailed_ || !c.valid() || c.comps.size() != 1) {
        la_ = savedLa;
        em_ = savedEm;
        bail();
        return;
    }
    Value* na = Builder->CreateAnd(active, c.comps[0], "active.cond");
    Builder->CreateStore(na, la);
    Builder->CreateCondBr(Builder->CreateOrReduce(na), bodyBB, exitBB);

    Builder->SetInsertPoint(bodyBB);
    Builder->CreateStore(Builder->CreateLoad(vty(i1_), la, "iter0"), em);
    mask_ = Builder->CreateLoad(vty(i1_), la, "body.base");
    emitStmt(body);
    if (incr) {
        em_ = nullptr;
        mask_ = Builder->CreateLoad(vty(i1_), la, "incr.mask");
        emitStmt(incr);
        em_ = em;
    }
    if (!Builder->GetInsertBlock()->getTerminator()) {
        if (liveSlot_) Builder->CreateStore(live_, liveSlot_);
        Builder->CreateBr(hdr);
    }

    Builder->SetInsertPoint(exitBB);
    if (liveSlot_) live_ = Builder->CreateLoad(vty(i1_), liveSlot_, "live.exit");
    la_ = savedLa;
    em_ = savedEm;
    mask_ = enterMask;
}

inline bool PacketEmitter::run(const std::vector<ExprAST*>& program) {
    if (!Context || !Builder || !TheModule) return false;
    f32_ = Type::getFloatTy(*Context);
    i32_ = Type::getInt32Ty(*Context);
    i1_ = Type::getInt1Ty(*Context);

    FunctionAST* entry = nullptr;
    for (ExprAST* n : program) {
        if (auto* fn = llvm::dyn_cast_or_null<FunctionAST>(n))
            if (fn->Attrs.isEntry && fn->Attrs.stage &&
                (*fn->Attrs.stage == ShaderStage::Fragment ||
                 *fn->Attrs.stage == ShaderStage::Vertex)) {
                entry = fn;
                break;
            }
    }
    if (!entry || !entry->Body) return fail("no vertex/fragment entry");
    stage_ = *entry->Attrs.stage;
    const bool isVS = (stage_ == ShaderStage::Vertex);

    auto compOf = [&](const std::string& tn) -> unsigned {
        if (tn == "float") return 1;
        if (tn == "vec2") return 2;
        if (tn == "vec3") return 3;
        if (tn == "vec4") return 4;
        return 0;
    };

    unsigned vOff = 0, oOff = 0;
    if (isVS) {
        outputs_["gl_Position"] = { 0, 4, nullptr };
        oOff = 4;
    }
    for (ExprAST* n : program) {
        auto* sv = llvm::dyn_cast_or_null<StageVarDeclAST>(n);
        if (!sv) continue;
        unsigned nc = compOf(sv->TypeName);
        if (nc == 0) return fail("stage variable of type " + sv->TypeName);
        if (sv->isInput) {
            varyings_[sv->Name] = { vOff, nc, nullptr };
            vOff += nc;
        } else {
            outputs_[sv->Name] = { oOff, nc, nullptr };
            oOff += nc;
        }
    }

    auto* ptrTy = PointerType::getUnqual(*Context);
    auto* voidTy = Type::getVoidTy(*Context);
    const char* fname = isVS ? "vs_packet" : "fs_packet";
    if (TheModule->getFunction(fname)) return fail(std::string(fname) + " already defined");
    auto* fnTy = isVS ? FunctionType::get(voidTy, { ptrTy, i32_, i32_, ptrTy }, false)
                      : FunctionType::get(voidTy, { ptrTy, ptrTy, ptrTy, ptrTy }, false);
    auto* F = Function::Create(fnTy, Function::ExternalLinkage, fname, TheModule.get());
    auto ai = F->arg_begin();
    if (isVS) {
        varySoa_ = &*ai++;
        varySoa_->setName("in_soa");
        vidBase_ = &*ai++;
        vidBase_->setName("vid_base");
        iid_ = &*ai++;
        iid_->setName("iid");
        outSoa_ = &*ai;
        outSoa_->setName("out_soa");
    } else {
        varySoa_ = &*ai++;
        varySoa_->setName("vary_soa");
        fragSoa_ = &*ai++;
        fragSoa_->setName("frag_soa");
        outSoa_ = &*ai++;
        outSoa_->setName("out_soa");
        liveSoa_ = &*ai;
        liveSoa_->setName("live_out");
    }

    auto* saved = Builder->GetInsertBlock();
    auto* BB = BasicBlock::Create(*Context, "entry", F);
    Builder->SetInsertPoint(BB);
    entryBB_ = BB;

    entryMask_ = Constant::getAllOnesValue(vty(i1_));
    mask_ = entryMask_;
    live_ = entryMask_;
    for (auto& [name, sl] : outputs_) {
        auto& slots = outAlloca_[name];
        for (unsigned c = 0; c < sl.ncomp; ++c) {
            AllocaInst* a = allocaEntry(vty(f32_), "out");
            Builder->CreateStore(ConstantAggregateZero::get(vty(f32_)), a);
            slots.push_back(a);
        }
    }

    // Needs varyings_/outputs_ populated (the divergent roots) and must run
    // before any slot is allocated, since it decides scalar vs vector storage.
    analyzeUniformity(entry->Body);

    emitStmt(entry->Body);

    if (!bailed_) {
        for (auto& [name, sl] : outputs_)
            for (unsigned c = 0; c < sl.ncomp; ++c)
                storeComp(outSoa_, sl.off + c,
                          Builder->CreateLoad(vty(f32_), outAlloca_[name][c], "outf"));
        if (!isVS) {
            Value* liveI32 = Builder->CreateSExt(live_, vty(i32_), "live.i32");
            Builder->CreateStore(liveI32, liveSoa_);
        }
    }

    Builder->CreateRetVoid();
    if (saved) Builder->SetInsertPoint(saved);

    if (bailed_) {
        F->eraseFromParent();
        return false;
    }
    return true;
}

}  // namespace fspacket
