//===- ShaderOps.td - The `shader` dialect --------------------*- tablegen -*-===//
//
// Everything the standard dialects cannot express about a GLSL-style shader
// (MLIR_PLAN.md §2). Scalars, vectors, arithmetic, control flow and locals are
// plain arith / math / scf / memref; this dialect adds:
//
//   types   !shader.mat<C x R x f32>, !shader.array<N x T>,
//           !shader.struct<"Name", T...>, !shader.sampler<kind>,
//           !shader.image<kind>
//   decls   shader.input / shader.output / shader.uniform /
//           shader.storage_buffer (module-level symbols)
//   access  shader.load_input, shader.store_output, shader.load_uniform,
//           shader.ssbo_load / ssbo_store, shader.discard
//   matrix  shader.mat.*  (one op per GLSL matrix operation)
//   texture shader.texture, shader.texture_lod, shader.image_load/store
//   math    GLSL builtins that are ONE GLSL.std.450 instruction but SEVERAL
//           arith/math ops (dot, cross, normalize, mix, clamp, ...). Kept as
//           ops so the SPIR-V lowering emits spirv.GL.* and the LLVM lowering
//           expands them.
//
// Entry points are ordinary func.func ops carrying the attributes named in
// ShaderDialect.h (`shader.stage`, `shader.workgroup_size`).
//
//===----------------------------------------------------------------------===//

#ifndef SHADER_OPS_TD
#define SHADER_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

def Shader_Dialect : Dialect {
  let name = "shader";
  let summary = "GLSL-style shader constructs shared by the RISC-V and SPIR-V lowerings";
  let cppNamespace = "::mlir::shader";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
}

class Shader_Op<string mnemonic, list<Trait> traits = []>
    : Op<Shader_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Enums and enum attributes
//===----------------------------------------------------------------------===//

def Shader_Stage_Vertex   : I32EnumCase<"Vertex",   0, "vertex">;
def Shader_Stage_Fragment : I32EnumCase<"Fragment", 1, "fragment">;
def Shader_Stage_Compute  : I32EnumCase<"Compute",  2, "compute">;
def Shader_StageEnum : I32Enum<"Stage", "shader pipeline stage",
    [Shader_Stage_Vertex, Shader_Stage_Fragment, Shader_Stage_Compute]> {
  let cppNamespace = "::mlir::shader";
}
// EnumAttr's default format is the bare keyword (`#shader<stage vertex>`);
// spell it `#shader.stage<vertex>` instead.
def Shader_StageAttr : EnumAttr<Shader_Dialect, Shader_StageEnum, "stage"> {
  let assemblyFormat = "`<` $value `>`";
}

// gl_* variables that are not user-declared stage I/O.
def Shader_Builtin_Position             : I32EnumCase<"Position",            0, "position">;
def Shader_Builtin_FragCoord            : I32EnumCase<"FragCoord",           1, "frag_coord">;
def Shader_Builtin_FragDepth            : I32EnumCase<"FragDepth",           2, "frag_depth">;
def Shader_Builtin_VertexId             : I32EnumCase<"VertexId",            3, "vertex_id">;
def Shader_Builtin_InstanceId           : I32EnumCase<"InstanceId",          4, "instance_id">;
def Shader_Builtin_GlobalInvocationId   : I32EnumCase<"GlobalInvocationId",  5, "global_invocation_id">;
def Shader_Builtin_LocalInvocationId    : I32EnumCase<"LocalInvocationId",   6, "local_invocation_id">;
def Shader_Builtin_WorkgroupId          : I32EnumCase<"WorkgroupId",         7, "workgroup_id">;
def Shader_Builtin_NumWorkgroups        : I32EnumCase<"NumWorkgroups",       8, "num_workgroups">;
def Shader_Builtin_LocalInvocationIndex : I32EnumCase<"LocalInvocationIndex",9, "local_invocation_index">;
def Shader_BuiltinEnum : I32Enum<"Builtin", "gl_* builtin variable",
    [Shader_Builtin_Position, Shader_Builtin_FragCoord, Shader_Builtin_FragDepth,
     Shader_Builtin_VertexId, Shader_Builtin_InstanceId,
     Shader_Builtin_GlobalInvocationId, Shader_Builtin_LocalInvocationId,
     Shader_Builtin_WorkgroupId, Shader_Builtin_NumWorkgroups,
     Shader_Builtin_LocalInvocationIndex]> {
  let cppNamespace = "::mlir::shader";
}
def Shader_BuiltinAttr : EnumAttr<Shader_Dialect, Shader_BuiltinEnum, "builtin"> {
  let assemblyFormat = "`<` $value `>`";
}

// Mirrors builtin_types.def: sampler2D, sampler3D, samplerCube, sampler2DArray.
def Shader_SamplerKind_D2      : I32EnumCase<"D2",      0, "d2">;
def Shader_SamplerKind_D3      : I32EnumCase<"D3",      1, "d3">;
def Shader_SamplerKind_Cube    : I32EnumCase<"Cube",    2, "cube">;
def Shader_SamplerKind_D2Array : I32EnumCase<"D2Array", 3, "d2_array">;
def Shader_SamplerKindEnum : I32Enum<"SamplerKind", "sampled texture dimensionality",
    [Shader_SamplerKind_D2, Shader_SamplerKind_D3, Shader_SamplerKind_Cube,
     Shader_SamplerKind_D2Array]> {
  let cppNamespace = "::mlir::shader";
}

// image2D, imageBuffer (storage images).
def Shader_ImageKind_D2     : I32EnumCase<"D2",     0, "d2">;
def Shader_ImageKind_Buffer : I32EnumCase<"Buffer", 1, "buffer">;
def Shader_ImageKindEnum : I32Enum<"ImageKind", "storage image dimensionality",
    [Shader_ImageKind_D2, Shader_ImageKind_Buffer]> {
  let cppNamespace = "::mlir::shader";
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

class Shader_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Shader_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

// Value types implement MemRefElementTypeInterface so locals can live in
// memref<!shader.mat<...>> etc. and be promoted by mem2reg like any scalar.
def Shader_MatrixType : Shader_Type<"Matrix", "mat", [MemRefElementTypeInterface]> {
  let summary = "GLSL matCxR: C columns of R floats, column-major";
  let description = [{
    `!shader.mat<4 x 4 x f32>` is `mat4`; `!shader.mat<2 x 3 x f32>` is
    `mat2x3` (2 columns, 3 rows). Lowers to `{ [C x <R x float>] }` on the
    LLVM side and to `!spirv.matrix<C x vector<R x f32>>` on the SPIR-V side.
  }];
  let parameters = (ins "unsigned":$cols, "unsigned":$rows, "::mlir::Type":$elementType);
  let assemblyFormat = "`<` $cols `x` $rows `x` $elementType `>`";
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    /// The column type: vector<rows x elementType>.
    ::mlir::VectorType getColumnType() const;
    bool isSquare() const { return getCols() == getRows(); }
  }];
}

def Shader_ArrayType : Shader_Type<"Array", "array", [MemRefElementTypeInterface]> {
  let summary = "fixed-size GLSL array value, `!shader.array<N x T>`";
  let parameters = (ins "unsigned":$size, "::mlir::Type":$elementType);
  let assemblyFormat = "`<` $size `x` $elementType `>`";
  let genVerifyDecl = 1;
}

def Shader_StructType : Shader_Type<"Struct", "struct", [MemRefElementTypeInterface]> {
  let summary = "user-declared GLSL struct, `!shader.struct<\"Name\", T...>`";
  let parameters = (ins StringRefParameter<"struct name">:$name,
                        ArrayRefParameter<"::mlir::Type", "member types">:$members);
  let assemblyFormat = "`<` $name `,` $members `>`";
}

def Shader_SamplerType : Shader_Type<"Sampler", "sampler"> {
  let summary = "opaque combined texture+sampler handle";
  let parameters = (ins EnumParameter<Shader_SamplerKindEnum>:$kind);
  let assemblyFormat = "`<` $kind `>`";
}

def Shader_ImageType : Shader_Type<"Image", "image"> {
  let summary = "opaque storage image handle";
  let parameters = (ins EnumParameter<Shader_ImageKindEnum>:$kind);
  let assemblyFormat = "`<` $kind `>`";
}

//===----------------------------------------------------------------------===//
// Type constraints
//===----------------------------------------------------------------------===//

def Shader_FloatScalar : AnyTypeOf<[F32, F64]>;
def Shader_FloatVec    : FixedVectorOfLengthAndType<[2, 3, 4], [F32, F64]>;
def Shader_FloatLike   : AnyTypeOf<[Shader_FloatScalar, Shader_FloatVec]>;
// Buildable (the texture/image ops leave it implicit in their assembly format).
def Shader_Vec4F32     : Type<CPred<"::llvm::isa<::mlir::VectorType>($_self) && "
                                    "::llvm::cast<::mlir::VectorType>($_self).getShape() == ::llvm::ArrayRef<int64_t>{4} && "
                                    "::llvm::cast<::mlir::VectorType>($_self).getElementType().isF32()">,
                              "vector<4xf32>", "::mlir::VectorType">,
                         BuildableType<"::mlir::VectorType::get({4}, $_builder.getF32Type())">;
def Shader_IntVec      : FixedVectorOfLengthAndType<[2, 3, 4], [I32]>;
def Shader_ImageCoord  : AnyTypeOf<[I32, Shader_IntVec]>;
def Shader_MatOrScalar : AnyTypeOf<[Shader_MatrixType, Shader_FloatScalar]>;

//===----------------------------------------------------------------------===//
// Module-level declarations
//===----------------------------------------------------------------------===//

def Shader_InputOp : Shader_Op<"input", [Symbol]> {
  let summary = "stage input variable (`in T name;` or a gl_* builtin)";
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttr:$type,
                       OptionalAttr<I32Attr>:$location,
                       OptionalAttr<Shader_BuiltinAttr>:$builtin);
  let assemblyFormat = "$sym_name attr-dict `:` $type";
}

def Shader_OutputOp : Shader_Op<"output", [Symbol]> {
  let summary = "stage output variable (`out T name;` or gl_Position / gl_FragDepth)";
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttr:$type,
                       OptionalAttr<I32Attr>:$location,
                       OptionalAttr<Shader_BuiltinAttr>:$builtin);
  let assemblyFormat = "$sym_name attr-dict `:` $type";
}

def Shader_UniformOp : Shader_Op<"uniform", [Symbol]> {
  let summary = "uniform variable; samplers/images carry a descriptor binding";
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttr:$type,
                       OptionalAttr<I32Attr>:$binding);
  let assemblyFormat = "$sym_name attr-dict `:` $type";
}

def Shader_StorageBufferOp : Shader_Op<"storage_buffer", [Symbol]> {
  let summary = "runtime-sized SSBO of `type` elements at a descriptor binding";
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttr:$type,
                       I32Attr:$binding, UnitAttr:$readonly);
  let assemblyFormat = "$sym_name attr-dict `:` $type";
}

//===----------------------------------------------------------------------===//
// Stage / resource access
//===----------------------------------------------------------------------===//

def Shader_LoadInputOp : Shader_Op<"load_input", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins FlatSymbolRefAttr:$name);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$name attr-dict `:` qualified(type($result))";
}

def Shader_StoreOutputOp : Shader_Op<"store_output", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins FlatSymbolRefAttr:$name, AnyType:$value);
  let assemblyFormat = "$name `,` $value attr-dict `:` qualified(type($value))";
}

def Shader_LoadUniformOp : Shader_Op<"load_uniform", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins FlatSymbolRefAttr:$name);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$name attr-dict `:` qualified(type($result))";
}

def Shader_SsboLoadOp : Shader_Op<"ssbo_load", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins FlatSymbolRefAttr:$name, I32:$index);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$name `[` $index `]` attr-dict `:` qualified(type($result))";
}

def Shader_SsboStoreOp : Shader_Op<"ssbo_store", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins FlatSymbolRefAttr:$name, I32:$index, AnyType:$value);
  let assemblyFormat = "$name `[` $index `]` `,` $value attr-dict `:` qualified(type($value))";
}

def Shader_DiscardOp : Shader_Op<"discard", [MemoryEffects<[MemWrite]>]> {
  let summary = "fragment `discard`";
  let assemblyFormat = "attr-dict";
}

def Shader_BarrierOp : Shader_Op<"barrier", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "barrier() / memoryBarrier() / groupMemoryBarrier()";
  let arguments = (ins StrAttr:$kind);
  let assemblyFormat = "$kind attr-dict";
}

//===----------------------------------------------------------------------===//
// Matrices
//===----------------------------------------------------------------------===//

def Shader_MatTimesVecOp : Shader_Op<"mat.times_vec", [Pure]> {
  let summary = "mat * vec (vec length == cols, result length == rows)";
  let arguments = (ins Shader_MatrixType:$matrix, Shader_FloatVec:$vector);
  let results = (outs Shader_FloatVec:$result);
  let assemblyFormat = "$matrix `,` $vector attr-dict `:` qualified(type($matrix)) `,` qualified(type($vector)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_VecTimesMatOp : Shader_Op<"mat.vec_times", [Pure]> {
  let summary = "vec * mat (vec length == rows, result length == cols)";
  let arguments = (ins Shader_FloatVec:$vector, Shader_MatrixType:$matrix);
  let results = (outs Shader_FloatVec:$result);
  let assemblyFormat = "$vector `,` $matrix attr-dict `:` qualified(type($vector)) `,` qualified(type($matrix)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_MatTimesMatOp : Shader_Op<"mat.times", [Pure]> {
  let summary = "linear-algebra mat * mat (lhs cols == rhs rows)";
  let arguments = (ins Shader_MatrixType:$lhs, Shader_MatrixType:$rhs);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($lhs)) `,` qualified(type($rhs)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

// Component-wise with scalar broadcast on either side: mat+mat, mat+s, s-mat,
// mat*s (scale), matrixCompMult, mat/mat, s/mat.
class Shader_MatElementwiseOp<string mnemonic, string summ>
    : Shader_Op<"mat." # mnemonic, [Pure]> {
  let summary = summ;
  let arguments = (ins Shader_MatOrScalar:$lhs, Shader_MatOrScalar:$rhs);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($lhs)) `,` qualified(type($rhs)) `->` qualified(type($result))";
  let hasVerifier = 1;
}
def Shader_MatAddOp     : Shader_MatElementwiseOp<"add", "component-wise add">;
def Shader_MatSubOp     : Shader_MatElementwiseOp<"sub", "component-wise subtract">;
def Shader_MatMulElemOp : Shader_MatElementwiseOp<"mul_elem", "component-wise multiply (matrixCompMult, mat*scalar)">;
def Shader_MatDivOp     : Shader_MatElementwiseOp<"div", "component-wise divide">;

def Shader_MatNegOp : Shader_Op<"mat.neg", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins Shader_MatrixType:$matrix);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$matrix attr-dict `:` qualified(type($result))";
}

def Shader_MatTransposeOp : Shader_Op<"mat.transpose", [Pure]> {
  let arguments = (ins Shader_MatrixType:$matrix);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$matrix attr-dict `:` qualified(type($matrix)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_MatInverseOp : Shader_Op<"mat.inverse", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins Shader_MatrixType:$matrix);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$matrix attr-dict `:` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_MatDeterminantOp : Shader_Op<"mat.determinant", [Pure]> {
  let arguments = (ins Shader_MatrixType:$matrix);
  let results = (outs Shader_FloatScalar:$result);
  let assemblyFormat = "$matrix attr-dict `:` qualified(type($matrix)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_MatOuterProductOp : Shader_Op<"mat.outer_product", [Pure]> {
  let summary = "outerProduct(c, r): result has rows = |c|, cols = |r|";
  let arguments = (ins Shader_FloatVec:$column, Shader_FloatVec:$row);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$column `,` $row attr-dict `:` qualified(type($column)) `,` qualified(type($row)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_MatColumnOp : Shader_Op<"mat.column", [Pure]> {
  let summary = "m[i]: read column i (dynamic index)";
  let arguments = (ins Shader_MatrixType:$matrix, I32:$index);
  let results = (outs Shader_FloatVec:$result);
  let assemblyFormat = "$matrix `[` $index `]` attr-dict `:` qualified(type($matrix)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_MatInsertColumnOp : Shader_Op<"mat.insert_column", [Pure, AllTypesMatch<["matrix", "result"]>]> {
  let summary = "m[i] = v: matrix with column i replaced";
  let arguments = (ins Shader_MatrixType:$matrix, Shader_FloatVec:$column, I32:$index);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$column `into` $matrix `[` $index `]` attr-dict `:` qualified(type($column)) `,` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_MatConstructOp : Shader_Op<"mat.construct", [Pure]> {
  let summary = "matrix from its columns (matC(v0, v1, ...))";
  let arguments = (ins Variadic<Shader_FloatVec>:$columns);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$columns attr-dict `:` qualified(type($columns)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_MatSplatOp : Shader_Op<"mat.splat", [Pure]> {
  let summary = "matC(s): s on the diagonal, 0 elsewhere";
  let arguments = (ins Shader_FloatScalar:$scalar);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$scalar attr-dict `:` qualified(type($scalar)) `->` qualified(type($result))";
}

def Shader_MatConvertOp : Shader_Op<"mat.convert", [Pure]> {
  let summary = "matC(m): resize, keeping the overlap and the identity elsewhere";
  let arguments = (ins Shader_MatrixType:$matrix);
  let results = (outs Shader_MatrixType:$result);
  let assemblyFormat = "$matrix attr-dict `:` qualified(type($matrix)) `->` qualified(type($result))";
}

//===----------------------------------------------------------------------===//
// Arrays and structs (value semantics; locals live in memref)
//===----------------------------------------------------------------------===//

def Shader_ArrayExtractOp : Shader_Op<"array.extract", [Pure]> {
  let arguments = (ins Shader_ArrayType:$array, I32:$index);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$array `[` $index `]` attr-dict `:` qualified(type($array)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_ArrayInsertOp : Shader_Op<"array.insert", [Pure, AllTypesMatch<["array", "result"]>]> {
  let arguments = (ins AnyType:$value, Shader_ArrayType:$array, I32:$index);
  let results = (outs Shader_ArrayType:$result);
  let assemblyFormat = "$value `into` $array `[` $index `]` attr-dict `:` qualified(type($value)) `,` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_ArrayConstructOp : Shader_Op<"array.construct", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$elements);
  let results = (outs Shader_ArrayType:$result);
  let assemblyFormat = "`(` $elements `)` attr-dict `:` functional-type($elements, $result)";
  let hasVerifier = 1;
}

// (`struct` is a C++ keyword, hence `aggregate` for the operand name.)
def Shader_StructExtractOp : Shader_Op<"struct.extract", [Pure]> {
  let arguments = (ins Shader_StructType:$aggregate, I32Attr:$index);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$aggregate `[` $index `]` attr-dict `:` qualified(type($aggregate)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_StructInsertOp : Shader_Op<"struct.insert", [Pure, AllTypesMatch<["aggregate", "result"]>]> {
  let arguments = (ins AnyType:$value, Shader_StructType:$aggregate, I32Attr:$index);
  let results = (outs Shader_StructType:$result);
  let assemblyFormat = "$value `into` $aggregate `[` $index `]` attr-dict `:` qualified(type($value)) `,` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_StructConstructOp : Shader_Op<"struct.construct", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$members);
  let results = (outs Shader_StructType:$result);
  let assemblyFormat = "`(` $members `)` attr-dict `:` functional-type($members, $result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Textures and images
//===----------------------------------------------------------------------===//

def Shader_TextureOp : Shader_Op<"texture", [Pure]> {
  let summary = "texture(sampler, coords): vec2 for 2D, vec3 for 3D/cube/2D-array";
  let arguments = (ins Shader_SamplerType:$sampler, Shader_FloatVec:$coords);
  let results = (outs Shader_Vec4F32:$result);
  let assemblyFormat = "$sampler `,` $coords attr-dict `:` qualified(type($sampler)) `,` qualified(type($coords))";
  let hasVerifier = 1;
}

def Shader_TextureLodOp : Shader_Op<"texture_lod", [Pure]> {
  let summary = "textureLod(sampler, coords, lod)";
  let arguments = (ins Shader_SamplerType:$sampler, Shader_FloatVec:$coords, F32:$lod);
  let results = (outs Shader_Vec4F32:$result);
  let assemblyFormat = "$sampler `,` $coords `,` $lod attr-dict `:` qualified(type($sampler)) `,` qualified(type($coords))";
  let hasVerifier = 1;
}

def Shader_ImageLoadOp : Shader_Op<"image_load", [MemoryEffects<[MemRead]>]> {
  let summary = "imageLoad(image, coords): ivec2 for image2D, int for imageBuffer";
  let arguments = (ins Shader_ImageType:$image, Shader_ImageCoord:$coords);
  let results = (outs Shader_Vec4F32:$result);
  let assemblyFormat = "$image `,` $coords attr-dict `:` qualified(type($image)) `,` qualified(type($coords))";
  let hasVerifier = 1;
}

def Shader_ImageStoreOp : Shader_Op<"image_store", [MemoryEffects<[MemWrite]>]> {
  let summary = "imageStore(image, coords, texel)";
  let arguments = (ins Shader_ImageType:$image, Shader_ImageCoord:$coords, Shader_Vec4F32:$value);
  let assemblyFormat = "$image `,` $coords `,` $value attr-dict `:` qualified(type($image)) `,` qualified(type($coords))";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// GLSL builtins kept whole (one GLSL.std.450 instruction each)
//===----------------------------------------------------------------------===//

class Shader_UnaryFloatOp<string mnemonic, string summ>
    : Shader_Op<mnemonic, [Pure, SameOperandsAndResultType]> {
  let summary = summ;
  let arguments = (ins Shader_FloatLike:$operand);
  let results = (outs Shader_FloatLike:$result);
  let assemblyFormat = "$operand attr-dict `:` qualified(type($result))";
}
def Shader_FractOp     : Shader_UnaryFloatOp<"fract", "x - floor(x)">;
def Shader_SignOp      : Shader_UnaryFloatOp<"sign", "-1, 0 or 1">;
def Shader_NormalizeOp : Shader_UnaryFloatOp<"normalize", "x / length(x)">;

class Shader_BinaryFloatOp<string mnemonic, string summ>
    : Shader_Op<mnemonic, [Pure, SameOperandsAndResultType]> {
  let summary = summ;
  let arguments = (ins Shader_FloatLike:$lhs, Shader_FloatLike:$rhs);
  let results = (outs Shader_FloatLike:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($result))";
}
def Shader_ModOp     : Shader_BinaryFloatOp<"mod", "x - y * floor(x / y)">;
def Shader_StepOp    : Shader_BinaryFloatOp<"step", "step(edge, x)">;
def Shader_ReflectOp : Shader_BinaryFloatOp<"reflect", "reflect(I, N)">;
def Shader_CrossOp   : Shader_BinaryFloatOp<"cross", "3-component cross product">;

// vec -> scalar. The format spells the vector type once; AllTypesMatch lets
// the parser give the second operand the same type.
class Shader_Reduction1Op<string mnemonic, string summ>
    : Shader_Op<mnemonic, [Pure]> {
  let summary = summ;
  let arguments = (ins Shader_FloatVec:$lhs);
  let results = (outs Shader_FloatScalar:$result);
  let assemblyFormat = "$lhs attr-dict `:` qualified(type($lhs)) `->` qualified(type($result))";
  let hasVerifier = 1;
}
class Shader_Reduction2Op<string mnemonic, string summ>
    : Shader_Op<mnemonic, [Pure, AllTypesMatch<["lhs", "rhs"]>]> {
  let summary = summ;
  let arguments = (ins Shader_FloatVec:$lhs, Shader_FloatVec:$rhs);
  let results = (outs Shader_FloatScalar:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($lhs)) `->` qualified(type($result))";
  let hasVerifier = 1;
}
def Shader_DotOp      : Shader_Reduction2Op<"dot", "dot product">;
def Shader_DistanceOp : Shader_Reduction2Op<"distance", "length(p0 - p1)">;
def Shader_LengthOp   : Shader_Reduction1Op<"length", "sqrt(dot(x, x))">;

// Ternary with the last operand(s) allowed to be a scalar broadcast.
def Shader_MixOp : Shader_Op<"mix", [Pure, AllTypesMatch<["x", "y", "result"]>]> {
  let summary = "mix(x, y, a) = x*(1-a) + y*a; a may be scalar";
  let arguments = (ins Shader_FloatLike:$x, Shader_FloatLike:$y, Shader_FloatLike:$a);
  let results = (outs Shader_FloatLike:$result);
  let assemblyFormat = "$x `,` $y `,` $a attr-dict `:` qualified(type($result)) `,` qualified(type($a))";
  let hasVerifier = 1;
}

def Shader_ClampOp : Shader_Op<"clamp", [Pure, AllTypesMatch<["x", "result"]>, AllTypesMatch<["lo", "hi"]>]> {
  let summary = "min(max(x, lo), hi); lo/hi may be scalar";
  let arguments = (ins Shader_FloatLike:$x, Shader_FloatLike:$lo, Shader_FloatLike:$hi);
  let results = (outs Shader_FloatLike:$result);
  let assemblyFormat = "$x `,` $lo `,` $hi attr-dict `:` qualified(type($result)) `,` qualified(type($lo))";
  let hasVerifier = 1;
}

def Shader_SmoothstepOp : Shader_Op<"smoothstep", [Pure, AllTypesMatch<["x", "result"]>, AllTypesMatch<["edge0", "edge1"]>]> {
  let summary = "Hermite interpolation between edge0 and edge1; edges may be scalar";
  let arguments = (ins Shader_FloatLike:$edge0, Shader_FloatLike:$edge1, Shader_FloatLike:$x);
  let results = (outs Shader_FloatLike:$result);
  let assemblyFormat = "$edge0 `,` $edge1 `,` $x attr-dict `:` qualified(type($edge0)) `,` qualified(type($result))";
  let hasVerifier = 1;
}

def Shader_RefractOp : Shader_Op<"refract", [Pure, AllTypesMatch<["incident", "normal", "result"]>]> {
  let summary = "refract(I, N, eta)";
  let arguments = (ins Shader_FloatLike:$incident, Shader_FloatLike:$normal, Shader_FloatScalar:$eta);
  let results = (outs Shader_FloatLike:$result);
  let assemblyFormat = "$incident `,` $normal `,` $eta attr-dict `:` qualified(type($result)) `,` qualified(type($eta))";
}

def Shader_FaceForwardOp : Shader_Op<"faceforward", [Pure, SameOperandsAndResultType]> {
  let summary = "faceforward(N, I, Nref)";
  let arguments = (ins Shader_FloatLike:$n, Shader_FloatLike:$i, Shader_FloatLike:$nref);
  let results = (outs Shader_FloatLike:$result);
  let assemblyFormat = "$n `,` $i `,` $nref attr-dict `:` qualified(type($result))";
}

#endif // SHADER_OPS_TD
