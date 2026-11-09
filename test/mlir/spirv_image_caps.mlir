// OPT-ARGS: --split-input-file --pass-pipeline=builtin.module(spirv.module(shader-spirv-image-capabilities))
//
// shader-spirv-image-capabilities adds exactly the storage-image capabilities
// spirv-update-vce does not deduce, and nothing else. Every CHECK spells the
// whole capability list, so a missing capability and an unnecessary one both
// fail. The runner's round-trip step runs the pass a second time on the
// printed output and requires identical text, which also covers "no
// duplicates on a module that already has them".

// Read of a format-less storage image → ReadWithoutFormat only.
// CHECK-LABEL: spirv.module @read_only
// CHECK-SAME: #spirv.vce<v1.3, [Shader, StorageImageReadWithoutFormat], []>
spirv.module @read_only Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @img bind(0, 0) : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
  spirv.func @main() "None" {
    %p = spirv.mlir.addressof @img : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
    %i = spirv.Load "UniformConstant" %p : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>
    %c = spirv.Constant dense<0> : vector<2xi32>
    %v = spirv.ImageRead %i, %c : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, vector<2xi32> -> vector<4xf32>
    spirv.Return
  }
}

// -----

// Write to a format-less storage image → WriteWithoutFormat only.
// CHECK-LABEL: spirv.module @write_only
// CHECK-SAME: #spirv.vce<v1.3, [Shader, StorageImageWriteWithoutFormat], []>
spirv.module @write_only Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @img bind(0, 0) : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
  spirv.func @main() "None" {
    %p = spirv.mlir.addressof @img : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
    %i = spirv.Load "UniformConstant" %p : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>
    %c = spirv.Constant dense<0> : vector<2xi32>
    %t = spirv.Constant dense<1.0> : vector<4xf32>
    spirv.ImageWrite %i, %c, %t : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, vector<2xi32>, vector<4xf32>
    spirv.Return
  }
}

// -----

// A storage image with an explicit format needs neither capability.
// CHECK-LABEL: spirv.module @explicit_format
// CHECK-SAME: #spirv.vce<v1.3, [Shader], []>
spirv.module @explicit_format Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @img bind(0, 0) : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba32f>, UniformConstant>
  spirv.func @main() "None" {
    %p = spirv.mlir.addressof @img : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba32f>, UniformConstant>
    %i = spirv.Load "UniformConstant" %p : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba32f>
    %c = spirv.Constant dense<0> : vector<2xi32>
    %v = spirv.ImageRead %i, %c : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba32f>, vector<2xi32> -> vector<4xf32>
    spirv.ImageWrite %i, %c, %v : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba32f>, vector<2xi32>, vector<4xf32>
    spirv.Return
  }
}

// -----

// Sampling a sampled image (NeedSampler) adds nothing.
// CHECK-LABEL: spirv.module @sampled_only
// CHECK-SAME: #spirv.vce<v1.3, [Shader], []>
spirv.module @sampled_only Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @tex bind(0, 0) : !spirv.ptr<!spirv.sampled_image<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NeedSampler, Unknown>>, UniformConstant>
  spirv.func @main() "None" {
    %p = spirv.mlir.addressof @tex : !spirv.ptr<!spirv.sampled_image<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NeedSampler, Unknown>>, UniformConstant>
    %s = spirv.Load "UniformConstant" %p : !spirv.sampled_image<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NeedSampler, Unknown>>
    %c = spirv.Constant dense<0.5> : vector<2xf32>
    %l = spirv.Constant 0.0 : f32
    %v = spirv.ImageSampleExplicitLod %s, %c ["Lod"], %l : !spirv.sampled_image<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NeedSampler, Unknown>>, vector<2xf32>, f32 -> vector<4xf32>
    spirv.Return
  }
}

// -----

// A format-less storage buffer image that is read → ReadWithoutFormat + ImageBuffer.
// CHECK-LABEL: spirv.module @buffer_image
// (walk order: the global is visited before the read, so ImageBuffer comes first)
// CHECK-SAME: #spirv.vce<v1.3, [Shader, ImageBuffer, StorageImageReadWithoutFormat], []>
spirv.module @buffer_image Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @buf bind(0, 1) : !spirv.ptr<!spirv.image<f32, Buffer, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
  spirv.func @main() "None" {
    %p = spirv.mlir.addressof @buf : !spirv.ptr<!spirv.image<f32, Buffer, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
    %i = spirv.Load "UniformConstant" %p : !spirv.image<f32, Buffer, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>
    %c = spirv.Constant 3 : i32
    %v = spirv.ImageRead %i, %c : !spirv.image<f32, Buffer, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, i32 -> vector<4xf32>
    spirv.Return
  }
}

// -----

// A capability already in the triple is not added a second time.
// CHECK-LABEL: spirv.module @already_present
// CHECK-SAME: #spirv.vce<v1.3, [Shader, StorageImageReadWithoutFormat], []>
spirv.module @already_present Logical GLSL450 requires #spirv.vce<v1.3, [Shader, StorageImageReadWithoutFormat], []> {
  spirv.GlobalVariable @img bind(0, 0) : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
  spirv.func @main() "None" {
    %p = spirv.mlir.addressof @img : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
    %i = spirv.Load "UniformConstant" %p : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>
    %c = spirv.Constant dense<0> : vector<2xi32>
    %v = spirv.ImageRead %i, %c : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, vector<2xi32> -> vector<4xf32>
    spirv.Return
  }
}
