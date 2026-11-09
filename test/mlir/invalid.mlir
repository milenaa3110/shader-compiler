// Verifier checks for the `shader` dialect. Each function holds exactly one
// ill-formed op; shader-opt runs this file with --verify-diagnostics and
// --split-input-file, so every expected-error line must be matched by the
// diagnostic the verifier emits, and an op that is wrongly accepted fails
// the test.

func.func @times_vec_bad_len(%m: !shader.mat<4 x 4 x f32>, %v: vector<3xf32>) {
  // expected-error @+1 {{vector length must equal the matrix column count}}
  %r = shader.mat.times_vec %m, %v : !shader.mat<4 x 4 x f32>, vector<3xf32> -> vector<4xf32>
  return
}

// -----

func.func @times_mat_bad_shape(%a: !shader.mat<2 x 3 x f32>, %b: !shader.mat<2 x 3 x f32>) {
  // expected-error @+1 {{lhs column count must equal rhs row count}}
  %r = shader.mat.times %a, %b : !shader.mat<2 x 3 x f32>, !shader.mat<2 x 3 x f32> -> !shader.mat<2 x 3 x f32>
  return
}

// -----

func.func @inverse_not_square(%m: !shader.mat<2 x 3 x f32>) {
  // expected-error @+1 {{requires a square matrix}}
  %r = shader.mat.inverse %m : !shader.mat<2 x 3 x f32>
  return
}

// -----

func.func @construct_wrong_count(%c: vector<4xf32>) {
  // expected-error @+1 {{expected 4 columns, got 2}}
  %r = shader.mat.construct %c, %c : vector<4xf32>, vector<4xf32> -> !shader.mat<4 x 4 x f32>
  return
}

// -----

func.func @scalar_only_elementwise(%s: f32) {
  // expected-error @+1 {{at least one operand must be a matrix}}
  %r = shader.mat.add %s, %s : f32, f32 -> !shader.mat<2 x 2 x f32>
  return
}

// -----

func.func @texture_bad_coords(%s: !shader.sampler<cube>, %uv: vector<2xf32>) {
  // expected-error @+1 {{coordinates must be vector<3xf32> for this sampler}}
  %r = shader.texture %s, %uv : !shader.sampler<cube>, vector<2xf32>
  return
}

// -----

func.func @image_buffer_bad_coords(%i: !shader.image<buffer>, %xy: vector<2xi32>) {
  // expected-error @+1 {{coordinates must be i32 for this image}}
  %r = shader.image_load %i, %xy : !shader.image<buffer>, vector<2xi32>
  return
}

// -----

func.func @struct_index_oob(%s: !shader.struct<"P", f32>) {
  // expected-error @+1 {{member index out of range}}
  %r = shader.struct.extract %s[1] : !shader.struct<"P", f32> -> f32
  return
}

// -----

func.func @mix_bad_broadcast(%v: vector<3xf32>, %a: vector<2xf32>) {
  // expected-error @+1 {{a must be 'vector<3xf32>' or its scalar 'f32'}}
  %r = shader.mix %v, %v, %a : vector<3xf32>, vector<2xf32>
  return
}

// -----

func.func @dot_bad_result(%v: vector<3xf32>) {
  // expected-error @+1 {{result must be the vector element type}}
  %r = shader.dot %v, %v : vector<3xf32> -> f64
  return
}

// -----

// expected-error @+1 {{matrix dimensions must be in 2..4, got 5x1}}
func.func @bad_matrix_type(%m: !shader.mat<5 x 1 x f32>) {
  return
}
