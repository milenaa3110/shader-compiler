// Round-trip + print-shape check for the `shader` dialect. Run by
// test/script/run_mlir_dialect_tests.sh: shader-opt parses, verifies and
// re-prints this file, and FileCheck matches the result against the CHECK
// lines, so a parser/printer asymmetry or a verifier that rejects valid IR
// shows up here.

// CHECK-LABEL: module
module {
  // ── declarations ────────────────────────────────────────────────────────
  // CHECK: shader.input @vUV {location = 0 : i32} : vector<2xf32>
  shader.input @vUV {location = 0 : i32} : vector<2xf32>
  // CHECK: shader.input @gl_FragCoord {builtin = #shader.builtin<frag_coord>} : vector<4xf32>
  shader.input @gl_FragCoord {builtin = #shader.builtin<frag_coord>} : vector<4xf32>
  // CHECK: shader.output @FragColor {location = 0 : i32} : vector<4xf32>
  shader.output @FragColor {location = 0 : i32} : vector<4xf32>
  // CHECK: shader.output @gl_Position {builtin = #shader.builtin<position>} : vector<4xf32>
  shader.output @gl_Position {builtin = #shader.builtin<position>} : vector<4xf32>
  // CHECK: shader.uniform @uTime : f32
  shader.uniform @uTime : f32
  // CHECK: shader.uniform @uMVP : !shader.mat<4 x 4 x f32>
  shader.uniform @uMVP : !shader.mat<4 x 4 x f32>
  // CHECK: shader.uniform @uTex {binding = 1 : i32} : !shader.sampler<d2>
  shader.uniform @uTex {binding = 1 : i32} : !shader.sampler<d2>
  // CHECK: shader.uniform @uVol {binding = 2 : i32} : !shader.sampler<d3>
  shader.uniform @uVol {binding = 2 : i32} : !shader.sampler<d3>
  // CHECK: shader.uniform @uImg {binding = 3 : i32} : !shader.image<d2>
  shader.uniform @uImg {binding = 3 : i32} : !shader.image<d2>
  // CHECK: shader.uniform @uPts : !shader.array<8 x vector<4xf32>>
  shader.uniform @uPts : !shader.array<8 x vector<4xf32>>
  // CHECK: shader.storage_buffer @cells {binding = 0 : i32, readonly} : i32
  shader.storage_buffer @cells {binding = 0 : i32, readonly} : i32
  // CHECK: shader.storage_buffer @next {binding = 1 : i32} : i32
  shader.storage_buffer @next {binding = 1 : i32} : i32

  // ── fragment entry: access, textures, builtins ──────────────────────────
  // CHECK: func.func @fs_main() attributes {shader.stage = #shader.stage<fragment>}
  func.func @fs_main() attributes {shader.stage = #shader.stage<fragment>} {
    // CHECK: %[[UV:.*]] = shader.load_input @vUV : vector<2xf32>
    %uv = shader.load_input @vUV : vector<2xf32>
    // CHECK: shader.load_input @gl_FragCoord : vector<4xf32>
    %fc = shader.load_input @gl_FragCoord : vector<4xf32>
    // CHECK: %[[T:.*]] = shader.load_uniform @uTime : f32
    %t = shader.load_uniform @uTime : f32
    // CHECK: %[[S:.*]] = shader.load_uniform @uTex : !shader.sampler<d2>
    %s = shader.load_uniform @uTex : !shader.sampler<d2>
    // CHECK: shader.texture %[[S]], %[[UV]] : !shader.sampler<d2>, vector<2xf32>
    %c = shader.texture %s, %uv : !shader.sampler<d2>, vector<2xf32>
    // CHECK: shader.texture_lod %[[S]], %[[UV]], %[[T]] : !shader.sampler<d2>, vector<2xf32>
    %cl = shader.texture_lod %s, %uv, %t : !shader.sampler<d2>, vector<2xf32>
    %v3 = vector.broadcast %t : f32 to vector<3xf32>
    %sv = shader.load_uniform @uVol : !shader.sampler<d3>
    // CHECK: shader.texture {{.*}} : !shader.sampler<d3>, vector<3xf32>
    %cv = shader.texture %sv, %v3 : !shader.sampler<d3>, vector<3xf32>

    // CHECK: shader.fract %[[UV]] : vector<2xf32>
    %f = shader.fract %uv : vector<2xf32>
    // CHECK: shader.mod %[[UV]], %[[UV]] : vector<2xf32>
    %m = shader.mod %uv, %uv : vector<2xf32>
    // CHECK: shader.dot %[[UV]], %[[UV]] : vector<2xf32> -> f32
    %d = shader.dot %uv, %uv : vector<2xf32> -> f32
    // CHECK: shader.length %[[UV]] : vector<2xf32> -> f32
    %l = shader.length %uv : vector<2xf32> -> f32
    // CHECK: shader.distance %[[UV]], %[[UV]] : vector<2xf32> -> f32
    %ds = shader.distance %uv, %uv : vector<2xf32> -> f32
    // CHECK: shader.normalize %[[UV]] : vector<2xf32>
    %n = shader.normalize %uv : vector<2xf32>
    // CHECK: shader.mix %[[UV]], %[[UV]], %[[T]] : vector<2xf32>, f32
    %mx = shader.mix %uv, %uv, %t : vector<2xf32>, f32
    // CHECK: shader.mix %[[UV]], %[[UV]], %[[UV]] : vector<2xf32>, vector<2xf32>
    %mx2 = shader.mix %uv, %uv, %uv : vector<2xf32>, vector<2xf32>
    // CHECK: shader.clamp %[[UV]], %[[T]], %[[T]] : vector<2xf32>, f32
    %cl2 = shader.clamp %uv, %t, %t : vector<2xf32>, f32
    // CHECK: shader.smoothstep %[[T]], %[[T]], %[[UV]] : f32, vector<2xf32>
    %ss = shader.smoothstep %t, %t, %uv : f32, vector<2xf32>
    // CHECK: shader.step %[[UV]], %[[UV]] : vector<2xf32>
    %st = shader.step %uv, %uv : vector<2xf32>
    // CHECK: shader.sign %[[T]] : f32
    %sg = shader.sign %t : f32
    // CHECK: shader.cross %{{.*}}, %{{.*}} : vector<3xf32>
    %cr = shader.cross %v3, %v3 : vector<3xf32>
    // CHECK: shader.reflect %{{.*}}, %{{.*}} : vector<3xf32>
    %rf = shader.reflect %v3, %v3 : vector<3xf32>
    // CHECK: shader.refract %{{.*}}, %{{.*}}, %[[T]] : vector<3xf32>, f32
    %rr = shader.refract %v3, %v3, %t : vector<3xf32>, f32
    // CHECK: shader.faceforward %{{.*}}, %{{.*}}, %{{.*}} : vector<3xf32>
    %ff = shader.faceforward %v3, %v3, %v3 : vector<3xf32>

    // CHECK: shader.discard
    shader.discard
    // CHECK: shader.store_output @FragColor, %{{.*}} : vector<4xf32>
    shader.store_output @FragColor, %c : vector<4xf32>
    return
  }

  // ── vertex entry: matrices, arrays, structs ─────────────────────────────
  // CHECK: func.func @vs_main() attributes {shader.stage = #shader.stage<vertex>}
  func.func @vs_main() attributes {shader.stage = #shader.stage<vertex>} {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1.0 : f32
    // CHECK: %[[M:.*]] = shader.load_uniform @uMVP : !shader.mat<4 x 4 x f32>
    %m = shader.load_uniform @uMVP : !shader.mat<4 x 4 x f32>
    %p = vector.broadcast %one : f32 to vector<4xf32>
    // CHECK: shader.mat.times_vec %[[M]], %{{.*}} : !shader.mat<4 x 4 x f32>, vector<4xf32> -> vector<4xf32>
    %mv = shader.mat.times_vec %m, %p : !shader.mat<4 x 4 x f32>, vector<4xf32> -> vector<4xf32>
    // CHECK: shader.mat.vec_times %{{.*}}, %[[M]] : vector<4xf32>, !shader.mat<4 x 4 x f32> -> vector<4xf32>
    %vm = shader.mat.vec_times %p, %m : vector<4xf32>, !shader.mat<4 x 4 x f32> -> vector<4xf32>
    // CHECK: shader.mat.times %[[M]], %[[M]] : !shader.mat<4 x 4 x f32>, !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    %mm = shader.mat.times %m, %m : !shader.mat<4 x 4 x f32>, !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.add %[[M]], %[[M]] : !shader.mat<4 x 4 x f32>, !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    %ma = shader.mat.add %m, %m : !shader.mat<4 x 4 x f32>, !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.mul_elem %[[M]], %{{.*}} : !shader.mat<4 x 4 x f32>, f32 -> !shader.mat<4 x 4 x f32>
    %ms = shader.mat.mul_elem %m, %one : !shader.mat<4 x 4 x f32>, f32 -> !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.sub %{{.*}}, %[[M]] : f32, !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    %sm = shader.mat.sub %one, %m : f32, !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.div %[[M]], %[[M]] : !shader.mat<4 x 4 x f32>, !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    %md = shader.mat.div %m, %m : !shader.mat<4 x 4 x f32>, !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.neg %[[M]] : !shader.mat<4 x 4 x f32>
    %mn = shader.mat.neg %m : !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.transpose %[[M]] : !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    %mt = shader.mat.transpose %m : !shader.mat<4 x 4 x f32> -> !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.inverse %[[M]] : !shader.mat<4 x 4 x f32>
    %mi = shader.mat.inverse %m : !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.determinant %[[M]] : !shader.mat<4 x 4 x f32> -> f32
    %det = shader.mat.determinant %m : !shader.mat<4 x 4 x f32> -> f32
    // CHECK: shader.mat.column %[[M]][%{{.*}}] : !shader.mat<4 x 4 x f32> -> vector<4xf32>
    %col = shader.mat.column %m[%zero] : !shader.mat<4 x 4 x f32> -> vector<4xf32>
    // CHECK: shader.mat.insert_column %{{.*}} into %[[M]][%{{.*}}] : vector<4xf32>, !shader.mat<4 x 4 x f32>
    %m2 = shader.mat.insert_column %col into %m[%zero] : vector<4xf32>, !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.construct %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32> -> !shader.mat<4 x 4 x f32>
    %mc = shader.mat.construct %p, %p, %p, %p : vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32> -> !shader.mat<4 x 4 x f32>
    // CHECK: shader.mat.splat %{{.*}} : f32 -> !shader.mat<3 x 3 x f32>
    %m3 = shader.mat.splat %one : f32 -> !shader.mat<3 x 3 x f32>
    // CHECK: shader.mat.convert %[[M]] : !shader.mat<4 x 4 x f32> -> !shader.mat<3 x 3 x f32>
    %m33 = shader.mat.convert %m : !shader.mat<4 x 4 x f32> -> !shader.mat<3 x 3 x f32>
    %v3 = vector.broadcast %one : f32 to vector<3xf32>
    %v2 = vector.broadcast %one : f32 to vector<2xf32>
    // CHECK: shader.mat.outer_product %{{.*}}, %{{.*}} : vector<3xf32>, vector<2xf32> -> !shader.mat<2 x 3 x f32>
    %op = shader.mat.outer_product %v3, %v2 : vector<3xf32>, vector<2xf32> -> !shader.mat<2 x 3 x f32>
    // CHECK: shader.mat.times_vec %{{.*}}, %{{.*}} : !shader.mat<2 x 3 x f32>, vector<2xf32> -> vector<3xf32>
    %ns = shader.mat.times_vec %op, %v2 : !shader.mat<2 x 3 x f32>, vector<2xf32> -> vector<3xf32>

    // CHECK: %[[A:.*]] = shader.load_uniform @uPts : !shader.array<8 x vector<4xf32>>
    %a = shader.load_uniform @uPts : !shader.array<8 x vector<4xf32>>
    // CHECK: shader.array.extract %[[A]][%{{.*}}] : !shader.array<8 x vector<4xf32>> -> vector<4xf32>
    %e = shader.array.extract %a[%zero] : !shader.array<8 x vector<4xf32>> -> vector<4xf32>
    // CHECK: shader.array.insert %{{.*}} into %[[A]][%{{.*}}] : vector<4xf32>, !shader.array<8 x vector<4xf32>>
    %a2 = shader.array.insert %e into %a[%zero] : vector<4xf32>, !shader.array<8 x vector<4xf32>>
    // CHECK: shader.array.construct(%{{.*}}, %{{.*}}) : (f32, f32) -> !shader.array<2 x f32>
    %a3 = shader.array.construct(%one, %one) : (f32, f32) -> !shader.array<2 x f32>

    // CHECK: shader.struct.construct(%{{.*}}, %{{.*}}) : (f32, vector<3xf32>) -> !shader.struct<"Light", f32, vector<3xf32>>
    %st = shader.struct.construct(%one, %v3) : (f32, vector<3xf32>) -> !shader.struct<"Light", f32, vector<3xf32>>
    // CHECK: shader.struct.extract %{{.*}}[1] : !shader.struct<"Light", f32, vector<3xf32>> -> vector<3xf32>
    %se = shader.struct.extract %st[1] : !shader.struct<"Light", f32, vector<3xf32>> -> vector<3xf32>
    // CHECK: shader.struct.insert %{{.*}} into %{{.*}}[0] : f32, !shader.struct<"Light", f32, vector<3xf32>>
    %si = shader.struct.insert %one into %st[0] : f32, !shader.struct<"Light", f32, vector<3xf32>>

    // CHECK: shader.store_output @gl_Position, %{{.*}} : vector<4xf32>
    shader.store_output @gl_Position, %mv : vector<4xf32>
    return
  }

  // ── compute entry: SSBO and images ──────────────────────────────────────
  // CHECK: func.func @cs_main() attributes {shader.stage = #shader.stage<compute>, shader.workgroup_size = array<i32: 8, 8, 1>}
  func.func @cs_main() attributes {shader.stage = #shader.stage<compute>, shader.workgroup_size = array<i32: 8, 8, 1>} {
    %zero = arith.constant 0 : i32
    // CHECK: shader.ssbo_load @cells[%{{.*}}] : i32
    %x = shader.ssbo_load @cells[%zero] : i32
    // CHECK: shader.ssbo_store @next[%{{.*}}], %{{.*}} : i32
    shader.ssbo_store @next[%zero], %x : i32
    %img = shader.load_uniform @uImg : !shader.image<d2>
    %xy = vector.broadcast %zero : i32 to vector<2xi32>
    // CHECK: shader.image_load %{{.*}}, %{{.*}} : !shader.image<d2>, vector<2xi32>
    %tx = shader.image_load %img, %xy : !shader.image<d2>, vector<2xi32>
    // CHECK: shader.image_store %{{.*}}, %{{.*}}, %{{.*}} : !shader.image<d2>, vector<2xi32>
    shader.image_store %img, %xy, %tx : !shader.image<d2>, vector<2xi32>
    return
  }
}
