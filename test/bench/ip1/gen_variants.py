#!/usr/bin/env python3
"""IP1 variant generator: shader sources from templates, plus a manifest.

Every swept parameter (FMA count, evaluation count, GRID, ...) is written
into the shader source as a literal, never passed as a uniform, so the
compilers see a fixed workload. Resolution and frame count are not variant
parameters: the hosts take them at run time (--size/--frames on RISC-V,
positional arguments on Vulkan), so one build serves every size.

Output, for each variant <name>:
  <out>/<name>/vs.src, fs.src   the exact sources both backends compile
  <out>/<name>/params.json      test id, parameters, vertex count, run points
and <out>/manifest.json listing all of them. The build and run scripts read
only the manifest, so the sources and parameters travel with the results.

  Usage: python3 test/bench/ip1/gen_variants.py --out DIR [--tests T1.1 T1.3 ...]
"""
import argparse
import json
from pathlib import Path
import re
from string import Template

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
TEMPLATES = HERE / "templates"
SCENE_VS = ROOT / "test/shaders/pipeline/scene_vs.src"
ANIM = ROOT / "test/shaders/animations"

# Pilot points (paper-experiments plan). Sizes are square resolutions the
# runner measures each variant at; they are not baked into the shaders.
PILOT_SIZES = [256, 1024]


def render(template, params):
    # substitute() raises on a missing key, so a typo cannot leave ${X} in a shader.
    text = Template((TEMPLATES / template).read_text()).substitute(params)
    if "${" in text:
        raise SystemExit(f"{template}: unresolved placeholder")
    return text


def t1_1():
    for fmas in (1, 16, 256, 1024):
        if fmas < 16:
            fs = render("t1_1_fma_scalar_fs.src", {"FMAS": fmas, "ITERS": fmas})
        else:
            if fmas % 16:
                raise SystemExit(f"T1.1: {fmas} is not a multiple of 16")
            fs = render("t1_1_fma_fs.src", {"FMAS": fmas, "ITERS": fmas // 16})
        yield f"t1_1_fma{fmas}", {"fmas_per_pixel": fmas}, SCENE_VS.read_text(), fs, 6


T1_2_SEED = 12
# Reads per pixel at the 512^2 texture, and the texture-size sweep at k = 4:
# 64^2 RGBA8 (16 KB) fits L1, 256^2 (256 KB) the 512 KB L2 of an X60
# cluster, 512^2 (1 MB) neither, 2048^2 (16 MB) nothing at all.
T1_2_POINTS = [(k, 512) for k in (1, 4, 16)] + [(4, n) for n in (64, 256, 2048)]


def t1_2():
    import random
    for k, tex in T1_2_POINTS:
        for access in ("ordered", "random"):
            # Seeded per point, so a variant's offsets do not depend on which
            # other points are generated.
            rng = random.Random(f"{T1_2_SEED}-{k}-{tex}-{access}")
            side = int(round(k ** 0.5))
            lines = []
            for i in range(k):
                if access == "ordered":
                    # Texel steps inside a side x side block.
                    ox, oy = (i % side) / tex, (i // side) / tex
                    expr = f"uv + vec2({ox:.8f}, {oy:.8f})"
                else:
                    # uv * S magnifies the backends' last-bit differences in
                    # the interpolated vUV by S * tex texels; above 512^2 S
                    # shrinks with the texture so that stays what it is at
                    # 512^2 (2048^2 with the full S missed the check by 2-3
                    # LSB on the noise channel). Neighbouring pixels still
                    # land tens of texels apart.
                    scale = min(1.0, 512 / tex)
                    sx, sy = rng.uniform(23.0, 97.0) * scale, rng.uniform(23.0, 97.0) * scale
                    ox, oy = rng.random(), rng.random()
                    expr = f"uv * vec2({sx:.4f}, {sy:.4f}) + vec2({ox:.6f}, {oy:.6f})"
                lines.append(f"    sum = sum + texture(tex, {expr});")
            fs = render("t1_2_tex_fs.src", {"K": k, "ACCESS": access, "SEED": T1_2_SEED, "TEX": tex,
                                            "SAMPLES": "\n".join(lines), "INV_K": f"{1.0 / k:.8f}"})
            yield (f"t1_2_tex{k}_{access}_t{tex}", {"reads_per_pixel": k, "access": access, "texture": tex,
                                                     "seed": T1_2_SEED}, SCENE_VS.read_text(), fs, 6)


def t1_3():
    # Argument maps that keep every chain bounded (see the template).
    maps = {"sin": ("0.9", "0.1"), "cos": ("0.9", "0.1"), "exp": ("-0.5", "0.0")}
    evals = 256
    for func, (mul, add) in maps.items():
        fs = render("t1_3_transc_fs.src",
                    {"FUNC": func, "EVALS": evals, "ITERS": evals // 16, "MUL": mul, "ADD": add})
        yield f"t1_3_{func}{evals}", {"function": func, "evals_per_pixel": evals}, SCENE_VS.read_text(), fs, 6


# Memory- vs compute-bound workloads. Each variant's texture is tied to its
# render size, so every T1.4 variant runs at one size only (params "size").
# 256^2 render: STREAM texture 512^2 = 1 MB, already more than an X60
# cluster's 512 KB L2; 1024^2: 2048^2 = 16 MB, DRAM.
T1_4_SIZES = [256, 1024]
# 1024 and 4096 (added after the first board run): at 256 the CPU curve was
# still flat — one FMA is ~0.33 cycles/pixel there against ~800 cycles of
# sampling and per-pixel overhead, so its ridge lies around ~2500.
T1_4_FMAS = [16, 64, 256, 1024, 4096]
T1_4_RADII = [1, 4, 16]


def t1_4():
    import math
    for size in T1_4_SIZES:
        tex = 2 * size  # STREAM / intensity: own 2x2 texel block per pixel
        kernels = {
            "copy": (1, "    vec4 c = a;"),
            "triad": (2, "    vec4 b = texture(tex, vUV + vec2(0.0, 0.5));\n"
                         "    vec4 c = fma(b, vec4(0.5), a) * 0.6666667;"),
        }
        for kernel, (reads, body) in kernels.items():
            fs = render("t1_4_stream_fs.src", {"KERNEL": kernel, "READS": reads, "TEX": tex, "BODY": body})
            yield (f"t1_4_stream_{kernel}_s{size}",
                   {"kind": "stream", "kernel": kernel, "reads_per_pixel": reads, "texture": tex, "size": size},
                   SCENE_VS.read_text(), fs, 6)
        # STREAM over an SSBO: one vec4 (16 B) per pixel, no sampler, so the
        # CPU measures memory rather than its software bilinear filter. At
        # 1024^2 the buffer is 16 MB, the same footprint as the 2048^2 RGBA8
        # texture of the sampled STREAM.
        half = size // 2
        ssbo_kernels = {
            "copy": (1, "    vec4 c = a;"),
            "triad": (2, f"    int y2 = y + {half};\n"
                         f"    if (y2 >= {size}) {{ y2 = y2 - {size}; }}\n"
                         f"    vec4 b = sdata[y2 * {size} + x];\n"
                         "    vec4 c = fma(b, vec4(0.5), a) * 0.6666667;"),
        }
        for kernel, (reads, body) in ssbo_kernels.items():
            fs = render("t1_4_ssbo_fs.src", {"KERNEL": kernel, "READS": reads, "N": size, "BODY": body})
            yield (f"t1_4_ssbo_{kernel}_s{size}",
                   {"kind": "stream_ssbo", "kernel": kernel, "reads_per_pixel": reads, "ssbo": size,
                    "bytes_per_element": 16, "size": size},
                   SCENE_VS.read_text(), fs, 6)
        for fmas in T1_4_FMAS:
            fs = render("t1_4_intensity_fs.src", {"FMAS": fmas, "ITERS": fmas // 16, "TEX": tex})
            yield (f"t1_4_fma{fmas}_s{size}",
                   {"kind": "intensity", "fmas_per_pixel": fmas, "reads_per_pixel": 1, "texture": tex,
                    "size": size},
                   SCENE_VS.read_text(), fs, 6)
        for r in T1_4_RADII:
            sigma = r / 2
            w = [math.exp(-(i * i) / (2 * sigma * sigma)) for i in range(-r, r + 1)]
            total = sum(w)
            lines = [f"    sum = sum + texture(tex, uv + vec2({i / size:.8f}, 0.0)) * {wi / total:.8f};"
                     for i, wi in zip(range(-r, r + 1), w)]
            fs = render("t1_4_blur_fs.src", {"R": r, "TAPS": 2 * r + 1, "SIGMA": sigma, "TEX": size,
                                             "SAMPLES": "\n".join(lines)})
            yield (f"t1_4_blur_r{r}_s{size}",
                   {"kind": "blur", "radius": r, "reads_per_pixel": 2 * r + 1, "texture": size, "size": size},
                   SCENE_VS.read_text(), fs, 6)


def t1_4_diag():
    # Not a paper measurement: locates the GPU fma4096 anomaly (T1.4 v12).
    # 256^2 render (the anomaly is the same there, 15.6x) keeps it short.
    size, tex = 256, 512
    body = ("        a0 = fma(a0, k, c);\n        a1 = fma(a1, k, c);\n"
            "        a2 = fma(a2, k, c);\n        a3 = fma(a3, k, c);\n")
    def flat(iters, bound=None):
        return f"    for (int i = 0; i < {bound or iters}; i = i + 1) {{\n{body}    }}"
    shapes = [(f"flat{it}", "flat", it, flat(it)) for it in (64, 96, 128, 192, 256)]
    shapes.append(("nested16x16", "nested", 256,
                   "    for (int o = 0; o < 16; o = o + 1) {\n"
                   "        for (int i = 0; i < 16; i = i + 1) {\n"
                   + body.replace("        ", "            ") + "        }\n    }"))
    shapes.append(("dynamic256", "dynamic", 256,
                   "    int n = 256 + int(min(uTime, 0.0));\n" + flat(256, "n")))
    for tag, shape, iters, loop in shapes:
        fs = render("t1_4_fma_diag_fs.src", {"FMAS": iters * 16, "SHAPE": shape, "TEX": tex, "LOOP": loop})
        yield (f"t1_4d_{tag}_s{size}",
               {"kind": "diagnostic", "shape": shape, "iters": iters, "fmas_per_pixel": iters * 16,
                "texture": tex, "size": size},
               SCENE_VS.read_text(), fs, 6)


# Geometry and rasterization through the indexed-mesh hosts (rv_host_mesh /
# vk_host_mesh) with the existing mesh_vs.src + mesh_fs.src: a procedural
# icosphere sweep (320, 5120, 81920 triangles) and the 1.5 M-triangle teddy.
# Back-face culling on both sides, as in the mesh animation; the two hosts
# clear to different colours, so the frame check masks the background
# (gate 5 does the same for `mesh`).
T1_5_ICO_LEVELS = [2, 4, 6]
T1_5_TEDDY = "assets/teddy-bear/teddy-bear.obj"  # bundle-relative
MESH_BG = ["13,15,20", "0,0,0"]                  # Vulkan clear, RISC-V clear


def t1_5():
    vs = (ANIM / "mesh_vs.src").read_text()
    fs = (ANIM / "mesh_fs.src").read_text()
    for lvl in T1_5_ICO_LEVELS:
        tris = 20 * 4 ** lvl
        yield (f"t1_5_ico{lvl}", {"kind": "mesh", "mesh": f"icosphere:{lvl}", "triangles": tris},
               vs, fs, 0)
    yield ("t1_5_teddy", {"kind": "mesh", "mesh": T1_5_TEDDY, "triangles": 1500004,
                          "assets": ["test/assets/teddy-bear"], "sizes": [1024]},
           vs, fs, 0)


def t1_6():
    # The terrain shader itself, with its GRID literal replaced: the vertex
    # work is exactly the existing animation's, only the mesh density changes.
    base = (ANIM / "terrain_vs.src").read_text()
    for grid in (32, 256, 1024):
        vs, n = re.subn(r"float GRID = 32\.0;", f"float GRID = {grid}.0;", base)
        if n != 1:
            raise SystemExit("T1.6: terrain_vs.src no longer has exactly one 'float GRID = 32.0;'")
        vs = (f"# IP1 T1.6 — generated from test/shaders/animations/terrain_vs.src, GRID={grid}\n"
              f"# ({grid}x{grid} quads, {grid * grid * 6} vertices).\n") + vs
        yield (f"t1_6_grid{grid}", {"grid": grid, "vertices": grid * grid * 6},
               vs, (ANIM / "terrain_fs.src").read_text(), grid * grid * 6)


# Known numerical exceptions for check_bundle.sh, as FRAME_SPIRV_EXCEPTIONS
# for gate 5: the variant goes through the same check; one that misses the
# criterion is reported KNOWN-EXCEPTION with this reason instead of FAIL.
EXCEPTIONS = {
    "T1.6": "terrain_vs picks the vertex colour with step(h, 0.28) / step(0.70, h) on a "
            "sum of sin/cos; the PowerVR's VS sin/cos round differently enough to put "
            "some vertices on the other side of a threshold, so whole triangles along "
            "the water/land/snow contours change colour (board, 2026-11-09: 0.09-0.41 % "
            "of pixels, 242 of 269 off pixels of grid256 on the contours; LavaPipe "
            "0.0015 %). Same mechanism as galaxy in gate 5.",
}


# Same, keyed by variant name, where only one variant of a test is affected.
VARIANT_EXCEPTIONS = {
    "t1_5_teddy": "teddy's 4096^2 diffuse texture has no mip chain and is minified 15-60x "
                  "on screen; the PowerVR's lower-precision bilinear weights then pick other "
                  "texels than the fp32 software filter in high-contrast regions (board, "
                  "2026-11-12: 27-29 % of model pixels off at 256^2, 6 % at 1024^2, median "
                  "neighbour contrast of the off pixels 46 vs 17 overall, ~1 % of them > 32; "
                  "coverage mismatches only 6-36 px). LavaPipe (fp32 filtering) matches: "
                  "0.0107 %. Same class as galaxy in gate 5.",
}


# Gate 5 on the board for the two mesh-host tests (compare_spirv_rv.sh runs
# them only locally, on LavaPipe + QEMU): the same pairs as FRAME_SPIRV_MESH in
# frame_tests.sh, at gate 5's 768x768, so check_bundle.sh compares PowerVR with
# native RISC-V. Diagnostic (-diag): checked, not part of the default timing.
JEEP = ["test/assets/Jeep_Renegade_2016.obj", "test/assets/Jeep_Renegade_2016.mtl",
        "test/assets/car_jeep_ren.jpg"]


def gate5_mesh():
    vs = (ANIM / "mesh_vs.src").read_text()
    yield ("g5_mesh", {"kind": "mesh", "mesh": "icosphere:3", "triangles": 1280, "sizes": [768]},
           vs, (ANIM / "mesh_fs.src").read_text(), 0)
    yield ("g5_discard_mesh", {"kind": "mesh", "mesh": "assets/Jeep_Renegade_2016.obj", "assets": JEEP,
                               "sizes": [768]},
           vs, (ROOT / "test/shaders/pipeline/discard_mesh_fs.src").read_text(), 0)


TESTS = {"T1.1": t1_1, "T1.2": t1_2, "T1.3": t1_3, "T1.4": t1_4, "T1.4-diag": t1_4_diag,
         "T1.5": t1_5, "T1.6": t1_6, "G5-diag": gate5_mesh}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    # Diagnostic sets (suffix -diag) are generated only when named.
    parser.add_argument("--tests", nargs="+", choices=sorted(TESTS),
                        default=sorted(t for t in TESTS if not t.endswith("-diag")))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"sizes": PILOT_SIZES, "variants": []}
    for test in args.tests:
        for name, params, vs, fs, verts in TESTS[test]():
            d = args.out / name
            d.mkdir(exist_ok=True)
            (d / "vs.src").write_text(vs)
            (d / "fs.src").write_text(fs)
            # A variant whose texture is tied to the render size runs at that size only.
            sizes = [params["size"]] if "size" in params else params.get("sizes", PILOT_SIZES)
            entry = {"name": name, "test": test, "params": params, "kind": "fragment",
                     "verts": verts, "sizes": sizes}
            if params.get("kind") == "mesh":
                # Mesh hosts: geometry from --mesh (icosphere:N or a bundle-
                # relative OBJ), no vertex count, masked background.
                entry.update(kind="mesh", mesh=params["mesh"], bg=MESH_BG,
                             assets=params.get("assets", []))
                del entry["verts"]
            if "texture" in params:
                entry["texture"] = params["texture"]  # hosts get --texture N
            if "ssbo" in params:
                entry["ssbo"] = params["ssbo"]  # hosts get --ssbo N
            if test in EXCEPTIONS:
                entry["known_exception"] = EXCEPTIONS[test]
            if name in VARIANT_EXCEPTIONS:
                entry["known_exception"] = VARIANT_EXCEPTIONS[name]
            (d / "params.json").write_text(json.dumps(entry, indent=2) + "\n")
            manifest["variants"].append(entry)
            print(f"  {name}: {params}")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(manifest['variants'])} variants -> {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
