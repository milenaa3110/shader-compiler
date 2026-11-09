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


TESTS = {"T1.1": t1_1, "T1.2": t1_2, "T1.3": t1_3, "T1.6": t1_6}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tests", nargs="+", choices=sorted(TESTS), default=sorted(TESTS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"sizes": PILOT_SIZES, "variants": []}
    for test in args.tests:
        for name, params, vs, fs, verts in TESTS[test]():
            d = args.out / name
            d.mkdir(exist_ok=True)
            (d / "vs.src").write_text(vs)
            (d / "fs.src").write_text(fs)
            entry = {"name": name, "test": test, "params": params, "kind": "fragment",
                     "verts": verts, "sizes": PILOT_SIZES}
            if "texture" in params:
                entry["texture"] = params["texture"]  # hosts get --texture N
            if test in EXCEPTIONS:
                entry["known_exception"] = EXCEPTIONS[test]
            (d / "params.json").write_text(json.dumps(entry, indent=2) + "\n")
            manifest["variants"].append(entry)
            print(f"  {name}: {params}")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(manifest['variants'])} variants -> {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
