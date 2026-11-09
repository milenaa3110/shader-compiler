#!/usr/bin/env python3
"""Build every IP1 variant for the board (variant A: all shader-dependent
artefacts are built here, the board only builds its Vulkan hosts and runs).

Reads <variants>/manifest.json (gen_variants.py) and, with the compilers and
bitcode of one CMake tree, produces per variant:
  <name>.vert.spv, <name>.frag.spv   irgen_spirv_mlir, checked with spirv-val
  <name>_rv.o                        irgen_riscv_mlir VS+FS, llvm-link with the
                                     tree's tex_inline.bc + vec_math.bc,
                                     opt -O3 / llc -O3 as CMake does, except
                                     that llc is told VLEN (+zvl<32*width>b)
  <name>.rv                          static rv_host_fragment, VERT_COUNT baked
                                     as the default (the runner passes --verts)
The variant sources and params.json are copied next to them, and
build_info.json records the packet width, git revision and tool versions.

The packet width is baked into irgen_riscv_mlir, vec_math.bc and the host,
so the tree must be configured for the board: -DSHADER_PACKET_WIDTH=8 (K1,
VLEN 256). --expect-width makes a mismatch an error instead of a surprise.

  Usage: python3 test/bench/ip1/build_bundle.py --build build-bpi
           --variants DIR --out BUNDLE [--expect-width 8] [--names a b ...]
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / "src/runtime"
HOST_SRC = ROOT / "test/rv_host/rv_host_fragment.cpp"


def run(cmd, log, stdin=None):
    with open(stdin, "rb") if stdin else open("/dev/null", "rb") as inp:
        r = subprocess.run(list(map(str, cmd)), stdin=inp, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    with open(log, "a") as f:
        f.write("$ " + " ".join(map(str, cmd)) + (f" < {stdin}" if stdin else "") + "\n" + r.stdout)
    if r.returncode:
        raise SystemExit(f"command failed (exit {r.returncode}), see {log}:\n  " + " ".join(map(str, cmd)))
    return r.stdout


def cache_value(cache, key):
    m = re.search(rf"^{key}:[A-Z]+=(.*)$", cache, re.M)
    if not m or not m[1]:
        raise SystemExit(f"{key} not set in CMakeCache.txt")
    return m[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--variants", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expect-width", type=int)
    p.add_argument("--names", nargs="+")
    a = p.parse_args()
    b = a.build.resolve()
    cache = (b / "CMakeCache.txt").read_text()
    width = int(re.search(r"SHADER_PACKET_WIDTH=(\d+)", (b / "packet_width.env").read_text())[1])
    if a.expect_width and width != a.expect_width:
        raise SystemExit(f"{b} has packet width {width}, expected {a.expect_width}")
    if cache_value(cache, "SHADER_RISCV_IRGEN") != "irgen_riscv_mlir":
        raise SystemExit(f"{b} is not configured with SHADER_RISCV_IRGEN=irgen_riscv_mlir")
    tools = {k: cache_value(cache, k) for k in ("LLVM_LINK_BIN", "LLVM_OPT_BIN", "LLVM_LLC_BIN", "CROSS_CXX_BIN")}
    march = cache_value(cache, "RV_MARCH")
    mabi = cache_value(cache, "RV_MABI")
    # Plain +v lets llc assume only VLEN >= 128, so a width-8 packet
    # (<8 x float>, 256 bits) is laid out as LMUL=2 and the register file
    # holds half as many values: T1.1's 16 accumulators spilled and packet
    # mode ran 2x slower than scalar on the board (pilot1). The packet width
    # already fixes VLEN = 32 * width (the host aborts otherwise), so say so.
    # The bitcode (tex_inline, vec_math) and the host are compiled with
    # RV_MARCH; it must state the same VLEN, or clang tags their functions
    # vscale_range(2,...) and llc aborts on the mismatch with +zvl.
    mattr = f"+m,+a,+f,+d,+v,+zvl{32 * width}b"
    if f"zvl{32 * width}b" not in march:
        raise SystemExit(f"{b}: RV_MARCH={march} does not state VLEN {32 * width}; "
                         f"configure with -DRV_MARCH=rv64gcv_zvl{32 * width}b")
    irgen_rv = b / "riscv/irgen_riscv_mlir"
    irgen_spv = b / "spirv/irgen_spirv_mlir"
    bcs = [b / "llvm/tex_inline.bc", b / "llvm/vec_math.bc"]
    for f in [irgen_rv, irgen_spv, *bcs]:
        if not f.exists():
            raise SystemExit(f"missing {f}; build irgen_riscv_mlir irgen_spirv_mlir tex_inline.bc vec_math.bc first")

    manifest = json.loads((a.variants / "manifest.json").read_text())
    variants = [v for v in manifest["variants"] if not a.names or v["name"] in a.names]
    if a.names and len(variants) != len(a.names):
        raise SystemExit("unknown name in --names")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # pipeline_runtime.cpp does not depend on the shader: compile it once.
    rt_obj = out / "pipeline_runtime.o"
    arch = [f"-march={march}", f"-mabi={mabi}", f"-DSHADER_PACKET_WIDTH={width}"]
    run([tools["CROSS_CXX_BIN"], "-std=c++20", "-O3", "-fopenmp", *arch, f"-I{RUNTIME}",
         "-c", RUNTIME / "pipeline_runtime.cpp", "-o", rt_obj], out / "runtime.log")

    for v in variants:
        n = v["name"]
        src = a.variants / n
        d = out / "variants" / n
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for f in ("vs.src", "fs.src", "params.json"):
            shutil.copy(src / f, d / f)
        log = d / "build.log"
        for stage, ext in (("vs", "vert"), ("fs", "frag")):
            spv = d / f"{n}.{ext}.spv"
            run([irgen_spv, spv], log, stdin=d / f"{stage}.src")
            run(["spirv-val", "--target-env", "vulkan1.1", spv], log)
            run([irgen_rv, d / f"{stage}_rv.ll"], log, stdin=d / f"{stage}.src")
        ll, optll, obj = d / f"{n}_rv.ll", d / f"{n}_rv.opt.ll", d / f"{n}_rv.o"
        run([tools["LLVM_LINK_BIN"], d / "vs_rv.ll", d / "fs_rv.ll", *bcs, "-S", "-o", ll], log)
        run([tools["LLVM_OPT_BIN"], "-O3", "--fp-contract=fast", "-S", ll, "-o", optll], log)
        run([tools["LLVM_LLC_BIN"], "-O3", "--fp-contract=fast", "-filetype=obj", "-relocation-model=pic",
             "-mtriple=riscv64-unknown-linux-gnu", f"-mattr={mattr}", optll, "-o", obj], log)
        run([tools["CROSS_CXX_BIN"], "-std=c++20", "-O3", "-static", "-fopenmp", *arch, f"-I{RUNTIME}",
             f'-DANIM_NAME="{n}"', "-DNFRAMES=300", "-DWIDTH=512", "-DHEIGHT=512",
             f"-DVERT_COUNT={v['verts']}", HOST_SRC, rt_obj, obj, "-o", d / f"{n}.rv"], log)
        for f in ("vs_rv.ll", "fs_rv.ll", f"{n}_rv.ll"):
            (d / f).unlink()
        print(f"  {n}: ok")

    # The board builds only the Vulkan host, from these sources (same relative
    # layout as the repo, so the #includes resolve) with build_vk_host.sh.
    src_dir = out / "host_src"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    for rel in ("test/vk_host", "test/benchmark_options.h", "test/procedural_texture.h", "src/common"):
        s = ROOT / rel
        (shutil.copytree if s.is_dir() else shutil.copy)(s, src_dir / rel)
    script = out / "build_vk_host.sh"
    script.write_text(
        "#!/bin/sh\n"
        "# Builds the Vulkan fragment host on the board (needs libvulkan-dev, libfmt-dev).\n"
        "set -e\ncd \"$(dirname \"$0\")\"\n"
        "g++ -std=c++20 -O2 -Wno-missing-field-initializers host_src/test/vk_host/vk_host_fragment.cpp \\\n"
        "    -lvulkan -lfmt -o spirv_vulkan_host\n"
        "echo \"built $(pwd)/spirv_vulkan_host\"\n")
    script.chmod(0o755)
    here = Path(__file__).resolve().parent
    for f in (here / "run_ip1.py", here / "check_bundle.sh", ROOT / "test/script/frame_compare.py"):
        shutil.copy(f, out / f.name)

    git = lambda *c: subprocess.run(["git", *c], cwd=ROOT, stdout=subprocess.PIPE, text=True).stdout.strip()
    version = lambda t: subprocess.run([t, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.splitlines()[:2]
    info = {"packet_width": width, "march": march, "mabi": mabi, "build_tree": str(b),
            "git_head": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "tools": {k: {"path": t, "version": version(t)} for k, t in tools.items()},
            "opt_flags": "-O3 --fp-contract=fast", "llc_mattr": mattr}
    (out / "build_info.json").write_text(json.dumps(info, indent=2) + "\n")
    m = dict(manifest, variants=variants)
    (out / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(f"{len(variants)} variants built -> {out}")


if __name__ == "__main__":
    main()
