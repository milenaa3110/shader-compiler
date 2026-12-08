#!/usr/bin/env python3
"""T1.8 — the MLIR pipeline over the whole shader corpus (no board needed).

Every test/shaders/**/*.src is compiled with both MLIR back ends of one CMake
tree (the board tree, so the packet width is the board's):

  RISC-V  irgen_riscv_mlir → opt -O3 → llc -O3 (+v, +zvl<32*width>b)
          does it compile; does the SPMD packetizer emit *_packet or fall
          back to scalar code, and at which site (SHADER_EMIT_PACKET);
          machine-code bytes of the scalar entry (fs_main/vs_main/cs_main)
          and of the packet function, from the object's symbol sizes
  SPIR-V  irgen_spirv_mlir → spirv-val --target-env vulkan1.1
          does it compile and validate; function instruction count

plus the compiler's own phase times (SHADER_PROFILE; median of --repeats
runs). Shaders under reject/ must be refused with their EXPECT-ERROR text.

  Usage (in the build VM):
    python3 test/bench/ip1/t1_8_corpus.py --build build-bpi --out build-bpi/t1_8

Writes <out>/t1_8.json (one record per shader) and prints a summary.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "test" / "shaders"


def cache_value(cache, key):
    m = re.search(rf"^{key}:[A-Z]+=(.*)$", cache, re.M)
    return m.group(1) if m else None


def run(cmd, stdin=None, env=None):
    p = subprocess.run([str(c) for c in cmd], input=stdin, capture_output=True, text=True, env=env)
    return p.returncode, p.stdout, p.stderr


def phases(stderr):
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"\[shader-profile\] phase=(\S+) ms=([0-9.]+)", stderr)}


def stage_of(src):
    m = re.search(r"@stage\((\w+)\)", src)
    return m.group(1) if m else None


def symbol_sizes(nm, obj):
    rc, out, _ = run([nm, "--print-size", "--defined-only", obj])
    sizes = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[2].lower() == "t":
            sizes[parts[3]] = int(parts[1], 16)
    return sizes


def spirv_instructions(dis_text):
    """Instructions inside function bodies (OpFunction .. OpFunctionEnd)."""
    n, inside = 0, False
    for line in dis_text.splitlines():
        s = line.strip()
        if " OpFunction " in f" {s} " or s.endswith("OpFunction") or re.search(r"= OpFunction\b", s):
            inside = True
        if inside and re.search(r"\bOp[A-Z]", s):
            n += 1
        if s == "OpFunctionEnd":
            inside = False
    return n


def compile_riscv(tools, src_path, src, tmp, repeats):
    rec = {}
    ll = tmp / "m.ll"
    env = dict(os.environ, SHADER_EMIT_PACKET="1", SHADER_PROFILE="1")
    times = []
    for _ in range(repeats):
        rc, out, err = run([tools["irgen_riscv"], ll], stdin=src, env=env)
        if rc != 0:
            rec.update(ok=False, error=(err.strip().splitlines() or ["?"])[-1])
            return rec
        times.append(phases(err))
    rec["ok"] = True
    rec["phases_ms"] = {k: statistics.median(t[k] for t in times) for k in times[0]}
    m = re.search(r"Emitted packet \(SPMD width (\d+)\)|packet: bailed \((.*)\)", out)
    if m and m.group(1):
        rec["packet"] = "emitted"
    elif m and m.group(2).startswith("no vertex/fragment entry"):
        rec["packet"] = "n/a"  # compute: the packetizer covers VS/FS only
    elif m:
        rec["packet"] = "bailed"
        rec["bail_reason"] = m.group(2)
    else:
        rec["packet"] = "n/a"  # no vertex/fragment entry (compute, library)
    optll, obj = tmp / "m.opt.ll", tmp / "m.o"
    opt_cmd = [tools["opt"], "-O3", "--fp-contract=fast", "-S", ll, "-o", optll]
    llc_cmd = [tools["llc"], "-O3", "--fp-contract=fast", "-filetype=obj", "-relocation-model=pic",
               "-mtriple=riscv64-unknown-linux-gnu", f"-mattr={tools['mattr']}", optll, "-o", obj]
    t_opt, t_llc = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        rc, _, err = run(opt_cmd)
        t_opt.append((time.perf_counter() - t0) * 1e3)
        if rc != 0:
            break
        t0 = time.perf_counter()
        rc, _, err = run(llc_cmd)
        t_llc.append((time.perf_counter() - t0) * 1e3)
        if rc != 0:
            break
    if rc == 0:
        rec["opt_ms"], rec["llc_ms"] = statistics.median(t_opt), statistics.median(t_llc)
    if rc != 0:
        rec.update(ok=False, error="opt/llc: " + (err.strip().splitlines() or ["?"])[-1])
        return rec
    sizes = symbol_sizes(tools["nm"], obj)
    rec["text_bytes"] = sum(sizes.values())
    rec["entry_bytes"] = {k: v for k, v in sizes.items() if re.fullmatch(r"(fs|vs|cs)_(main|invoke)", k)}
    rec["packet_bytes"] = {k: v for k, v in sizes.items() if k.endswith("_packet")}
    return rec


def compile_spirv(tools, src, tmp, repeats):
    rec = {}
    spv = tmp / "m.spv"
    env = dict(os.environ, SHADER_PROFILE="1")
    times = []
    for _ in range(repeats):
        rc, out, err = run([tools["irgen_spirv"], spv], stdin=src, env=env)
        if rc != 0:
            rec.update(ok=False, error=(err.strip().splitlines() or ["?"])[-1])
            return rec
        times.append(phases(err))
    rec["ok"] = True
    if times[0]:
        rec["phases_ms"] = {k: statistics.median(t[k] for t in times) for k in times[0]}
    rc, _, err = run(["spirv-val", "--target-env", "vulkan1.1", spv])
    rec["valid"] = rc == 0
    if rc != 0:
        rec["val_error"] = err.strip().splitlines()[0] if err.strip() else "?"
    rc, dis, _ = run(["spirv-dis", "--no-header", spv])
    rec["instructions"] = spirv_instructions(dis)
    rec["bytes"] = spv.stat().st_size
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    b = a.build.resolve()
    cache = (b / "CMakeCache.txt").read_text()
    width = int(cache_value(cache, "SHADER_PACKET_WIDTH"))
    tools = {
        "irgen_riscv": b / "riscv" / "irgen_riscv_mlir",
        "irgen_spirv": b / "spirv" / "irgen_spirv_mlir",
        "opt": cache_value(cache, "LLVM_OPT_BIN"),
        "llc": cache_value(cache, "LLVM_LLC_BIN"),
        "nm": Path(cache_value(cache, "LLVM_LLC_BIN")).parent / "llvm-nm-22",
        "mattr": f"+m,+a,+f,+d,+v,+zvl{32 * width}b",
    }
    if not Path(tools["nm"]).exists():
        tools["nm"] = "llvm-nm"
    for k in ("irgen_riscv", "irgen_spirv"):
        if not Path(tools[k]).exists():
            sys.exit(f"missing {tools[k]}")

    a.out.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for p in sorted(CORPUS.rglob("*.src")):
            rel = p.relative_to(CORPUS).as_posix()
            src = p.read_text()
            rec = {"shader": rel, "group": rel.split("/")[0], "stage": stage_of(src),
                   "lines": sum(1 for l in src.splitlines() if l.strip() and not l.strip().startswith(("#", "//")))}
            if rec["group"] == "reject":
                exp = re.search(r"EXPECT-ERROR:\s*(.*)", src)
                rc, out, err = run([tools["irgen_spirv"], tmp / "r.spv"], stdin=src)
                rc2, out2, err2 = run([tools["irgen_riscv"], tmp / "r.ll"], stdin=src)
                want = exp.group(1).strip() if exp else ""
                rec["reject"] = {"spirv": rc != 0 and want in out + err, "riscv": rc2 != 0 and want in out2 + err2,
                                 "expected": want}
            else:
                rec["riscv"] = compile_riscv(tools, p, src, tmp, a.repeats)
                rec["spirv"] = compile_spirv(tools, src, tmp, a.repeats)
            records.append(rec)
            r, s = rec.get("riscv", {}), rec.get("spirv", {})
            print(f"{rel:45} {str(rec['stage']):9} "
                  + (f"reject ok={rec['reject']}" if "reject" in rec else
                     f"rv={'ok' if r.get('ok') else 'FAIL'} packet={r.get('packet', '-'):8} "
                     f"{r.get('bail_reason', '')[:40]:40} spv={'ok' if s.get('ok') else 'FAIL'}"
                     f"{'' if s.get('valid', True) else ' INVALID'}"))

    info = {"build": str(b), "packet_width": width, "mattr": tools["mattr"], "repeats": a.repeats,
            "git": run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"])[1].strip(),
            "git_dirty": bool(run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"])[1].strip())}
    (a.out / "t1_8.json").write_text(json.dumps({"info": info, "shaders": records}, indent=1))

    comp = [r for r in records if "riscv" in r]
    rv_ok = sum(r["riscv"].get("ok", False) for r in comp)
    spv_ok = sum(r["spirv"].get("ok", False) for r in comp)
    spv_valid = sum(r["spirv"].get("valid", False) for r in comp)
    pk = [r for r in comp if r["riscv"].get("packet") in ("emitted", "bailed")]
    emitted = sum(r["riscv"]["packet"] == "emitted" for r in pk)
    rej = [r for r in records if "reject" in r]
    print(f"\n{len(comp)} shaders: RISC-V {rv_ok} ok, SPIR-V {spv_ok} ok / {spv_valid} valid; "
          f"packetizer {emitted}/{len(pk)} VS/FS emitted; reject {sum(r['reject']['spirv'] and r['reject']['riscv'] for r in rej)}/{len(rej)}")
    print(f"-> {a.out / 't1_8.json'}")


if __name__ == "__main__":
    main()
