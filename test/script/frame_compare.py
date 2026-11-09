#!/usr/bin/env python3
# frame_compare.py — per-frame comparison of two raw RGB streams of W x H
# frames (MLIR_PLAN.md gate 5; used by compare_spirv_rv.sh and
# test/bench/ip1/check_bundle.sh). Prints one
# "F <frame> <off> <pct> <worst> <coverage-mismatch>" line per frame and a
# final "S pass|fail <frames> <failing-frames> <max-pct> <max-pct-frame>
# <worst> <total-off> <total-coverage-mismatch>" line. A pixel is off if any
# channel differs by more than tol; a frame fails if more than max-bad % of
# its pixels are off. bgA/bgB are each render's background colour ("r,g,b")
# or "-" when the hosts share one. Rows are compared as byte strings first,
# so only rows that differ are walked pixel by pixel (no numpy needed).
#
#   Usage: frame_compare.py A.raw B.raw TOL MAX_BAD_PCT W H BG_A BG_B
import sys
a = open(sys.argv[1], 'rb').read(); b = open(sys.argv[2], 'rb').read()
tol = int(sys.argv[3]); maxbad = float(sys.argv[4]); W = int(sys.argv[5]); H = int(sys.argv[6])
bga = None if sys.argv[7] == '-' else tuple(int(x) for x in sys.argv[7].split(','))
bgb = None if sys.argv[8] == '-' else tuple(int(x) for x in sys.argv[8].split(','))
row = W * 3; frame = row * H
n = min(len(a), len(b)) // frame
if n == 0: print("S fail 0 0 0 0 nodata 0 0"); sys.exit(0)
failing = 0; maxpct = 0.0; maxf = 0; worst = 0; total = 0; totcov = 0
for f in range(n):
    off = 0; fw = 0; cov = 0
    for r in range(H):
        s = f * frame + r * row
        if bga is None and a[s:s + row] == b[s:s + row]: continue
        for i in range(s, s + row, 3):
            pa = (a[i], a[i+1], a[i+2]); pb = (b[i], b[i+1], b[i+2])
            if bga is not None:
                ina, inb = pa != bga, pb != bgb
                if not ina and not inb: continue
                if ina != inb: off += 1; cov += 1; continue
            d = max(abs(pa[0] - pb[0]), abs(pa[1] - pb[1]), abs(pa[2] - pb[2]))
            if d > tol: off += 1
            if d > fw: fw = d
    pct = 100.0 * off / (W * H)
    print(f"F {f} {off} {pct:.4f} {fw} {cov}")
    if pct > maxbad: failing += 1
    if pct > maxpct: maxpct, maxf = pct, f
    worst = max(worst, fw); total += off; totcov += cov
print(f"S {'pass' if failing == 0 else 'fail'} {n} {failing} {maxpct:.4f} {maxf} {worst} {total} {totcov}")
