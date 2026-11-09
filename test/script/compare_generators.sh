#!/usr/bin/env bash
# compare_generators.sh — frame-level equivalence of the two RISC-V generators
# (MLIR_PLAN.md gate 5/6 for step 4).
#
# For every animation in FRAME_ANIMATIONS (frame_tests.sh — an explicit list;
# a binary missing in either tree is a FAIL, not a skip), the first K
# frames are rendered under QEMU in scalar and in packet mode, captured as raw
# RGB (a fake `ffmpeg` on PATH that just stores the pipe), and compared byte
# by byte. A pixel may differ by at most 1 LSB per channel (the tolerance the
# packet benchmark already uses); anything larger fails the animation.
#
#   Usage: bash test/script/compare_generators.sh [--frames K] [--modes "scalar packet"]
#            [--a build] [--b build-mlir] [--names "mandelbrot julia ..."]

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$SCRIPT_DIR/frame_tests.sh"
A="$ROOT/build"; B="$ROOT/build-mlir"; K=4; MODES="scalar packet"; NAMES="${FRAME_ANIMATIONS[*]}"
while [ $# -gt 0 ]; do
    case "$1" in
        --frames) K="$2"; shift 2 ;;
        --modes) MODES="$2"; shift 2 ;;
        --a) A="$2"; shift 2 ;;
        --b) B="$2"; shift 2 ;;
        --names) NAMES="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
QEMU="$(command -v qemu-riscv64-static || command -v qemu-riscv64 || true)"
[ -n "$QEMU" ] || { echo "qemu-riscv64 not found"; exit 1; }
SYSROOT=/usr/riscv64-linux-gnu
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin"
printf '#!/bin/sh\ncat > "$FAKE_FFMPEG_OUT"\n' > "$TMP/bin/ffmpeg"; chmod +x "$TMP/bin/ffmpeg"

GREEN="\033[0;32m"; RED="\033[0;31m"; CYAN="\033[0;36m"; RST="\033[0m"

# Render K frames of $1 (binary) in mode $2 into raw file $3.
capture() {
    local bin="$1" mode="$2" out="$3"
    ( cd "$(dirname "$bin")" && FAKE_FFMPEG_OUT="$out" PATH="$TMP/bin:$PATH" \
        "$QEMU" -L "$SYSROOT" "./$(basename "$bin")" --video --packet-mode "$mode" 2>/dev/null \
        | grep -m "$K" "] frame " >/dev/null )
    [ -s "$out" ]
}

compare() {  # raw files a b; prints "ok"/"diff <maxdelta> <mismatching-pixels> <frames>"
    python3 - "$1" "$2" <<'EOF'
import sys
a = open(sys.argv[1],'rb').read(); b = open(sys.argv[2],'rb').read()
frame = 512*512*3
n = min(len(a), len(b)) // frame
if n == 0: print("diff nodata 0 0"); sys.exit(0)
a = a[:n*frame]; b = b[:n*frame]
bad = 0; worst = 0
for i in range(0, n*frame, 3):
    d = max(abs(a[i]-b[i]), abs(a[i+1]-b[i+1]), abs(a[i+2]-b[i+2]))
    if d > 1: bad += 1
    if d > worst: worst = d
print("ok" if bad == 0 else f"diff {worst} {bad} {n}", n)
EOF
}

echo -e "\n${CYAN}Frame comparison: $(basename "$A") vs $(basename "$B"), $K frames, modes: $MODES${RST}"
pass=0; fail=0
for n in $NAMES; do
    missing=""
    for t in "$A" "$B"; do [ -x "$t/riscv/$n.rv" ] || missing="$missing $t/riscv/$n.rv"; done
    if [ -n "$missing" ]; then
        echo -e "  ${RED}FAIL${RST}  $n: missing binary:$missing"; fail=$((fail+1)); continue
    fi
    for mode in $MODES; do
        if ! capture "$A/riscv/$n.rv" "$mode" "$TMP/a.raw" || ! capture "$B/riscv/$n.rv" "$mode" "$TMP/b.raw"; then
            echo -e "  ${RED}FAIL${RST}  $n ($mode): no frames captured"; fail=$((fail+1)); continue
        fi
        res="$(compare "$TMP/a.raw" "$TMP/b.raw")"
        case "$res" in
            ok*) echo -e "  ${GREEN}PASS${RST}  $n ($mode): ${res#ok } frames identical within 1 LSB"; pass=$((pass+1)) ;;
            *)   echo -e "  ${RED}FAIL${RST}  $n ($mode): $res"; fail=$((fail+1)) ;;
        esac
        rm -f "$TMP/a.raw" "$TMP/b.raw"
    done
done
echo -e "\n Generator Frame Suite: ${GREEN}PASS${RST} $pass  ${RED}FAIL${RST} $fail\n"
[ "$fail" -eq 0 ]
