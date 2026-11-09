#!/usr/bin/env bash
# compare_spirv_rv.sh — cross-backend frame equivalence (MLIR_PLAN.md gate 5).
#
# For every test in FRAME_SPIRV_TESTS (frame_tests.sh — an explicit list; a
# missing source or binary is a FAIL, not a skip), the SPIR-V that
# irgen_spirv_mlir emits for
# scene_vs.src + <anim>_fs.src is validated with spirv-val and rendered on the
# default Vulkan device (LavaPipe in WSL); the RISC-V binary built from the
# same <anim>_fs.src by the MLIR generator is rendered under QEMU (scalar
# mode). The first K frames of both are captured as raw RGB (a fake `ffmpeg`
# on PATH that just stores the pipe) and compared per pixel. The name `mesh`
# runs the indexed-mesh pair instead (mesh_vs.src + mesh_fs.src, icosphere:3,
# 768x768, spirv_vulkan_mesh_host vs mesh.rv).
#
# The RISC-V frames are the reference: an independent backend from the same
# source, not the old SPIR-V emitter. A pixel is "off" if any channel differs
# by more than --tol (default 1 LSB). Every frame is judged on its own (a sum
# over frames could hide one bad frame): an animation passes if no frame has
# more than --max-bad percent of its pixels off. Chaotic shaders
# (mandelbrot's set boundary) flip a few pixels completely on a last-ulp
# difference between the two backends' float code (FMA contraction on
# RISC-V), so "every pixel within 1 LSB" is not attainable for them.
#
# The default of 0.05 % per frame is PROVISIONAL: it comes from mandelbrot
# (30 frames: worst 0.0107 %; all 300 frames: worst 0.0214 %, p99 0.0202 %)
# and is to be re-checked as more animations pass. The per-frame table (off
# pixels, percentage, max delta) is always printed, so the threshold can be
# judged from the data.
#
# Known numerical exceptions (FRAME_SPIRV_EXCEPTIONS in frame_tests.sh, each
# with a reason) go through exactly the same check. One that misses the
# criterion is reported as KNOWN-EXCEPTION with its reason instead of FAIL;
# one that meets it is a PASS (with a note that the exception may be
# obsolete). The summary counts PASS, FAIL and KNOWN-EXCEPTION separately;
# only FAIL makes the exit status non-zero.
#
# Mesh frames: the two hosts clear to different colours (Vulkan
# (0.05, 0.06, 0.08) = RGB 13,15,20; the RISC-V rasterizer black), which says
# nothing about the shaders. Pixels that are background in both renders are
# therefore equal; a pixel covered by the mesh in only one render (an edge
# the GPU and the software rasterizer cover differently) counts as off and is
# also reported separately as a coverage mismatch.
#
#   Usage: bash test/script/compare_spirv_rv.sh [--build build-mlir] [--frames K]
#            [--tol N] [--max-bad PCT] [--names "mandelbrot julia mesh ..."]
#            [--keep DIR]

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$SCRIPT_DIR/frame_tests.sh"
B="$ROOT/build-mlir"; K=4; TOL=1; MAXBAD=0.05; NAMES="${FRAME_SPIRV_TESTS[*]}"; KEEP=""
while [ $# -gt 0 ]; do
    case "$1" in
        --build) B="$2"; shift 2 ;;
        --frames) K="$2"; shift 2 ;;
        --tol) TOL="$2"; shift 2 ;;
        --max-bad) MAXBAD="$2"; shift 2 ;;
        --names) NAMES="$2"; shift 2 ;;
        --keep) KEEP="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$B" in /*) ;; *) B="$ROOT/$B" ;; esac
IRGEN="$B/spirv/irgen_spirv_mlir"
VKHOST="$B/spirv/spirv_vulkan_host"
VKMESH="$B/spirv/spirv_vulkan_mesh_host"
ANIM="$ROOT/test/shaders/animations"
QEMU="$(command -v qemu-riscv64-static || command -v qemu-riscv64 || true)"
SYSROOT=/usr/riscv64-linux-gnu
for t in "$IRGEN" "$VKHOST"; do [ -x "$t" ] || { echo "missing $t"; exit 1; }; done
[ -n "$QEMU" ] || { echo "qemu-riscv64 not found"; exit 1; }
command -v spirv-val >/dev/null || { echo "spirv-val not found"; exit 1; }

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin" "$TMP/run/result"
printf '#!/bin/sh\ncat > "$FAKE_FFMPEG_OUT"\n' > "$TMP/bin/ffmpeg"; chmod +x "$TMP/bin/ffmpeg"
[ -n "$KEEP" ] && mkdir -p "$KEEP"

GREEN="\033[0;32m"; RED="\033[0;31m"; YELLOW="\033[0;33m"; CYAN="\033[0;36m"; RST="\033[0m"

spv() {  # src out → 0 if compiled and valid
    "$IRGEN" "$2" < "$1" > "$TMP/log" 2>&1 || { grep -E "error|ERROR" "$TMP/log" | head -5 | sed "s/^/        /"; return 1; }
    spirv-val --target-env vulkan1.1 "$2" > "$TMP/log" 2>&1 || { head -5 "$TMP/log" | sed "s/^/        /"; return 1; }
}

capture_vk() {  # out host args...
    local out="$1"; shift
    ( cd "$TMP/run" && FAKE_FFMPEG_OUT="$out" PATH="$TMP/bin:$PATH" "$@" --video > /dev/null 2>&1 )
    [ -s "$out" ]
}

capture_rv() {  # out mode bin args...
    local out="$1" mode="$2" bin="$3"; shift 3
    ( cd "$(dirname "$bin")" && FAKE_FFMPEG_OUT="$out" PATH="$TMP/bin:$PATH" \
        "$QEMU" -L "$SYSROOT" "./$(basename "$bin")" "$@" --video --packet-mode "$mode" 2>/dev/null \
        | grep -m "$K" "] frame " > /dev/null )
    [ -s "$out" ]
}

# Compute tests: the hosts write PPM files (life: one per generation, blur:
# the final image). An `ffmpeg` that fails makes them keep the PPMs instead
# of encoding and deleting them. ppm_cat concatenates the pixel data of the
# given files (in order) into one raw RGB stream and writes "W H" to
# <out>.size, so the per-frame comparison below applies unchanged.
mkdir -p "$TMP/noenc"; printf '#!/bin/sh\nexit 1\n' > "$TMP/noenc/ffmpeg"; chmod +x "$TMP/noenc/ffmpeg"
ppm_cat() {  # out files...
    python3 - "$@" <<'EOF'
import sys
out = sys.argv[1]; size = None
with open(out, 'wb') as o:
    for p in sys.argv[2:]:
        d = open(p, 'rb').read(); i = 0; hdr = []
        while len(hdr) < 4:                      # P6, width, height, maxval
            while d[i:i+1].isspace(): i += 1
            j = i
            while not d[j:j+1].isspace(): j += 1
            hdr.append(d[i:j]); i = j
        i += 1
        w, h = int(hdr[1]), int(hdr[2])
        if size and size != (w, h): sys.exit(f"{p}: size {w}x{h} differs")
        size = (w, h); o.write(d[i:i + w * h * 3])
open(out + '.size', 'w').write(f"{size[0]} {size[1]}\n")
EOF
}

capture_compute_vk() {  # name out spv
    local d="$TMP/cvk"; rm -rf "$d"; mkdir -p "$d/result"
    case "$1" in
        life) ( cd "$d" && PATH="$TMP/noenc:$PATH" "$B/spirv/${FRAME_SPIRV_COMPUTE[life]}" "$3" 1000 256 --video > /dev/null 2>&1 )
              ls "$d"/result/life_gpu_*.ppm > /dev/null 2>&1 && ppm_cat "$2" "$d"/result/life_gpu_*.ppm ;;
        blur) ( cd "$d" && PATH="$TMP/noenc:$PATH" "$B/spirv/${FRAME_SPIRV_COMPUTE[blur]}" "$3" blur 1 --video > /dev/null 2>&1 )
              [ -f "$d/result/blur_gpu.ppm" ] && ppm_cat "$2" "$d/result/blur_gpu.ppm" ;;
        *) return 1 ;;
    esac
}

capture_compute_rv() {  # name out   (grid size, generations, image size are the hosts' defaults)
    local d="$TMP/crv"; rm -rf "$d"; mkdir -p "$d/result"
    ( cd "$d" && PATH="$TMP/noenc:$PATH" "$QEMU" -L "$SYSROOT" "$B/riscv/$1.rv" --video > /dev/null 2>&1 )
    case "$1" in
        life) ls "$d"/result/life_cpu_*.ppm > /dev/null 2>&1 && ppm_cat "$2" "$d"/result/life_cpu_*.ppm ;;
        blur) [ -f "$d/result/blur_cpu.ppm" ] && ppm_cat "$2" "$d/result/blur_cpu.ppm" ;;
        *) return 1 ;;
    esac
}

# Per-frame comparison of two raw RGB streams (frame_compare.py documents
# the output lines and the criterion).
compare() {  # raw a, raw b, tol, max-bad%, W, H, bgA, bgB
    python3 "$SCRIPT_DIR/frame_compare.py" "$@"
}

# Run compare and print its per-frame table; leaves the summary fields in
# CMP_* variables.
report() {  # raw a, raw b, indent, W, H, bgA, bgB
    local out; out="$(compare "$1" "$2" "$TOL" "$MAXBAD" "$4" "$5" "$6" "$7")"
    grep '^F ' <<<"$out" | while read -r _ f off pct w cov; do
        if [ "$6" = - ]; then
            printf '%s frame %3d: %6d px off (%s %%), max delta %s\n' "$3" "$f" "$off" "$pct" "$w"
        else
            printf '%s frame %3d: %6d px off (%s %%), max delta %s, coverage mismatch %s px\n' "$3" "$f" "$off" "$pct" "$w" "$cov"
        fi
    done
    read -r _ CMP_RES CMP_N CMP_FAILING CMP_MAXPCT CMP_MAXF CMP_WORST CMP_TOTAL CMP_COV < <(grep '^S ' <<<"$out")
}

echo -e "\n${CYAN}SPIR-V (LavaPipe) vs RISC-V (QEMU), MLIR path, $K frames (compute tests: their hosts' own output), tolerance $TOL LSB, max $MAXBAD % off per frame${RST}"
pass=0; fail=0; exc=0
for n in $NAMES; do
    # Per-test setup: shaders, hosts, frame size, backgrounds.
    kind=graphics
    if [ -n "${FRAME_SPIRV_COMPUTE[$n]:-}" ]; then
        kind=compute; cs="$ANIM/${n}_cs.src"; BGA=-; BGB=-
        read -r vkname _ <<<"${FRAME_SPIRV_COMPUTE[$n]}"
        vkhost=("$B/spirv/$vkname")
        need=("$cs" "${vkhost[0]}")
    elif [ -n "${FRAME_SPIRV_MESH[$n]:-}" ]; then
        IFS='|' read -r mfs mspec <<<"${FRAME_SPIRV_MESH[$n]}"
        [ -e "$ROOT/$mspec" ] && mspec="$ROOT/$mspec"
        vs="$ANIM/mesh_vs.src"; fs="$ROOT/$mfs"; W=768; H=768; BGA="13,15,20"; BGB="0,0,0"
        vkhost=("$VKMESH"); vkargs=("$n" "$K" "$mspec"); rvargs=("$n" "$K" "$mspec")
        need=("$vs" "$fs" "$VKMESH")
    else
        vs="$ROOT/test/shaders/pipeline/scene_vs.src"; fs="$ANIM/${n}_fs.src"; W=512; H=512; BGA=-; BGB=-
        [ -n "${FRAME_SPIRV_SOURCES[$n]:-}" ] && fs="$ROOT/${FRAME_SPIRV_SOURCES[$n]}"
        vkhost=("$VKHOST"); vkargs=("$n" "$K" 512 512); rvargs=()
        if [ -n "${FRAME_SPIRV_VS[$n]:-}" ]; then
            IFS='|' read -r ovs nverts <<<"${FRAME_SPIRV_VS[$n]}"
            vs="$ROOT/$ovs"; vkargs+=("$nverts")
        fi
        need=("$vs" "$fs")
    fi
    missing=""
    for f in "${need[@]}" "$B/riscv/$n.rv"; do [ -e "$f" ] || missing="$missing $f"; done
    if [ -n "$missing" ]; then
        echo -e "  ${RED}FAIL${RST}  $n: missing:$missing"; fail=$((fail+1)); continue
    fi
    if [ "$kind" = compute ]; then
        if ! spv "$cs" "$TMP/c.spv"; then
            echo -e "  ${RED}FAIL${RST}  $n: SPIR-V compile/validate"; fail=$((fail+1)); continue
        fi
        if ! capture_compute_vk "$n" "$TMP/vk.raw" "$TMP/c.spv"; then
            echo -e "  ${RED}FAIL${RST}  $n: no Vulkan output"; fail=$((fail+1)); continue
        fi
        if ! capture_compute_rv "$n" "$TMP/rv.raw"; then
            echo -e "  ${RED}FAIL${RST}  $n: no RISC-V output"; fail=$((fail+1)); continue
        fi
        read -r W H < "$TMP/vk.raw.size"
        if [ "$(cat "$TMP/rv.raw.size")" != "$W $H" ]; then
            echo -e "  ${RED}FAIL${RST}  $n: output size differs ($W x $H vs $(cat "$TMP/rv.raw.size"))"; fail=$((fail+1)); continue
        fi
    else
        if ! spv "$vs" "$TMP/v.spv" || ! spv "$fs" "$TMP/f.spv"; then
            echo -e "  ${RED}FAIL${RST}  $n: SPIR-V compile/validate"; fail=$((fail+1)); continue
        fi
        if ! capture_vk "$TMP/vk.raw" "${vkhost[@]}" "$TMP/v.spv" "$TMP/f.spv" "${vkargs[@]}"; then
            echo -e "  ${RED}FAIL${RST}  $n: no Vulkan frames"; fail=$((fail+1)); continue
        fi
    fi
    # Graphics tests are compared once per RISC-V mode (FRAME_SPIRV_RV_MODES,
    # default scalar); each mode is its own result. Compute tests have none.
    if [ "$kind" = compute ]; then modes=(-); else read -r -a modes <<<"${FRAME_SPIRV_RV_MODES[$n]:-scalar}"; fi
    for mode in "${modes[@]}"; do
        label="$n"; [ "${#modes[@]}" -gt 1 ] && label="$n ($mode)"
        if [ "$mode" != - ] && ! capture_rv "$TMP/rv.raw" "$mode" "$B/riscv/$n.rv" "${rvargs[@]}"; then
            echo -e "  ${RED}FAIL${RST}  $label: no RISC-V frames"; fail=$((fail+1)); continue
        fi
        [ -n "$KEEP" ] && cp "$TMP/vk.raw" "$KEEP/$n.vk.raw" && cp "$TMP/rv.raw" "$KEEP/$n.${mode/-/rv}.raw"
        echo "  $label:"
        report "$TMP/vk.raw" "$TMP/rv.raw" "     " "$W" "$H" "$BGA" "$BGB"
        msg="$CMP_N frames, $CMP_FAILING over $MAXBAD %; worst frame $CMP_MAXF ($CMP_MAXPCT %), max delta $CMP_WORST, $CMP_TOTAL px off in total"
        [ "$BGA" != - ] && msg="$msg ($CMP_COV of them coverage mismatches)"
        reason="${FRAME_SPIRV_EXCEPTIONS[$n]:-}"
        if [ "$CMP_RES" = pass ]; then
            echo -e "  ${GREEN}PASS${RST}  $label: $msg"; pass=$((pass+1))
            [ -n "$reason" ] && echo -e "        ${YELLOW}note${RST}: listed as a known exception but meets the criterion — the exception may no longer be needed"
        elif [ -n "$reason" ]; then
            echo -e "  ${YELLOW}KNOWN-EXCEPTION${RST}  $label: $msg"; exc=$((exc+1))
            echo "        reason: $reason"
        else
            echo -e "  ${RED}FAIL${RST}  $label: $msg"; fail=$((fail+1))
        fi
    done
    rm -f "$TMP/vk.raw" "$TMP/rv.raw"
done
echo -e "\n SPIR-V vs RISC-V Frame Suite: ${GREEN}PASS${RST} $pass  ${RED}FAIL${RST} $fail  ${YELLOW}KNOWN-EXCEPTION${RST} $exc\n"
# Known exceptions are reported, not hidden, but do not fail the suite.
[ "$fail" -eq 0 ]
