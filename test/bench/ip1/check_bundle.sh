#!/usr/bin/env bash
# check_bundle.sh — local correctness of every IP1 variant in a bundle
# (build_bundle.py), before anything is timed on the board.
#
# Each variant's own .vert.spv/.frag.spv is rendered with the Vulkan host of
# a local tree (LavaPipe in WSL) and its own .rv under QEMU, in scalar and in
# packet mode, at the same size, frame count and vertex count; the frames
# are compared with the gate-5 criterion (frame_compare.py: per frame, at
# most --max-bad % of pixels more than --tol LSB off). The binaries checked
# are exactly the ones shipped. QEMU gets the bundle's VLEN (packet width x
# 32), so a width-8 board bundle runs here unchanged.
#
# On the board (riscv64) the same script runs from inside the bundle
# (build_bundle.py ships it with frame_compare.py): the .rv run natively and
# the Vulkan host is the bundle's own spirv_vulkan_host on the real GPU, so
# the GPU's own texture filtering is what gets compared.
#
#   Usage: bash test/bench/ip1/check_bundle.sh BUNDLE [--vk-build build-mlir |
#            --vk-host PATH] [--size WxH] [--frames K] [--tol N] [--max-bad PCT]
#            [--names "a b"] [--glsl] [--no-rv]
#   --glsl   also render the GLSL baseline (<name>.glsl.*.spv and
#            <name>.glslopt.*.spv) with the same Vulkan host and compare it
#            with the compiler's .spv on the same device, same criterion
#   --no-rv  skip the RISC-V runs (with --glsl: check only the baseline)
#   On the board:  cd bundle && bash check_bundle.sh . [--names ...]

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." 2>/dev/null && pwd)"   # the repo; unused inside a bundle
COMPARE="$SCRIPT_DIR/frame_compare.py"
[ -f "$COMPARE" ] || COMPARE="$ROOT/test/script/frame_compare.py"
BUNDLE="${1:?usage: check_bundle.sh BUNDLE [options]}"; shift
VKB="$ROOT/build-mlir"; VKHOST=""; SIZE=256x256; K=2; TOL=1; MAXBAD=0.05; NAMES=""; GLSL=0; RV=1
NATIVE=0; [ "$(uname -m)" = riscv64 ] && NATIVE=1
while [ $# -gt 0 ]; do
    case "$1" in
        --vk-build) VKB="$2"; shift 2 ;;
        --vk-host) VKHOST="$2"; shift 2 ;;
        --size) SIZE="$2"; shift 2 ;;
        --frames) K="$2"; shift 2 ;;
        --tol) TOL="$2"; shift 2 ;;
        --max-bad) MAXBAD="$2"; shift 2 ;;
        --names) NAMES="$2"; shift 2 ;;
        --glsl) GLSL=1; shift ;;
        --no-rv) RV=0; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$VKB" in /*) ;; *) VKB="$ROOT/$VKB" ;; esac
BUNDLE="$(cd "$BUNDLE" && pwd)"
if [ -z "$VKHOST" ]; then
    if [ "$NATIVE" = 1 ]; then VKHOST="$BUNDLE/spirv_vulkan_host"; else VKHOST="$VKB/spirv/spirv_vulkan_host"; fi
fi
[ -x "$VKHOST" ] || { echo "missing $VKHOST"; exit 1; }
VKHOST="$(cd "$(dirname "$VKHOST")" && pwd)/$(basename "$VKHOST")"   # the runs cd elsewhere
# Mesh variants (T1.5) use the mesh host next to the fragment host.
VKMESH="$(dirname "$VKHOST")/spirv_vulkan_mesh_host"
W="${SIZE%x*}"; H="${SIZE#*x}"
WIDTH="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['packet_width'])" "$BUNDLE/build_info.json")"
if [ "$NATIVE" = 1 ] || [ "$RV" = 0 ]; then
    RUNRV=(); WHERE="native RISC-V"; [ "$RV" = 0 ] && WHERE="no RISC-V"
else
    QEMU="$(command -v qemu-riscv64-static || command -v qemu-riscv64 || true)"
    [ -n "$QEMU" ] || { echo "qemu-riscv64 not found"; exit 1; }
    export QEMU_CPU="rv64,v=true,vlen=$((WIDTH * 32))"
    RUNRV=("$QEMU" -L /usr/riscv64-linux-gnu); WHERE="QEMU_CPU=$QEMU_CPU"
fi
[ -n "$NAMES" ] || NAMES="$(python3 -c "import json,sys; print(' '.join(v['name'] for v in json.load(open(sys.argv[1]))['variants']))" "$BUNDLE/manifest.json")"

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin" "$TMP/run/result"
printf '#!/bin/sh\ncat > "$FAKE_FFMPEG_OUT"\n' > "$TMP/bin/ffmpeg"; chmod +x "$TMP/bin/ffmpeg"
GREEN="\033[0;32m"; RED="\033[0;31m"; YELLOW="\033[0;33m"; CYAN="\033[0;36m"; RST="\033[0m"

echo -e "\n${CYAN}IP1 bundle check: $BUNDLE (packet width $WIDTH, $WHERE, Vulkan $VKHOST), ${W}x${H}, $K frames, tolerance $TOL LSB, max $MAXBAD % off per frame${RST}"
pass=0; fail=0; exc=0
for n in $NAMES; do
    d="$BUNDLE/variants/$n"
    verts="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['verts'])" "$d/params.json" 2>/dev/null)"
    texn="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('texture') or '')" "$d/params.json" 2>/dev/null)"
    tex=(); [ -n "$texn" ] && tex=(--texture "$texn")
    ssbon="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('ssbo') or '')" "$d/params.json" 2>/dev/null)"
    [ -n "$ssbon" ] && tex+=(--ssbo "$ssbon")
    # Known numerical exception (gen_variants.py EXCEPTIONS): same check; a
    # miss is KNOWN-EXCEPTION with its reason, not FAIL.
    reason="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('known_exception') or '')" "$d/params.json" 2>/dev/null)"
    # kind, mesh spec and background colours (mesh: hosts clear differently).
    read -r kind mesh bga bgb < <(python3 -c "
import json, sys
v = json.load(open(sys.argv[1]))
bg = v.get('bg') or ['-', '-']
print(v.get('kind', 'fragment'), v.get('mesh', '-'), bg[0], bg[1])" "$d/params.json")
    if [ "$kind" = mesh ]; then
        case "$mesh" in icosphere:*) ;; *) mesh="$BUNDLE/$mesh" ;; esac
        vkcmd=("$VKMESH" "$d/$n.vert.spv" "$d/$n.frag.spv" "$n" "$K" "$mesh" --size "${W}x${H}")
        rvcmd=("$d/$n.rv" "$n" "$K" "$mesh" --size "${W}x${H}")
        [ -x "$VKMESH" ] || { echo -e "  ${RED}FAIL${RST}  $n: missing $VKMESH"; fail=$((fail+1)); continue; }
    else
        vkcmd=("$VKHOST" "$d/$n.vert.spv" "$d/$n.frag.spv" "$n" "$K" "$W" "$H" "$verts" "${tex[@]}")
        rvcmd=("$d/$n.rv" --size "${W}x${H}" --frames "$K" --verts "$verts" "${tex[@]}")
        [ -n "$verts" ] || { echo -e "  ${RED}FAIL${RST}  $n: incomplete variant directory"; fail=$((fail+1)); continue; }
    fi
    if [ "$RV" = 1 ] && [ ! -x "$d/$n.rv" ]; then
        echo -e "  ${RED}FAIL${RST}  $n: incomplete variant directory"; fail=$((fail+1)); continue
    fi
    ( cd "$TMP/run" && FAKE_FFMPEG_OUT="$TMP/vk.raw" PATH="$TMP/bin:$PATH" \
        "${vkcmd[@]}" --video > "$TMP/vk.log" 2>&1 )
    if [ ! -s "$TMP/vk.raw" ]; then
        echo -e "  ${RED}FAIL${RST}  $n: no Vulkan frames"; tail -3 "$TMP/vk.log" | sed 's/^/        /'; fail=$((fail+1)); continue
    fi
    # GLSL baseline: same host, other .spv pair, compared with the compiler's
    # frames on the same device (mesh: both clear to the Vulkan colour).
    if [ "$GLSL" = 1 ]; then
        for g in glsl glslopt; do
            gcmd=("${vkcmd[@]}"); gcmd[1]="$d/$n.$g.vert.spv"; gcmd[2]="$d/$n.$g.frag.spv"
            ( cd "$TMP/run" && FAKE_FFMPEG_OUT="$TMP/gl.raw" PATH="$TMP/bin:$PATH" \
                "${gcmd[@]}" --video > "$TMP/gl.log" 2>&1 )
            if [ ! -s "$TMP/gl.raw" ]; then
                echo -e "  ${RED}FAIL${RST}  $n ($g): no frames"; tail -3 "$TMP/gl.log" | sed 's/^/        /'; fail=$((fail+1)); continue
            fi
            out="$(python3 "$COMPARE" "$TMP/vk.raw" "$TMP/gl.raw" "$TOL" "$MAXBAD" "$W" "$H" "$bga" "$bga")"
            read -r _ res nf failing maxpct maxf worst total _ < <(grep '^S ' <<<"$out")
            msg="$nf frames, $failing over $MAXBAD %; worst frame $maxf ($maxpct %), max delta $worst, $total px off  [vs the compiler's .spv]"
            if [ "$res" = pass ] && [ "$nf" -eq "$K" ]; then
                echo -e "  ${GREEN}PASS${RST}  $n ($g): $msg"; pass=$((pass+1))
            else
                echo -e "  ${RED}FAIL${RST}  $n ($g): $msg"; fail=$((fail+1))
            fi
            rm -f "$TMP/gl.raw"
        done
    fi
    rvmodes="scalar packet"; [ "$RV" = 0 ] && rvmodes=""
    for mode in $rvmodes; do
        ( cd "$TMP/run" && FAKE_FFMPEG_OUT="$TMP/rv.raw" PATH="$TMP/bin:$PATH" \
            "${RUNRV[@]}" "${rvcmd[@]}" --video --packet-mode "$mode" > "$TMP/rv.log" 2>&1 )
        if [ ! -s "$TMP/rv.raw" ]; then
            echo -e "  ${RED}FAIL${RST}  $n ($mode): no RISC-V frames"; tail -3 "$TMP/rv.log" | sed 's/^/        /'; fail=$((fail+1)); continue
        fi
        out="$(python3 "$COMPARE" "$TMP/vk.raw" "$TMP/rv.raw" "$TOL" "$MAXBAD" "$W" "$H" "$bga" "$bgb")"
        read -r _ res nf failing maxpct maxf worst total _ < <(grep '^S ' <<<"$out")
        stages="$(grep -m1 -o 'mode=.*' "$TMP/rv.log")"
        msg="$nf frames, $failing over $MAXBAD %; worst frame $maxf ($maxpct %), max delta $worst, $total px off  [$stages]"
        if [ "$res" = pass ] && [ "$nf" -eq "$K" ]; then
            echo -e "  ${GREEN}PASS${RST}  $n ($mode): $msg"; pass=$((pass+1))
            [ -n "$reason" ] && echo -e "        ${YELLOW}note${RST}: listed as a known exception but meets the criterion here"
        elif [ -n "$reason" ] && [ "$nf" -eq "$K" ]; then
            echo -e "  ${YELLOW}KNOWN-EXCEPTION${RST}  $n ($mode): $msg"; exc=$((exc+1))
            echo "        reason: $reason"
        else
            echo -e "  ${RED}FAIL${RST}  $n ($mode): $msg"; fail=$((fail+1))
        fi
        rm -f "$TMP/rv.raw"
    done
    rm -f "$TMP/vk.raw"
done
echo -e "\n IP1 bundle check: ${GREEN}PASS${RST} $pass  ${RED}FAIL${RST} $fail  ${YELLOW}KNOWN-EXCEPTION${RST} $exc\n"
# Known exceptions are reported, not hidden, but do not fail the check.
[ "$fail" -eq 0 ]
