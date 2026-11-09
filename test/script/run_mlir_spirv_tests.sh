#!/usr/bin/env bash
# run_mlir_spirv_tests.sh — SPIR-V lowering gate (MLIR_PLAN.md step 5, gates 1/2).
#
# Every shader source goes through irgen_spirv_mlir and the module must pass
# spirv-val in the Vulkan 1.1 environment the hosts use. The same sources
# also go through irgen_riscv_mlir (run_mlir_riscv_tests.sh), so together
# the two scripts check gate 1: one source, both backends.
#
# There are no exclusions: every source is a complete shader with an @entry
# (the frontend tests in compiler_tests got a small fragment entry that calls
# their shade() function, 2026-11-08), and a SPIR-V module needs one.
#
#   Usage: bash test/script/run_mlir_spirv_tests.sh [--no-build] [--keep DIR]

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/../.."
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
IRGEN="${IRGEN_SPIRV_MLIR:-$BUILD_DIR/spirv/irgen_spirv_mlir}"
SPIRV_VAL="${SPIRV_VAL:-spirv-val}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

GREEN="\033[0;32m"; RED="\033[0;31m"; CYAN="\033[0;36m"; RST="\033[0m"
NO_BUILD=0; KEEP=""
while [ $# -gt 0 ]; do
    case "$1" in
        --no-build) NO_BUILD=1; shift ;;
        --keep) KEEP="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
if [ "$NO_BUILD" -eq 0 ]; then
    cmake --build "$BUILD_DIR" --target irgen_spirv_mlir >/dev/null || { echo "build failed"; exit 1; }
fi
[ -x "$IRGEN" ] || { echo -e "${RED}no $IRGEN${RST}"; exit 1; }
command -v "$SPIRV_VAL" >/dev/null || { echo -e "${RED}$SPIRV_VAL not found${RST}"; exit 1; }
[ -n "$KEEP" ] && mkdir -p "$KEEP"

echo -e "\n${CYAN}shader → MLIR → SPIR-V over test/shaders (spirv-val, vulkan1.1)...${RST}"
pass=0; fail=0
for dir in animations compiler_tests pipeline codegen_checks packet_debug; do
    for src in "$ROOT"/test/shaders/$dir/*.src "$ROOT"/test/shaders/$dir/*.comp; do
        [ -f "$src" ] || continue
        name="$dir/$(basename "$src")"
        out="$TMP/$(basename "$src").spv"
        if ! "$IRGEN" "$out" < "$src" > "$TMP/log" 2>&1; then
            echo -e "  ${RED}FAIL${RST}  $name (irgen_spirv_mlir)"; grep -E "error|ERROR" "$TMP/log" | head -6 | sed "s/^/        /"; fail=$((fail+1)); continue
        fi
        if ! "$SPIRV_VAL" --target-env vulkan1.1 "$out" > "$TMP/log" 2>&1; then
            echo -e "  ${RED}FAIL${RST}  $name (spirv-val)"; head -5 "$TMP/log" | sed "s/^/        /"; fail=$((fail+1)); continue
        fi
        [ -n "$KEEP" ] && cp "$out" "$KEEP/"
        echo -e "  ${GREEN}PASS${RST}  $name"; pass=$((pass+1))
    done
done
echo -e "\n MLIR SPIR-V Suite: ${GREEN}PASS${RST} $pass  ${RED}FAIL${RST} $fail\n"
[ "$fail" -eq 0 ]
