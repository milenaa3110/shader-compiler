#!/usr/bin/env bash
# run_mlir_riscv_tests.sh — RISC-V lowering gate (MLIR_PLAN.md step 4).
#
# Every accepted shader source goes through irgen_riscv_mlir; the resulting
# LLVM IR must be accepted by llvm-as (well-formed, verifier-clean) and must
# contain the entry symbol the runtime links against (vs_main / fs_main /
# cs_main) when the source declares an @entry. The numeric gates
# (matrix_numeric, sampler_numeric, ir_checks) are run separately with
# IRGEN=build/riscv/irgen_riscv_mlir.
#
#   Usage: bash test/script/run_mlir_riscv_tests.sh [--no-build] [--keep DIR]

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/../.."
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
IRGEN="${IRGEN_RISCV_MLIR:-$BUILD_DIR/riscv/irgen_riscv_mlir}"
LLVM_AS="${LLVM_AS:-llvm-as-${LLVM_VER:-22}}"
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
    cmake --build "$BUILD_DIR" --target irgen_riscv_mlir >/dev/null || { echo "build failed"; exit 1; }
fi
[ -x "$IRGEN" ] || { echo -e "${RED}no $IRGEN${RST}"; exit 1; }
command -v "$LLVM_AS" >/dev/null || { echo -e "${RED}$LLVM_AS not found${RST}"; exit 1; }
[ -n "$KEEP" ] && mkdir -p "$KEEP"

echo -e "\n${CYAN}shader → MLIR → LLVM IR (RISC-V) over test/shaders...${RST}"
pass=0; fail=0
for dir in animations compiler_tests pipeline codegen_checks packet_debug; do
    for src in "$ROOT"/test/shaders/$dir/*.src "$ROOT"/test/shaders/$dir/*.comp; do
        [ -f "$src" ] || continue
        name="$dir/$(basename "$src")"
        out="$TMP/$(basename "$src").ll"
        if ! "$IRGEN" "$out" < "$src" > "$TMP/log" 2>&1; then
            echo -e "  ${RED}FAIL${RST}  $name (irgen_riscv_mlir)"; grep -E "error|ERROR" "$TMP/log" | head -6 | sed "s/^/        /"; fail=$((fail+1)); continue
        fi
        if ! "$LLVM_AS" "$out" -o /dev/null 2>"$TMP/log"; then
            echo -e "  ${RED}FAIL${RST}  $name (llvm-as)"; head -5 "$TMP/log" | sed "s/^/        /"; fail=$((fail+1)); continue
        fi
        if grep -q "@entry" "$src" && ! grep -qE "^define .*@(vs|fs|cs)_main\(" "$out"; then
            echo -e "  ${RED}FAIL${RST}  $name (no stage entry symbol)"; fail=$((fail+1)); continue
        fi
        [ -n "$KEEP" ] && cp "$out" "$KEEP/"
        echo -e "  ${GREEN}PASS${RST}  $name"; pass=$((pass+1))
    done
done
echo -e "\n MLIR RISC-V Suite: ${GREEN}PASS${RST} $pass  ${RED}FAIL${RST} $fail\n"
[ "$fail" -eq 0 ]
