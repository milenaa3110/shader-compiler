#!/usr/bin/env bash
# run_mlir_builder_tests.sh — AST → MLIR builder gate (MLIR_PLAN.md step 3).
#
# Every shader source the old code generator accepts must also build as a
# verified `shader`-dialect module: irgen_mlir must exit 0, and shader-opt
# must re-parse and verify what it printed (so the printed form is valid IR,
# not just an in-memory module that happened to verify). Sources that must be
# rejected (test/shaders/reject) are not part of this run.
#
#   Usage: bash test/script/run_mlir_builder_tests.sh [--no-build] [--keep DIR]

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/../.."
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
IRGEN="${IRGEN_MLIR:-$BUILD_DIR/irgen_mlir}"
OPT="${SHADER_OPT:-$BUILD_DIR/shader-opt}"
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
    cmake --build "$BUILD_DIR" --target irgen_mlir shader-opt >/dev/null || { echo "build failed"; exit 1; }
fi
[ -x "$IRGEN" ] || { echo -e "${RED}no $IRGEN${RST}"; exit 1; }
[ -x "$OPT" ] || { echo -e "${RED}no $OPT${RST}"; exit 1; }
[ -n "$KEEP" ] && mkdir -p "$KEEP"

echo -e "\n${CYAN}AST → MLIR builder over test/shaders...${RST}"
pass=0; fail=0
for dir in animations compiler_tests pipeline codegen_checks packet_debug; do
    for src in "$ROOT"/test/shaders/$dir/*.src "$ROOT"/test/shaders/$dir/*.comp; do
        [ -f "$src" ] || continue
        name="$dir/$(basename "$src")"
        out="$TMP/$(basename "$src").mlir"
        if ! "$IRGEN" "$out" < "$src" > "$TMP/log" 2>&1; then
            echo -e "  ${RED}FAIL${RST}  $name (builder)"; grep -E "error|ERROR" "$TMP/log" | head -5 | sed "s/^/        /"; fail=$((fail+1)); continue
        fi
        if ! "$OPT" "$out" > /dev/null 2>"$TMP/log"; then
            echo -e "  ${RED}FAIL${RST}  $name (printed module does not re-parse/verify)"; head -5 "$TMP/log" | sed "s/^/        /"; fail=$((fail+1)); continue
        fi
        [ -n "$KEEP" ] && cp "$out" "$KEEP/"
        echo -e "  ${GREEN}PASS${RST}  $name"; pass=$((pass+1))
    done
done

echo -e "\n MLIR Builder Suite: ${GREEN}PASS${RST} $pass  ${RED}FAIL${RST} $fail\n"
[ "$fail" -eq 0 ]
