#!/usr/bin/env bash
# run_mlir_smoke.sh — MLIR build-integration gate (MLIR_PLAN.md step 1).
#
# Runs build/mlir_smoke, which emits one LLVM IR module through the MLIR
# to-llvm conversions and one SPIR-V binary through the spirv serializer, then
# proves both are well-formed with the external validators: llvm-as for the IR,
# spirv-val for the binary. Tool versions follow $LLVM_VER (default 22).
#
#   Usage: bash test/script/run_mlir_smoke.sh [--no-build]

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/../.."
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
SMOKE="${SMOKE:-$BUILD_DIR/mlir_smoke}"
LLVM_AS="${LLVM_AS:-llvm-as-${LLVM_VER:-22}}"
SPIRV_VAL="${SPIRV_VAL:-spirv-val}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

GREEN="\033[0;32m"; RED="\033[0;31m"; CYAN="\033[0;36m"; RST="\033[0m"
NO_BUILD=0
for arg in "$@"; do case "$arg" in --no-build) NO_BUILD=1 ;; esac; done

if [ "$NO_BUILD" -eq 0 ]; then
    cmake --build "$BUILD_DIR" --target mlir_smoke >/dev/null || { echo "build failed"; exit 1; }
fi
[ -x "$SMOKE" ] || { echo -e "${RED}no $SMOKE${RST}"; exit 1; }
command -v "$LLVM_AS" >/dev/null || { echo -e "${RED}$LLVM_AS not found${RST}"; exit 1; }

echo -e "\n${CYAN}MLIR build-integration smoke...${RST}"
fail=0
if "$SMOKE" "$TMP"; then
    echo -e "  ${GREEN}PASS${RST}  mlir_smoke emitted both artifacts"
else
    echo -e "  ${RED}FAIL${RST}  mlir_smoke exited non-zero"; fail=1
fi
if [ -f "$TMP/smoke.ll" ] && "$LLVM_AS" "$TMP/smoke.ll" -o /dev/null 2>"$TMP/as.err"; then
    echo -e "  ${GREEN}PASS${RST}  smoke.ll is valid LLVM IR ($LLVM_AS)"
else
    echo -e "  ${RED}FAIL${RST}  smoke.ll rejected by $LLVM_AS"; cat "$TMP/as.err" 2>/dev/null; fail=1
fi
if command -v "$SPIRV_VAL" >/dev/null; then
    if [ -f "$TMP/smoke.spv" ] && "$SPIRV_VAL" "$TMP/smoke.spv" 2>"$TMP/val.err"; then
        echo -e "  ${GREEN}PASS${RST}  smoke.spv passes spirv-val"
    else
        echo -e "  ${RED}FAIL${RST}  smoke.spv rejected by spirv-val"; cat "$TMP/val.err" 2>/dev/null; fail=1
    fi
else
    echo "  SKIP  spirv-val not installed"
fi

if [ "$fail" -eq 0 ]; then echo -e "\n MLIR Smoke: ${GREEN}PASS${RST}\n"; else echo -e "\n MLIR Smoke: ${RED}FAIL${RST}\n"; fi
exit "$fail"
