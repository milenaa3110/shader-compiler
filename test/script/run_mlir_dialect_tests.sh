#!/usr/bin/env bash
# run_mlir_dialect_tests.sh — `shader` dialect regression runner.
#
# Two kinds of files under test/mlir/:
#   *.mlir with CHECK lines      shader-opt parses + verifies + re-prints the
#                                 file and FileCheck matches the output; a
#                                 second pass re-parses the printed form
#                                 (round-trip stability).
#   invalid*.mlir                 shader-opt --verify-diagnostics
#                                 --split-input-file; every expected-error
#                                 must fire, every unexpected one fails.
#
# A CHECK file whose first line is `// OPT-ARGS: <args>` is run with those
# shader-opt arguments (a pass pipeline, --split-input-file) in both runs, so
# its round-trip step also requires the passes to be idempotent.
#
#   Usage: bash test/script/run_mlir_dialect_tests.sh [--no-build]

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/../.."
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
OPT="${SHADER_OPT:-$BUILD_DIR/shader-opt}"
FILECHECK="${FILECHECK:-FileCheck-${LLVM_VER:-22}}"
TEST_DIR="$ROOT/test/mlir"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

GREEN="\033[0;32m"; RED="\033[0;31m"; CYAN="\033[0;36m"; RST="\033[0m"
NO_BUILD=0
for arg in "$@"; do case "$arg" in --no-build) NO_BUILD=1 ;; esac; done

if [ "$NO_BUILD" -eq 0 ]; then
    cmake --build "$BUILD_DIR" --target shader-opt >/dev/null || { echo "build failed"; exit 1; }
fi
[ -x "$OPT" ] || { echo -e "${RED}no $OPT${RST}"; exit 1; }
command -v "$FILECHECK" >/dev/null || { echo -e "${RED}$FILECHECK not found${RST}"; exit 1; }

echo -e "\n${CYAN}shader dialect tests...${RST}"
pass=0; fail=0
for f in "$TEST_DIR"/*.mlir; do
    name="$(basename "$f" .mlir)"
    if [[ "$name" == invalid* ]]; then
        if "$OPT" --verify-diagnostics --split-input-file "$f" >/dev/null 2>"$TMP/$name.err"; then
            echo -e "  ${GREEN}PASS${RST}  $name (every expected-error fired)"; pass=$((pass+1))
        else
            echo -e "  ${RED}FAIL${RST}  $name"; sed "s/^/        /" "$TMP/$name.err"; fail=$((fail+1))
        fi
        continue
    fi
    args=()
    first="$(head -1 "$f")"
    [[ "$first" == "// OPT-ARGS: "* ]] && read -r -a args <<<"${first#// OPT-ARGS: }"
    if ! "$OPT" "${args[@]}" "$f" > "$TMP/$name.out" 2>"$TMP/$name.err"; then
        echo -e "  ${RED}FAIL${RST}  $name (shader-opt rejected the file)"; sed "s/^/        /" "$TMP/$name.err"; fail=$((fail+1)); continue
    fi
    if ! "$FILECHECK" "$f" < "$TMP/$name.out" 2>"$TMP/$name.fc"; then
        echo -e "  ${RED}FAIL${RST}  $name (FileCheck)"; sed "s/^/        /" "$TMP/$name.fc" | head -20; fail=$((fail+1)); continue
    fi
    if ! "$OPT" "${args[@]}" "$TMP/$name.out" > "$TMP/$name.out2" 2>"$TMP/$name.err2"; then
        echo -e "  ${RED}FAIL${RST}  $name (printed form does not re-parse)"; sed "s/^/        /" "$TMP/$name.err2"; fail=$((fail+1)); continue
    fi
    if ! cmp -s "$TMP/$name.out" "$TMP/$name.out2"; then
        echo -e "  ${RED}FAIL${RST}  $name (print → parse → print is not stable)"; diff "$TMP/$name.out" "$TMP/$name.out2" | head -10; fail=$((fail+1)); continue
    fi
    echo -e "  ${GREEN}PASS${RST}  $name (verify + FileCheck + round-trip)"; pass=$((pass+1))
done

echo -e "\n Shader Dialect Suite: ${GREEN}PASS${RST} $pass  ${RED}FAIL${RST} $fail\n"
[ "$fail" -eq 0 ]
