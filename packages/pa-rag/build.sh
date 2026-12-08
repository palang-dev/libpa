#!/usr/bin/env bash
# Build zero-libc static binaries (pa-ragd + pa-search) with `pac build --backend fast`.
# Usage:
#   ./build.sh              # Build into ./build/
#   ./build.sh --install    # Build and symlink pa-search (and pa-ragd) into ~/.local/bin
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${DIR}/build"
INSTALL_DIR="${PA_INSTALL_DIR:-${HOME}/.local/bin}"
DO_INSTALL=0
for arg in "$@"; do
  if [[ "$arg" == "--install" ]]; then
    DO_INSTALL=1
  fi
done

mkdir -p "$OUT_DIR"

PAC_BIN="${PA_PAC:-}"
if [[ -z "$PAC_BIN" ]] && command -v pac >/dev/null 2>&1; then
  PAC_BIN="$(command -v pac)"
elif [[ -z "$PAC_BIN" && -x "${DIR}/../../../pa/.venv/bin/pac" ]]; then
  PAC_BIN="${DIR}/../../../pa/.venv/bin/pac"
fi

PAC_MINI="${PA_MINI_BIN:-}"
STDLIB="${PA_STDLIB:-${DIR}/../../../pa/pa_lang/stdlib}"
if [[ -z "$PAC_MINI" && -d "${HOME}/.cache/pa-lang" ]]; then
  PAC_MINI="$(ls -t "${HOME}/.cache/pa-lang"/pac_mini-* 2>/dev/null | head -n 1 || true)"
fi

compile_fast() {
  local src="$1"
  local out="$2"
  if [[ -n "$PAC_MINI" && -x "$PAC_MINI" && -d "$STDLIB" ]]; then
    "$PAC_MINI" --backend fast --stdlib "$STDLIB" "$src" -o "${out}.tmp"
  elif [[ -n "$PAC_BIN" && -x "$PAC_BIN" ]]; then
    "$PAC_BIN" build --backend fast "$src" -o "${out}.tmp"
  else
    echo "error: pac compiler not found (install pa-compiler or set PA_PAC)" >&2
    exit 1
  fi
  mv -f "${out}.tmp" "$out"
  chmod +x "$out"
}

compile_fast "${DIR}/pa/pa_ragd.pa" "${OUT_DIR}/pa-ragd"
compile_fast "${DIR}/pa/pa_search.pa" "${OUT_DIR}/pa-search"

if [[ "$DO_INSTALL" == "1" ]]; then
  mkdir -p "$INSTALL_DIR"
  ln -sf "${OUT_DIR}/pa-search" "${INSTALL_DIR}/pa-search"
  ln -sf "${OUT_DIR}/pa-ragd" "${INSTALL_DIR}/pa-ragd"
  echo "Installed symlinks into ${INSTALL_DIR}"
fi

ls -lh "${OUT_DIR}/pa-ragd" "${OUT_DIR}/pa-search"
