#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANUSCRIPT_DIR="${REPO_ROOT}/manuscript"
BUILD_DIR="${MANUSCRIPT_DIR}/build"

mkdir -p "${BUILD_DIR}"
if compgen -G "${MANUSCRIPT_DIR}/*.bib" > /dev/null; then
  cp "${MANUSCRIPT_DIR}"/*.bib "${BUILD_DIR}/"
fi

run_pdflatex() {
  local tex_file="$1"
  (cd "${MANUSCRIPT_DIR}" && pdflatex -interaction=nonstopmode -output-directory="${BUILD_DIR}" "${tex_file}")
}

run_biber() {
  local base="$1"
  if command -v biber >/dev/null 2>&1; then
    (cd "${BUILD_DIR}" && biber "${base}")
  else
    echo "[warn] biber not found; bibliography may be out of date for ${base}." >&2
  fi
}

run_bibtex() {
  local base="$1"
  if command -v bibtex >/dev/null 2>&1; then
    (cd "${BUILD_DIR}" && bibtex "${base}")
  else
    echo "[warn] bibtex not found; bibliography may be out of date for ${base}." >&2
  fi
}

if command -v latexmk >/dev/null 2>&1 && latexmk -help 2>/dev/null | grep -q "use-biber"; then
  (cd "${MANUSCRIPT_DIR}" && latexmk -pdf -interaction=nonstopmode -use-biber -output-directory="${BUILD_DIR}" manuscript.tex)
  (cd "${MANUSCRIPT_DIR}" && latexmk -pdf -interaction=nonstopmode -output-directory="${BUILD_DIR}" supporting_info.tex)
else
  base="manuscript"
  run_pdflatex "${base}.tex"
  run_biber "${base}"
  run_pdflatex "${base}.tex"
  run_pdflatex "${base}.tex"

  base="supporting_info"
  run_pdflatex "${base}.tex"
  run_bibtex "${base}"
  run_pdflatex "${base}.tex"
  run_pdflatex "${base}.tex"
fi
