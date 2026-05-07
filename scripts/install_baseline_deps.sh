#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Expected python interpreter not found: ${PYTHON_BIN}" >&2
  echo "Create/activate the project virtualenv first (e.g. make setup)." >&2
  exit 1
fi

uv pip install --python "${PYTHON_BIN}" -e "${ROOT}/third_party/chemprop_ir"
uv pip install --python "${PYTHON_BIN}" cython ogb tensorboardX scikit-learn omegaconf hydra-core sacrebleu
