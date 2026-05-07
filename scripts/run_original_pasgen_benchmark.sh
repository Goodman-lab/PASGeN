#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Expected python interpreter not found: ${PYTHON_BIN}" >&2
  echo "Create/activate the project virtualenv first (e.g. make setup)." >&2
  exit 1
fi

DEFAULT_ARGS=()
if [[ "${PASGEN_BASELINE_USE_CUDA:-1}" == "1" ]]; then
  DEFAULT_ARGS+=(--use-cuda --gpu "${PASGEN_GPU:-0}")
fi

"${PYTHON_BIN}" -m pasgen.baselines.original_pasgen.run_baseline "${DEFAULT_ARGS[@]}" "$@"
