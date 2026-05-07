#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

CONFIG="${CONFIG:-configs/kanakala_clip_fixed.yaml}"
PASGEN_SOURCE_DIR="${PASGEN_SOURCE_DIR:-/scratch/jbr46/PASGeN}"
OVERWRITE="${OVERWRITE:-0}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
EPOCHS="${EPOCHS:-}"
FIXED_RESULTS_DIR="${FIXED_RESULTS_DIR:-save/baselines/kanakala_clip_fixed/results}"
NO_INTEGRATE="${NO_INTEGRATE:-1}"
CHECKPOINT="${CHECKPOINT:-}"
SEEDS="${SEEDS:-}"
MODEL_KEY_BASE="${MODEL_KEY_BASE:-kanakala_clip_fixed}"

PREP_ARGS=()
if [[ "${OVERWRITE}" == "1" ]]; then
  PREP_ARGS+=(--overwrite)
fi

if [[ "${SKIP_PREPARE}" != "1" ]]; then
  echo "[1/3] Preparing fixed-test raw pickles"
  python -m pasgen.baselines.kanakala_s2s.prepare_nist_fixed \
    --graph-dir "${PASGEN_SOURCE_DIR}/processed/3d/nist" \
    --refined-dir "${PASGEN_SOURCE_DIR}/data/ir/nist/refined" \
    --test-set-csv "${PASGEN_SOURCE_DIR}/test_set.csv" \
    --out-dir data/baselines/kanakala_clip_fixed \
    "${PREP_ARGS[@]}"
else
  echo "[1/3] Skipping prepare step (SKIP_PREPARE=1)"
fi

echo "[2/3] Training clip-only baseline"
if [[ -z "${SEEDS}" ]]; then
  TRAIN_ARGS=(--config "${CONFIG}")
  if [[ -n "${EPOCHS}" ]]; then
    TRAIN_ARGS+=(--epochs "${EPOCHS}")
  fi
  python -m pasgen.baselines.kanakala_s2s.train_clip "${TRAIN_ARGS[@]}"

  echo "[3/3] Exporting/integrating fixed-test retrieval rows"
  EXPORT_ARGS=(--config "${CONFIG}" --fixed-results-dir "${FIXED_RESULTS_DIR}")
  if [[ "${NO_INTEGRATE}" == "1" ]]; then
    EXPORT_ARGS+=(--no-integrate)
  fi
  if [[ -n "${CHECKPOINT}" ]]; then
    EXPORT_ARGS+=(--checkpoint "${CHECKPOINT}")
  fi
  python -m pasgen.baselines.kanakala_s2s.export_fixed_results "${EXPORT_ARGS[@]}"
else
  echo "[2/3] Multi-seed training (${SEEDS})"
  IFS=',' read -r -a SEED_LIST <<< "${SEEDS}"
  mkdir -p "${FIXED_RESULTS_DIR}"
  BENCH_FILES=()

  for seed in "${SEED_LIST[@]}"; do
    seed_trimmed="$(echo "${seed}" | xargs)"
    if [[ -z "${seed_trimmed}" ]]; then
      continue
    fi
    seed_ckpt_dir="save/baselines/kanakala_clip_fixed/seed_${seed_trimmed}"
    seed_results_dir="${FIXED_RESULTS_DIR}/seed_${seed_trimmed}"
    seed_model_key="${MODEL_KEY_BASE}_seed${seed_trimmed}"

    echo "[2/3][seed=${seed_trimmed}] Training"
    TRAIN_ARGS=(--config "${CONFIG}" --seed "${seed_trimmed}" --checkpoint-dir "${seed_ckpt_dir}")
    if [[ -n "${EPOCHS}" ]]; then
      TRAIN_ARGS+=(--epochs "${EPOCHS}")
    fi
    python -m pasgen.baselines.kanakala_s2s.train_clip "${TRAIN_ARGS[@]}"

    echo "[3/3][seed=${seed_trimmed}] Export"
    EXPORT_ARGS=(
      --config "${CONFIG}"
      --checkpoint "${seed_ckpt_dir}/best_retrieval.pt"
      --fixed-results-dir "${seed_results_dir}"
      --model-key "${seed_model_key}"
      --no-integrate
    )
    if [[ "${NO_INTEGRATE}" != "1" ]]; then
      echo "[warn] NO_INTEGRATE is forced in multi-seed mode to avoid row-collision."
    fi
    python -m pasgen.baselines.kanakala_s2s.export_fixed_results "${EXPORT_ARGS[@]}"
    BENCH_FILES+=("${seed_results_dir}/${seed_model_key}_benchmark_summary.csv")
  done

  python - "${FIXED_RESULTS_DIR}" "${BENCH_FILES[@]}" <<'PY'
import sys
from pathlib import Path
import pandas as pd

out_dir = Path(sys.argv[1])
files = [Path(x) for x in sys.argv[2:]]
if not files:
    raise SystemExit("No benchmark files were produced in multi-seed mode.")

rows = []
for path in files:
    if not path.exists():
        raise FileNotFoundError(f"Missing benchmark file: {path}")
    df = pd.read_csv(path)
    if len(df) != 1:
        raise ValueError(f"Expected one-row benchmark summary: {path}")
    row = df.iloc[0].to_dict()
    row["seed_file"] = str(path)
    rows.append(row)

seed_df = pd.DataFrame(rows)
seed_df.to_csv(out_dir / "multiseed_per_seed.csv", index=False)

metrics = ["top1", "top5", "top10", "mean_rank", "median_rank"]
agg = {
    "n_seeds": len(seed_df),
    "models": ",".join(seed_df["model"].astype(str).tolist()),
    "pred_range": str(seed_df["pred_range"].iloc[0]),
    "wavenumber_range": str(seed_df["wavenumber_range"].iloc[0]),
    "metric": str(seed_df["metric"].iloc[0]),
}
for m in metrics:
    vals = pd.to_numeric(seed_df[m], errors="raise")
    agg[f"{m}_mean"] = float(vals.mean())
    agg[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

pd.DataFrame([agg]).to_csv(out_dir / "multiseed_summary.csv", index=False)
print("Wrote multi-seed summaries:")
print(f"  {out_dir / 'multiseed_per_seed.csv'}")
print(f"  {out_dir / 'multiseed_summary.csv'}")
PY
fi

echo "Done"
