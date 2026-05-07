#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  export PATH="${REPO_ROOT}/.venv/bin:${PATH}"
fi

# Artifact-only bootstrap (predictions zip + raw NIST JDX + mols).
ARTIFACTS_DIR="${ARTIFACTS_DIR:-${REPO_ROOT}/pasgen_data}"
PRED_ZIP="${PRED_ZIP:-${ARTIFACTS_DIR}/pasgen_upload.zip}"
CALC_TAR="${CALC_TAR:-${ARTIFACTS_DIR}/xtb_dft_calcs.tar.gz}"
RAW_DATA_DIR="${RAW_DATA_DIR:-${ARTIFACTS_DIR}}"
CALC_DIR="${CALC_DIR:-${REPO_ROOT}/calc_data}"
MOL_SOURCE="${MOL_SOURCE:-${ARTIFACTS_DIR}/mol}"
METADATA_SRC="${METADATA_SRC:-${ARTIFACTS_DIR}/metadata.csv}"

ZENODO_RECORD="${ZENODO_RECORD:-20069940}"
ZENODO_BASE_URL="${ZENODO_BASE_URL:-https://zenodo.org/records/${ZENODO_RECORD}/files}"
PRED_ZIP_URL="${PRED_ZIP_URL:-${ZENODO_BASE_URL}/pasgen_upload.zip?download=1}"
CALC_TAR_URL="${CALC_TAR_URL:-${ZENODO_BASE_URL}/xtb_dft_calcs.tar.gz?download=1}"
PRED_ZIP_MD5="${PRED_ZIP_MD5:-3288ae77010b4a0068e6ffeaa59f61e7}"
CALC_TAR_MD5="${CALC_TAR_MD5:-de2d38cf266827c329a57412c5c1fbf2}"
SKIP_ARTIFACT_DOWNLOAD="${SKIP_ARTIFACT_DOWNLOAD:-0}"
SKIP_DOWNLOAD_VERIFY="${SKIP_DOWNLOAD_VERIFY:-0}"
WITH_CALCS="${WITH_CALCS:-auto}"

ARTIFACT_MODE="${ARTIFACT_MODE:-auto}"
if [[ "${ARTIFACT_MODE}" == "auto" ]]; then
  if [[ -f "${PRED_ZIP}" ]]; then
    ARTIFACT_MODE=1
  elif [[ -n "${PRED_ZIP_URL}" ]]; then
    ARTIFACT_MODE=1
  else
    ARTIFACT_MODE=0
  fi
fi

SOURCE_PASGEN_DIR="${PASGEN_SOURCE_DIR:-${SOURCE_PASGEN_DIR:-${PASGEN_DIR:-${REPO_ROOT}}}}"
OUTPUT_PASGEN_DIR="${REPO_ROOT}"

if [[ "${ARTIFACT_MODE}" == "1" ]]; then
  SOURCE_PASGEN_DIR="${REPO_ROOT}"
fi

export PASGEN_DIR="${OUTPUT_PASGEN_DIR}"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "${SOURCE_PASGEN_DIR}" != "${OUTPUT_PASGEN_DIR}" ]]; then
  echo "[info] Using source PASGeN directory: ${SOURCE_PASGEN_DIR}"
  echo "[info] Writing outputs under: ${OUTPUT_PASGEN_DIR}"
fi

if [[ ! -e "${REPO_ROOT}/data/ir" && -d "${SOURCE_PASGEN_DIR}/data/ir" ]]; then
  mkdir -p "${REPO_ROOT}/data"
  ln -s "${SOURCE_PASGEN_DIR}/data/ir" "${REPO_ROOT}/data/ir"
fi

if [[ -L "${REPO_ROOT}/save" ]]; then
  save_real="$(realpath -m "${REPO_ROOT}/save")"
  source_real="$(realpath -m "${SOURCE_PASGEN_DIR}")"
  if [[ "${save_real}" == "${source_real}" || "${save_real}" == "${source_real}"/* ]]; then
    echo "[warn] Removing save symlink to avoid writing into ${SOURCE_PASGEN_DIR}"
    rm "${REPO_ROOT}/save"
  fi
fi
mkdir -p "${REPO_ROOT}/save"

download_artifact() {
  local url="$1"
  local dest="$2"
  local label="$3"

  if [[ -z "${url}" ]]; then
    echo "[error] No download URL provided for ${label}." >&2
    return 1
  fi
  if [[ "${SKIP_ARTIFACT_DOWNLOAD}" == "1" ]]; then
    echo "[error] ${label} missing at ${dest} and SKIP_ARTIFACT_DOWNLOAD=1." >&2
    return 1
  fi

  mkdir -p "$(dirname "${dest}")"
  echo "[info] Downloading ${label} from ${url}"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 5 --retry-delay 5 -o "${dest}.tmp" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${dest}.tmp" "${url}"
  else
    echo "[error] Neither curl nor wget is available for downloads." >&2
    return 1
  fi
  mv "${dest}.tmp" "${dest}"
}

verify_md5() {
  local file="$1"
  local expected="$2"
  if [[ -z "${expected}" || "${SKIP_DOWNLOAD_VERIFY}" == "1" ]]; then
    return 0
  fi
  if command -v md5sum >/dev/null 2>&1; then
    local actual
    actual="$(md5sum "${file}" | awk '{print $1}')"
    if [[ "${actual}" != "${expected}" ]]; then
      echo "[error] MD5 mismatch for ${file}: expected ${expected}, got ${actual}" >&2
      return 1
    fi
  elif command -v md5 >/dev/null 2>&1; then
    local actual
    actual="$(md5 -q "${file}")"
    if [[ "${actual}" != "${expected}" ]]; then
      echo "[error] MD5 mismatch for ${file}: expected ${expected}, got ${actual}" >&2
      return 1
    fi
  else
    echo "[warn] md5sum/md5 not available; skipping checksum verification for ${file}."
  fi
}

create_archive_model_aliases() {
  local model_root="${REPO_ROOT}/save/real/500_3500/mse_pearson"
  [[ -d "${model_root}" ]] || return 0

  local entries=(
    "mpnn_mpnn_e128_h256_s32_m4:mpnn"
    "mpnn_mpnn_e128_h256_s32_m4_10_folds:mpnn_10_folds"
    "painn_painn_e128_h256_s32_i6_fix20260403:painn"
    "painn_painn_e128_h256_s32_i6_10_folds_fix20260403:painn_10_folds"
    "consensus_painn_mpnn:ensemble"
    "consensus_painn_mpnn_10_folds:ensemble_10_folds"
    "chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_fixed_split_gpu_full_prepmask_only:chemprop_ir"
    "chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_split_10_folds_gpu_full_prepmask_only:chemprop_ir_10_folds"
    "original_pasgen_original_recipe_mpnn_pretrained_fixed_split_gpu_full:original_pasgen"
    "original_pasgen_original_recipe_mpnn_pretrained_split_10_folds_gpu_full:original_pasgen_10_folds"
  )

  local entry internal public target
  for entry in "${entries[@]}"; do
    IFS=":" read -r internal public <<< "${entry}"
    [[ -d "${model_root}/${public}" ]] || continue
    target="${model_root}/${internal}"
    if [[ -e "${target}" || -L "${target}" ]]; then
      if [[ "$(realpath -m "${target}")" != "$(realpath -m "${model_root}/${public}")" ]]; then
        echo "[error] Existing model path conflicts with archive alias: ${target}" >&2
        exit 1
      fi
      continue
    fi
    echo "[info] Creating archive model alias: ${internal} -> ${public}"
    ln -s "${public}" "${target}"
  done
}

if [[ "${ARTIFACT_MODE}" == "1" ]]; then
  echo "[info] Artifact mode enabled: bootstrapping from ${ARTIFACTS_DIR}"

  export CALCULATIONS_DIR="${CALC_DIR}"
  export RAW_DATA_DIR="${RAW_DATA_DIR}"

  if [[ ! -f "${METADATA_SRC}" ]]; then
    if [[ -f "${REPO_ROOT}/assets/metadata/metadata.csv" ]]; then
      METADATA_SRC="${REPO_ROOT}/assets/metadata/metadata.csv"
    elif [[ -f "${REPO_ROOT}/metadata.csv" ]]; then
      METADATA_SRC="${REPO_ROOT}/metadata.csv"
    else
      echo "[error] metadata.csv not found (looked in ${ARTIFACTS_DIR} and assets/metadata)." >&2
      exit 1
    fi
  fi

  mkdir -p "${ARTIFACTS_DIR}"
  if [[ ! -f "${ARTIFACTS_DIR}/metadata.csv" ]]; then
    cp "${METADATA_SRC}" "${ARTIFACTS_DIR}/metadata.csv"
    METADATA_SRC="${ARTIFACTS_DIR}/metadata.csv"
  fi

  if [[ ! -s "${PRED_ZIP}" ]]; then
    download_artifact "${PRED_ZIP_URL}" "${PRED_ZIP}" "prediction archive"
    verify_md5 "${PRED_ZIP}" "${PRED_ZIP_MD5}"
  fi

  if [[ -s "${PRED_ZIP}" ]]; then
    need_extract=0
    if ! compgen -G "${REPO_ROOT}/save/real/*/*/*/preds_ir_spectrum_*" > /dev/null; then
      need_extract=1
    elif find "${REPO_ROOT}/save/real" -type f -name "*.json" -path "*/preds_ir_spectrum_normalized_pracht/*/*.json" -size -200c -print -quit 2>/dev/null | grep -q .; then
      echo "[warn] Found truncated prediction JSONs; will re-extract artifacts."
      need_extract=1
    fi

    if [[ "${need_extract}" == "1" ]]; then
      echo "[info] Extracting ${PRED_ZIP} -> ${REPO_ROOT}/save"
      unzip -q -o "${PRED_ZIP}" -d "${REPO_ROOT}/save"
    else
      echo "[info] Prediction artifacts already present; skipping extraction."
    fi
  else
    if ! compgen -G "${REPO_ROOT}/save/real/*/*/*/preds_ir_spectrum_*" > /dev/null; then
      echo "[error] Missing prediction artifacts: ${PRED_ZIP}" >&2
      exit 1
    fi
  fi

  refined_dir="${REPO_ROOT}/data/ir/nist/refined"
  if ! compgen -G "${refined_dir}/*.json" > /dev/null; then
    if [[ ! -d "${RAW_DATA_DIR}/jdx" ]]; then
      echo "[error] Missing JDX directory: ${RAW_DATA_DIR}/jdx" >&2
      exit 1
    fi
    if [[ ! -d "${MOL_SOURCE}" ]]; then
      echo "[error] Missing mol source directory: ${MOL_SOURCE}" >&2
      echo "        Set MOL_SOURCE to the extracted mols/ directory if different." >&2
      exit 1
    fi

    python - <<PY
import os
from pathlib import Path
import pandas as pd

calc_dir = Path("${CALC_DIR}").resolve()
calc_dir.mkdir(parents=True, exist_ok=True)
mols_dir = calc_dir / "mols"
mols_dir.mkdir(parents=True, exist_ok=True)

meta = pd.read_csv("${METADATA_SRC}")
if "ID" not in meta.columns or "CAS" not in meta.columns:
    raise SystemExit("metadata.csv must contain ID and CAS columns.")

out_csv = calc_dir / "mols_done.csv"
meta_out = meta[["ID", "CAS"]].copy()
meta_out.columns = ["id_number", "cas"]
meta_out.to_csv(out_csv, index=False)

mol_source = Path("${MOL_SOURCE}").resolve()
missing = 0
linked = 0
for _, row in meta_out.iterrows():
    mol_id = int(row["id_number"])
    cas = str(row["cas"])
    src = mol_source / f"{cas}.mol"
    dst = mols_dir / f"{mol_id}conf001.sdf"
    if dst.exists():
        continue
    if not src.exists():
        missing += 1
        continue
    try:
        os.symlink(src, dst)
    except Exception:
        from shutil import copyfile
        copyfile(src, dst)
    linked += 1
print(f"[info] mols_done.csv written: {out_csv}")
print(f"[info] mol symlinks/copied: {linked} (missing source mols: {missing})")
PY

    if ! python - <<'PY' 2>/dev/null; then
import jcamp
PY
      echo "[error] Missing Python package 'jcamp'. Install it before running." >&2
      exit 1
    fi

    echo "[info] Building refined spectra with built-in JDX parser"
    python -m pasgen.preprocess.convert_jdx_mol
  else
    echo "[info] Refined spectra already present; skipping JDX conversion."
  fi

  if [[ -d "${REPO_ROOT}/save/real/500_3500/mse_pearson" ]]; then
    echo "[info] Augmenting prediction JSONs with y_true + mask"
    if ! python "${REPO_ROOT}/scripts/augment_predictions_from_refined.py" \
      --pred-root "save/real/500_3500/mse_pearson" \
      --refined-dir "data/ir/nist/refined"; then
      echo "[warn] Augmentation failed; re-extracting prediction artifacts and retrying once."
      if [[ -s "${PRED_ZIP}" ]]; then
        unzip -q -o "${PRED_ZIP}" -d "${REPO_ROOT}/save"
      else
        echo "[error] Prediction archive missing: ${PRED_ZIP}" >&2
        exit 1
      fi
      python "${REPO_ROOT}/scripts/augment_predictions_from_refined.py" \
        --pred-root "save/real/500_3500/mse_pearson" \
        --refined-dir "data/ir/nist/refined"
    fi
    create_archive_model_aliases
  else
    echo "[error] Prediction root not found under save/real/500_3500/mse_pearson" >&2
    exit 1
  fi

  XTB_CALC_DIR="${XTB_CALC_DIR:-${REPO_ROOT}/data/ir/nist_xtb/calculated_lorentz}"
  DFT_CALC_DIR="${DFT_CALC_DIR:-${REPO_ROOT}/data/ir/nist_dft/calculated_dft}"
  export XTB_CALC_DIR DFT_CALC_DIR

  if [[ "${WITH_CALCS}" == "1" || "${WITH_CALCS}" == "auto" ]]; then
    if [[ ! -s "${CALC_TAR}" ]]; then
      download_artifact "${CALC_TAR_URL}" "${CALC_TAR}" "xTB/DFT calculations tarball"
      verify_md5 "${CALC_TAR}" "${CALC_TAR_MD5}"
    fi
  fi

  if [[ "${WITH_CALCS}" == "auto" ]]; then
    if [[ -f "${CALC_TAR}" ]] && { [[ ! -d "${XTB_CALC_DIR}" ]] || [[ ! -d "${DFT_CALC_DIR}" ]]; }; then
      WITH_CALCS=1
    else
      WITH_CALCS=0
    fi
  fi

  if [[ "${WITH_CALCS}" == "1" ]]; then
    if [[ ! -f "${CALC_TAR}" ]]; then
      echo "[error] Missing calculations tarball: ${CALC_TAR}" >&2
      exit 1
    fi
    CALC_EXTRACT_DIR="${CALC_EXTRACT_DIR:-${ARTIFACTS_DIR}/calculations}"
    mkdir -p "${CALC_EXTRACT_DIR}"
    echo "[info] Extracting ${CALC_TAR} -> ${CALC_EXTRACT_DIR}"
    tar -xf "${CALC_TAR}" -C "${CALC_EXTRACT_DIR}"

    if [[ -d "${CALC_EXTRACT_DIR}/xtb" ]]; then
      echo "[info] Preprocessing xTB calculations"
      python -m pasgen.calc_spectra_processing.calc_preprocess_nist \
        --calc_dir "${CALC_EXTRACT_DIR}/xtb" \
        --calc_type xtb \
        --metadata_csv "${REPO_ROOT}/data/ir/nist/refined/metadata.csv"
    else
      echo "[warn] No xtb/ directory found under ${CALC_EXTRACT_DIR}; skipping xTB preprocessing."
    fi

    if [[ -d "${CALC_EXTRACT_DIR}/dft" ]]; then
      echo "[info] Preprocessing DFT calculations"
      python -m pasgen.calc_spectra_processing.calc_preprocess_nist \
        --calc_dir "${CALC_EXTRACT_DIR}/dft" \
        --calc_type dft \
        --metadata_csv "${REPO_ROOT}/data/ir/nist/refined/metadata.csv" \
        --output_dir "${REPO_ROOT}/data/ir/nist_dft/calculated_dft"
    else
      echo "[warn] No dft/ directory found under ${CALC_EXTRACT_DIR}; skipping DFT preprocessing."
    fi
  fi
fi

METADATA_PATH="${METADATA_PATH:-${SOURCE_PASGEN_DIR}/data/ir/nist/refined/metadata.csv}"
SPECTRA_DIR="${SPECTRA_DIR:-${SOURCE_PASGEN_DIR}/data/ir/nist/refined}"
FIXED_TEST_IDS="${FIXED_TEST_IDS:-${TEST_SET_CSV:-${SOURCE_PASGEN_DIR}/test_set.csv}}"

XTB_CALC_DIR="${XTB_CALC_DIR:-${REPO_ROOT}/data/ir/nist_xtb/calculated_lorentz}"
DFT_CALC_DIR="${DFT_CALC_DIR:-${REPO_ROOT}/data/ir/nist_dft/calculated_dft}"
export XTB_CALC_DIR DFT_CALC_DIR

PRED_RANGE="500_3500"
LOSS_FUNCTION="mse_pearson"
PRED_BATCH_SIZE="${PRED_BATCH_SIZE:-4}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
FIGURES_ONLY="${FIGURES_ONLY:-0}"
SKIP_PREDICTIONS_DEFAULT=0
if [[ "${ARTIFACT_MODE}" == "1" ]]; then
  SKIP_PREDICTIONS_DEFAULT=1
fi
SKIP_PREDICTIONS="${SKIP_PREDICTIONS:-${SKIP_PREDICTIONS_DEFAULT}}"
SKIP_ANALYSIS="${SKIP_ANALYSIS:-0}"
SKIP_STATS="${SKIP_STATS:-0}"

if [[ "${FIGURES_ONLY}" == "1" ]]; then
  SKIP_PREDICTIONS=1
  SKIP_ANALYSIS=1
  SKIP_STATS=1
fi

SKIP_CALC_MODELS="${SKIP_CALC_MODELS:-0}"
if [[ "${SKIP_CALC_MODELS}" != "1" ]]; then
  if [[ ! -d "${XTB_CALC_DIR}" || ! -d "${DFT_CALC_DIR}" ]]; then
    echo "[error] Missing xTB/DFT calculated spectra." >&2
    echo "        Expected ${XTB_CALC_DIR} and ${DFT_CALC_DIR}." >&2
    echo "        Provide ${CALC_TAR} (artifact tarball) or set SKIP_CALC_MODELS=1 to continue without baselines." >&2
    exit 1
  fi
fi

export REF_MODEL_FOR_MASKS="${REF_MODEL_FOR_MASKS:-painn_painn_e128_h256_s32_i6_fix20260403}"

MODELS_ALL=(
  consensus_painn_mpnn
  consensus_painn_mpnn_10_folds
  mpnn_mpnn_e128_h256_s32_m4
  mpnn_mpnn_e128_h256_s32_m4_10_folds
  painn_painn_e128_h256_s32_i6_fix20260403
  painn_painn_e128_h256_s32_i6_10_folds_fix20260403
  chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_fixed_split_gpu_full_prepmask_only
  chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_split_10_folds_gpu_full_prepmask_only
  original_pasgen_original_recipe_mpnn_pretrained_fixed_split_gpu_full
  original_pasgen_original_recipe_mpnn_pretrained_split_10_folds_gpu_full
)

if [[ "${SKIP_CALC_MODELS}" != "1" ]]; then
  MODELS_ALL+=(xtb_calc dft_calc)
fi

MODELS_CV=()
MODELS_FIXED=()
for model in "${MODELS_ALL[@]}"; do
  if [[ "${model}" == *_10_folds ]]; then
    MODELS_CV+=("${model}")
  else
    MODELS_FIXED+=("${model}")
  fi
done

ALL_MODELS=("${MODELS_ALL[@]}")

if [[ "${SKIP_PREDICTIONS}" != "1" ]]; then
  for model in "${ALL_MODELS[@]}"; do
    if [[ "${model}" == "xtb_calc" || "${model}" == "dft_calc" ]]; then
      continue
    fi
    if [[ "${model}" == consensus_* ]]; then
      continue
    fi
    model_dir="${SOURCE_PASGEN_DIR}/save/real/${PRED_RANGE}/${LOSS_FUNCTION}/${model}"
    output_dir="${REPO_ROOT}/save/real/${PRED_RANGE}/${LOSS_FUNCTION}/${model}"
    output_real="$(realpath -m "${output_dir}")"
    source_real="$(realpath -m "${SOURCE_PASGEN_DIR}")"
    if [[ "${output_real}" == "${source_real}" || "${output_real}" == "${source_real}"/* ]]; then
      echo "[error] Refusing to write outputs into source PASGeN directory: ${output_real}" >&2
      exit 1
    fi
    if [[ ! -d "${model_dir}" ]]; then
      echo "[warn] Skipping ${model}: missing ${model_dir}" >&2
      continue
    fi
    if [[ ! -f "${model_dir}/config.json" ]]; then
      echo "[warn] Skipping ${model}: config.json not found in ${model_dir}" >&2
      continue
    fi
    if [[ "${SKIP_EXISTING}" == "1" ]] && compgen -G "${output_dir}/preds_ir_spectrum_*" > /dev/null; then
      echo "[info] Skipping ${model}: predictions already exist in ${output_dir}"
      continue
    fi
    if [[ "${SKIP_EXISTING}" == "1" ]] && compgen -G "${output_dir}/fold_*_preds_ir_spectrum_*" > /dev/null; then
      echo "[info] Skipping ${model}: fold predictions already exist in ${output_dir}"
      continue
    fi
    if [[ "${model}" == *_10_folds ]]; then
      echo "[info] Regenerating 10-fold predictions for ${model}"
      mkdir -p "${output_dir}"
      split_dir="${model_dir}"
      if ! compgen -G "${split_dir}/fold_*_smiles.json" > /dev/null; then
        candidate="${model_dir/_mmff/}"
        if [[ "${candidate}" != "${split_dir}" ]] && compgen -G "${candidate}/fold_*_smiles.json" > /dev/null; then
          echo "[info] Using fold splits from ${candidate} for ${model}"
          split_dir="${candidate}"
        else
          echo "[error] No fold_*_smiles.json files found for ${model}." >&2
          echo "[error] Checked: ${split_dir} ${candidate}" >&2
          exit 1
        fi
      fi
      python -m pasgen.prediction.regenerate_predictions \
        --save-dir "${model_dir}" \
        --output-dir "${output_dir}" \
        --metadata "${METADATA_PATH}" \
        --spectra-dir "${SPECTRA_DIR}" \
        --fold-split-dir "${split_dir}" \
        --num-folds 10 \
        --batch-size "${PRED_BATCH_SIZE}" \
        --output-mode fold \
        --overwrite
    else
      if [[ ! -f "${FIXED_TEST_IDS}" ]]; then
        echo "[warn] Fixed test set file not found at ${FIXED_TEST_IDS}; skipping ${model}" >&2
        continue
      fi
      echo "[info] Regenerating fixed-test predictions for ${model}"
      mkdir -p "${output_dir}"
      python -m pasgen.prediction.regenerate_predictions \
        --save-dir "${model_dir}" \
        --output-dir "${output_dir}" \
        --metadata "${METADATA_PATH}" \
        --spectra-dir "${SPECTRA_DIR}" \
        --fixed-test-ids "${FIXED_TEST_IDS}" \
        --batch-size "${PRED_BATCH_SIZE}" \
        --output-mode flat \
        --overwrite
    fi
  done
else
  echo "[info] Skipping prediction regeneration."
fi

CONSENSUS_FIXED=(
  "consensus_painn_mpnn:painn_painn_e128_h256_s32_i6_fix20260403:mpnn_mpnn_e128_h256_s32_m4"
)

CONSENSUS_CV=(
  "consensus_painn_mpnn_10_folds:painn_painn_e128_h256_s32_i6_10_folds_fix20260403:mpnn_mpnn_e128_h256_s32_m4_10_folds"
)

if [[ "${SKIP_PREDICTIONS}" != "1" ]]; then
  for entry in "${CONSENSUS_FIXED[@]}" "${CONSENSUS_CV[@]}"; do
    IFS=":" read -r consensus_model model_a model_b <<< "${entry}"
    src_a="${REPO_ROOT}/save/real/${PRED_RANGE}/${LOSS_FUNCTION}/${model_a}"
    src_b="${REPO_ROOT}/save/real/${PRED_RANGE}/${LOSS_FUNCTION}/${model_b}"
    out_dir="${REPO_ROOT}/save/real/${PRED_RANGE}/${LOSS_FUNCTION}/${consensus_model}"
    if [[ ! -d "${src_a}" || ! -d "${src_b}" ]]; then
      echo "[warn] Skipping ${consensus_model}: missing ${src_a} or ${src_b}" >&2
      continue
    fi
    if [[ "${SKIP_EXISTING}" == "1" ]] && compgen -G "${out_dir}/preds_ir_spectrum_*" > /dev/null; then
      echo "[info] Skipping ${consensus_model}: predictions already exist in ${out_dir}"
      continue
    fi
    if [[ "${SKIP_EXISTING}" == "1" ]] && compgen -G "${out_dir}/fold_*_preds_ir_spectrum_*" > /dev/null; then
      echo "[info] Skipping ${consensus_model}: fold predictions already exist in ${out_dir}"
      continue
    fi
    echo "[info] Building consensus predictions for ${consensus_model}"
    python -m pasgen.prediction.average_predictions \
      --model-dir-a "${src_a}" \
      --model-dir-b "${src_b}" \
      --output-dir "${out_dir}" \
      --overwrite
  done
fi

COMMON_ARGS=(
  --pred_range "${PRED_RANGE}"
  --windows 500_1800,1000_1800,500_1800_2500_3500,500_3500,1250_1600,500_1600
  --metrics cosine,sis
  --k_list 1,2,3,4,5,6,7,8,9,10
  --loss_function "${LOSS_FUNCTION}"
  --sis_sigma 10.0
  --sis_eps 1e-12
  --sis_mode local
)

if [[ "${SKIP_ANALYSIS}" != "1" ]]; then
  python -m pasgen.analysis.run_analysis plots-fast -- \
    "${COMMON_ARGS[@]}" \
    --models "$(IFS=,; echo "${MODELS_FIXED[*]}")" \
    --out_dir analysis/pipeline/fixed_test_data_painn_manuscript

  python -m pasgen.analysis.run_analysis plots-fast -- \
    "${COMMON_ARGS[@]}" \
    --models "$(IFS=,; echo "${MODELS_CV[*]}")" \
    --out_dir analysis/pipeline/data_painn_manuscript

  rsync -a analysis/pipeline/data_painn_manuscript/ analysis/data/
fi

if [[ "${SKIP_STATS}" != "1" ]]; then
  python -m pasgen.analysis.run_analysis stats -- \
    --crossval-results analysis/pipeline/data_painn_manuscript \
    --fixed-results analysis/pipeline/fixed_test_data_painn_manuscript \
    --output-root analysis/pipeline/results/stats_painn_manuscript
fi

python -m pasgen.analysis.run_analysis plots-suite configs/plots_suite_example.json

python -m pasgen.analysis.pipeline.make_stratified_composite \
  --results_dir analysis/pipeline/data_painn_manuscript \
  --descriptors frac_sp3,frac_heavy_atoms_in_aliphatic_ring,balabanJ,hbd \
  --metric masked_cosine \
  --window 500_3500 \
  --pred_range 500_3500 \
  --descriptor_table analysis/top_bottom_mols/descriptor_table.csv \
  --models painn_painn_e128_h256_s32_i6_10_folds_fix20260403,mpnn_mpnn_e128_h256_s32_m4_10_folds \
  --bootstrap_iters 5000 \
  --bootstrap_ci 95 \
  --bootstrap_seed 0 \
  --k 1 \
  --output manuscript/figures/descriptor_stratified_panel.pdf \
  --dpi 300 \
  --figsize 8,6 \
  --ncols 2
