#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

SOURCE_PASGEN_DIR="${PASGEN_SOURCE_DIR:-${SOURCE_PASGEN_DIR:-${PASGEN_DIR:-${REPO_ROOT}}}}"
OUTPUT_PASGEN_DIR="${REPO_ROOT}"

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

METADATA_PATH="${METADATA_PATH:-${SOURCE_PASGEN_DIR}/data/ir/nist/refined/metadata.csv}"
SPECTRA_DIR="${SPECTRA_DIR:-${SOURCE_PASGEN_DIR}/data/ir/nist/refined}"
FIXED_TEST_IDS="${FIXED_TEST_IDS:-${TEST_SET_CSV:-${SOURCE_PASGEN_DIR}/test_set.csv}}"

PRED_RANGE="500_3500"
LOSS_FUNCTION="mse_pearson"
PRED_BATCH_SIZE="${PRED_BATCH_SIZE:-4}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
FIGURES_ONLY="${FIGURES_ONLY:-0}"
SKIP_PREDICTIONS="${SKIP_PREDICTIONS:-0}"
SKIP_ANALYSIS="${SKIP_ANALYSIS:-0}"
SKIP_STATS="${SKIP_STATS:-0}"

if [[ "${FIGURES_ONLY}" == "1" ]]; then
  SKIP_PREDICTIONS=1
  SKIP_ANALYSIS=1
  SKIP_STATS=1
fi

export REF_MODEL_FOR_MASKS="${REF_MODEL_FOR_MASKS:-dimenet_pretrained_dimenet_e128_h256_s32_b6}"

MODELS_ALL=(
  consensus_dimenet_mpnn
  consensus_dimenet_mpnn_10_folds
  consensus_dimenet_mpnn_mmff
  consensus_dimenet_mmff_mpnn_10_folds
  dimenet_pretrained_dimenet_e128_h256_s32_b6
  dimenet_pretrained_dimenet_e128_h256_s32_b6_10_folds
  dimenet_pretrained_dimenet_e128_h256_s32_b6_mmff
  dimenet_pretrained_dimenet_e128_h256_s32_b6_mmff_10_folds
  mpnn_pretrained_mpnn_e128_h256_s32_m4
  mpnn_pretrained_mpnn_e128_h256_s32_m4_10_folds
  dimenet_dimenet_e128_h256_s32_b6
  dimenet_dimenet_e128_h256_s32_b6_10_folds
  mpnn_mpnn_e128_h256_s32_m4
  mpnn_mpnn_e128_h256_s32_m4_10_folds
  xtb_calc
  dft_calc
)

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
  "consensus_dimenet_mpnn:dimenet_pretrained_dimenet_e128_h256_s32_b6:mpnn_pretrained_mpnn_e128_h256_s32_m4"
  "consensus_dimenet_mpnn_mmff:dimenet_pretrained_dimenet_e128_h256_s32_b6_mmff:mpnn_pretrained_mpnn_e128_h256_s32_m4"
)

CONSENSUS_CV=(
  "consensus_dimenet_mpnn_10_folds:dimenet_pretrained_dimenet_e128_h256_s32_b6_10_folds:mpnn_pretrained_mpnn_e128_h256_s32_m4_10_folds"
  "consensus_dimenet_mmff_mpnn_10_folds:dimenet_pretrained_dimenet_e128_h256_s32_b6_mmff_10_folds:mpnn_pretrained_mpnn_e128_h256_s32_m4_10_folds"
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
    --out_dir analysis/pipeline/fixed_test_data

  python -m pasgen.analysis.run_analysis plots-fast -- \
    "${COMMON_ARGS[@]}" \
    --models "$(IFS=,; echo "${MODELS_CV[*]}")" \
    --out_dir analysis/pipeline/data

  rsync -a analysis/pipeline/data/ analysis/data/
fi

if [[ "${SKIP_STATS}" != "1" ]]; then
  python -m pasgen.analysis.run_analysis stats -- \
    --crossval-results analysis/pipeline/data \
    --fixed-results analysis/pipeline/fixed_test_data
fi

python -m pasgen.analysis.run_analysis plots-suite configs/plots_suite_example.json

python -m pasgen.analysis.pipeline.make_stratified_composite \
  --results_dir analysis/pipeline/data \
  --descriptors frac_sp3,frac_heavy_atoms_in_aliphatic_ring,balabanJ,hbd \
  --metric masked_cosine \
  --window 500_3500 \
  --pred_range 500_3500 \
  --descriptor_table analysis/top_bottom_mols/descriptor_table.csv \
  --models dimenet_pretrained_dimenet_e128_h256_s32_b6_10_folds,mpnn_pretrained_mpnn_e128_h256_s32_m4_10_folds \
  --bootstrap_iters 5000 \
  --bootstrap_ci 95 \
  --bootstrap_seed 0 \
  --k 1 \
  --output manuscript/figures/descriptor_stratified_panel.pdf \
  --dpi 300 \
  --figsize 8,6 \
  --ncols 2
