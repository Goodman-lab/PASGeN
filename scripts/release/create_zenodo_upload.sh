#!/usr/bin/env bash
set -euo pipefail

fail() {
  echo "[error] $*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "required command missing: $1"
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARCHIVE_PATH="${ARCHIVE_PATH:-${REPO_ROOT}/pasgen_upload.zip}"
OVERWRITE="${OVERWRITE:-0}"
STAGING_ROOT="${STAGING_ROOT:-${REPO_ROOT}/.tmp/zenodo_upload_$(date +%Y%m%d_%H%M%S)}"
SOURCE_ARCHIVE="${SOURCE_ARCHIVE:-}"

need_cmd zip
need_cmd zipinfo
need_cmd rg
need_cmd python

cd "${REPO_ROOT}"

if [[ -e "${ARCHIVE_PATH}" && "${OVERWRITE}" != "1" ]]; then
  fail "archive already exists: ${ARCHIVE_PATH}; set OVERWRITE=1 to replace it"
fi

if [[ -e "${STAGING_ROOT}" ]]; then
  fail "staging path already exists: ${STAGING_ROOT}"
fi

mkdir -p "${STAGING_ROOT}/real/500_3500/mse_pearson"

MODEL_MAP=(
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

for entry in "${MODEL_MAP[@]}"; do
  IFS=":" read -r src_name public_name <<< "${entry}"
  [[ -d "${REPO_ROOT}/save/real/500_3500/mse_pearson/${src_name}" ]] \
    || fail "required model/prediction directory missing: save/real/500_3500/mse_pearson/${src_name}"
  [[ ! -e "${STAGING_ROOT}/real/500_3500/mse_pearson/${public_name}" ]] \
    || fail "duplicate public model name: ${public_name}"
done

for entry in "${MODEL_MAP[@]}"; do
  IFS=":" read -r src_name public_name <<< "${entry}"
  cp -a \
    "${REPO_ROOT}/save/real/500_3500/mse_pearson/${src_name}" \
    "${STAGING_ROOT}/real/500_3500/mse_pearson/${public_name}"
done

if [[ -n "${SOURCE_ARCHIVE}" && ! -f "${SOURCE_ARCHIVE}" ]]; then
  fail "SOURCE_ARCHIVE does not exist: ${SOURCE_ARCHIVE}"
fi

python - "${STAGING_ROOT}/real/500_3500/mse_pearson" "${SOURCE_ARCHIVE}" <<'PY'
import json
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
source_archive = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
model_map = {
    "mpnn_mpnn_e128_h256_s32_m4": "mpnn",
    "mpnn_mpnn_e128_h256_s32_m4_10_folds": "mpnn_10_folds",
    "painn_painn_e128_h256_s32_i6_fix20260403": "painn",
    "painn_painn_e128_h256_s32_i6_10_folds_fix20260403": "painn_10_folds",
    "consensus_painn_mpnn": "ensemble",
    "consensus_painn_mpnn_10_folds": "ensemble_10_folds",
    "chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_fixed_split_gpu_full_prepmask_only": "chemprop_ir",
    "chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_split_10_folds_gpu_full_prepmask_only": "chemprop_ir_10_folds",
    "original_pasgen_original_recipe_mpnn_pretrained_fixed_split_gpu_full": "original_pasgen",
    "original_pasgen_original_recipe_mpnn_pretrained_split_10_folds_gpu_full": "original_pasgen_10_folds",
}

supplemented = 0
if source_archive is not None:
    with zipfile.ZipFile(source_archive) as zf:
        for internal, public in model_map.items():
            prefix = f"real/500_3500/mse_pearson/{internal}/"
            dest_dir = root / public
            for name in zf.namelist():
                if not name.startswith(prefix):
                    continue
                rel = name[len(prefix):]
                if not rel or "/" in rel:
                    continue
                out = dest_dir / rel
                if out.exists():
                    continue
                out.write_bytes(zf.read(name))
                supplemented += 1

json_files = sorted(root.rglob("*.json"))
updated_predictions = 0
removed_manifests = 0
for path in json_files:
    if path.name == "baseline_manifest.json":
        path.unlink()
        removed_manifests += 1
        continue
    with path.open() as fh:
        payload = json.load(fh)
    if "y_pred" not in payload:
        continue
    if "x" not in payload:
        raise SystemExit(f"prediction JSON is missing x: {path}")
    try:
        nist_id = int(path.parent.name)
    except ValueError as exc:
        raise SystemExit(f"could not infer nist_id from prediction path: {path}") from exc
    sanitized = {"nist_id": payload.get("nist_id", nist_id), "x": payload["x"], "y_pred": payload["y_pred"]}
    with path.open("w") as fh:
        json.dump(sanitized, fh, separators=(",", ":"))
    updated_predictions += 1

missing_checkpoints = []
for public in ("mpnn", "mpnn_10_folds", "painn", "painn_10_folds"):
    if not list((root / public).glob("*.pt")):
        missing_checkpoints.append(public)
if missing_checkpoints:
    raise SystemExit(
        "missing trained model checkpoints for: "
        + ", ".join(missing_checkpoints)
        + ". Provide SOURCE_ARCHIVE pointing at the current Zenodo v1 zip if needed."
    )

if list(root.rglob("baseline_manifest.json")):
    raise SystemExit("baseline manifests were not removed from staging")

print(f"[info] Supplemented top-level files from source archive: {supplemented}")
print(f"[info] Sanitized prediction JSON files: {updated_predictions}")
print(f"[info] Removed baseline manifests: {removed_manifests}")
PY

if [[ -e "${ARCHIVE_PATH}" ]]; then
  rm "${ARCHIVE_PATH}"
fi

(
  cd "${STAGING_ROOT}"
  zip -qr "${ARCHIVE_PATH}" real
)

if zipinfo -1 "${ARCHIVE_PATH}" | rg -i 'readme|manifest|analysis/|dimenet|pretrain|pretrained|consensus_' >/dev/null; then
  zipinfo -1 "${ARCHIVE_PATH}" | rg -i 'readme|manifest|analysis/|dimenet|pretrain|pretrained|consensus_' >&2
  fail "archive contains excluded README, manifest, analysis, DimeNet, pretraining, or consensus paths"
fi

if command -v md5sum >/dev/null 2>&1; then
  md5sum "${ARCHIVE_PATH}"
elif command -v md5 >/dev/null 2>&1; then
  md5 -q "${ARCHIVE_PATH}"
else
  echo "[warn] md5sum/md5 not available; checksum not printed." >&2
fi

echo "[info] Wrote ${ARCHIVE_PATH}"
