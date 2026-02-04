# Application of 2D and 3D IR prediction models to organic structure elucidation

## Setup

```bash
make setup
```

This uses `uv` to create `.venv` and install dependencies. If you prefer a manual setup:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Add the repo to your Python path when running modules directly:

```bash
export PYTHONPATH="$PWD/src"
```

Create a `.env` file in the root directory with the following variables:

```
PASGEN_DIR=
PASGEN_SOURCE_DIR=
CALCULATIONS_DIR=
PROCESSED_DATA_DIR=
```
`PASGEN_DIR` is the output/work directory (defaults to this repo). If you want
to read data + checkpoints from another PASGeN clone without writing into it,
set `PASGEN_SOURCE_DIR` to that path. `CALCULATIONS_DIR` points to raw NIST/xtb/DFT
assets, and `PROCESSED_DATA_DIR` points to the processed graph cache (defaults to
`data/processed` if unset).

Optional overrides for specific workflows:

```
CHEMPROP_CALC_DIR=
CHEMPROP_COMPOUND_CSV=
TEST_SET_CSV=
XTB_CALC_DIR=
DFT_CALC_DIR=
RAW_DATA_DIR=
ARTIFACTS_DIR=
ARTIFACT_MODE=
ZENODO_RECORD=
PRED_ZIP_URL=
CALC_TAR_URL=
PRED_ZIP_MD5=
CALC_TAR_MD5=
SKIP_ARTIFACT_DOWNLOAD=
SKIP_DOWNLOAD_VERIFY=
WITH_CALCS=
SKIP_CALC_MODELS=
PRED_BATCH_SIZE=
REF_MODEL_FOR_MASKS=
SKIP_EXISTING=
FIGURES_ONLY=
SKIP_PREDICTIONS=
SKIP_ANALYSIS=
SKIP_STATS=
```

## Repo layout

```
src/pasgen/          # core code
analysis/            # analysis outputs (generated)
manuscript/          # LaTeX sources + figures/tables
configs/             # pipeline configuration
scripts/             # workflow entry points
assets/              # static resources (embeddings)
data/sample/          # lightweight sample dataset
```

## Preprocessing

```bash
python -m pasgen.preprocess.convert_jdx_mol
```

## Manuscript reproduction

Run the full pipeline (predictions -> analysis -> figures/tables):

```bash
make paper
```

This invokes `scripts/run_manuscript_pipeline.sh` and then compiles the
manuscript into `manuscript/build/`.

## Reproduce from local artifacts

If you only have the local artifacts under `pasgen_data/` (predictions zip,
JDX spectra, and mol files), run the normal pipeline; it will detect artifacts
and bootstrap refined spectra + masks. If the archives are missing, it will
download them from the Zenodo record configured by `ZENODO_RECORD`
(defaults to 18471841). You need `pasgen_data/jdx/` and `pasgen_data/mol/`.
Metadata is tracked at `assets/metadata/metadata.csv` and will be copied into
`pasgen_data/metadata.csv` if missing.

```bash
make paper
```

This regenerates refined spectra, augments prediction JSONs with `y_true` and
`mask`, and re-runs the fixed-test analysis. Set `ARTIFACT_MODE=1` to force
artifact mode, and `SKIP_CALC_MODELS=1` to skip xTB/DFT baselines.

## Sample dataset

`data/sample` provides a tiny synthetic dataset with metadata, spectra JSONs,
precomputed graphs, and geometries. It is meant for smoke tests only and is not
sufficient for model training or paper reproduction. See
`data/sample/README.md` for details.
