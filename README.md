# Application of 2D and 3D IR prediction models to organic structure elucidation

## Setup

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

## Sample dataset

`data/sample` provides a tiny synthetic dataset with metadata, spectra JSONs,
precomputed graphs, and geometries. It is meant for smoke tests only and is not
sufficient for model training or paper reproduction. See
`data/sample/README.md` for details.
