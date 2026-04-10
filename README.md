# Optiver Trading at the Close

Codebase for a reproducible Kaggle workflow for the `optiver-trading-at-the-close` competition.

This repository is structured for a Kaggle-first workflow:

- training and inference run on Kaggle compute
- local code is used for versioning, notebook export, and experiment organization
- raw Kaggle competition files and trained model binaries stay out of Git

## Competition

- Kaggle URL: <https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview>
- Goal: predict US stocks closing movements from auction and order book data
- Submission format: `submission.csv` with columns `time_id`, `row_id`, `target`
- Inference mode: iterative `iter_test()` batches by `time_id`

## Repository Layout

```text
.
├── artifacts/metadata/   # lightweight run summaries and CV metadata
├── configs/              # feature flags, fold definitions, model params
├── docs/                 # notes, experiment logs, competition findings
├── notebooks/            # exported Kaggle notebooks or paired scripts
└── src/optiver_at_close/ # reusable Python code
```

## Planned Workflow

1. Build a baseline training notebook on Kaggle using time-aware CV.
2. Export reusable feature and inference logic into `src/`.
3. Freeze selected model artifacts to a Kaggle dataset.
4. Build an inference notebook that consumes Kaggle test batches and writes `submission.csv`.
5. Iterate on features, validation, post-processing, and ensembling.

## Kaggle Execution

The repo now includes two Kaggle-ready notebook entry scripts:

- [`notebooks/01_train_baseline.py`](notebooks/01_train_baseline.py)
- [`notebooks/02_infer_submit.py`](notebooks/02_infer_submit.py)

They are designed for a Kaggle-first workflow:

1. Clone or attach this repo inside a Kaggle notebook.
2. Run `01_train_baseline.py` against the competition dataset to create `baseline_bundle.joblib`.
3. Publish the output as a Kaggle dataset, for example `optiver-artifacts`.
4. Run `02_infer_submit.py` in a submission notebook with that artifact dataset attached.

Key shared modules:

- [`src/optiver_at_close/features.py`](src/optiver_at_close/features.py) for feature engineering
- [`src/optiver_at_close/training.py`](src/optiver_at_close/training.py) for time-aware CV and LightGBM training
- [`src/optiver_at_close/inference.py`](src/optiver_at_close/inference.py) for iterative online inference

## GitHub Remote

This machine does not currently have `gh` installed, so the GitHub repository needs to be created manually or attached later with:

```bash
git remote add origin <your-repo-url>
git push -u origin main
```
