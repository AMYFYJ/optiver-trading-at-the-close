# Kaggle Runbook

## Training Kernel

- Kernel slug: `amyfang2024/optiver-train-baseline`
- Source folder: `kernels/optiver-train-baseline`
- Entry script: `notebooks/01_train_baseline.py`

The training kernel clones the GitHub repo at runtime and writes artifacts into `/kaggle/working/optiver-artifacts`.

## Artifact Dataset

After the training kernel completes successfully:

1. Download the kernel output:

   ```bash
   kaggle kernels output amyfang2024/optiver-train-baseline -p /tmp/optiver-train-kernel-output
   ```

2. Copy the generated artifacts into `datasets/optiver-artifacts/`.
3. Create or version the Kaggle dataset:

   ```bash
   kaggle datasets version -p datasets/optiver-artifacts -m "Baseline training artifacts"
   ```

If the dataset does not exist yet, use:

```bash
kaggle datasets create -p datasets/optiver-artifacts
```

## Inference Kernel

- Kernel slug: `amyfang2024/optiver-infer-submit`
- Source folder: `kernels/optiver-infer-submit`
- Entry script: `notebooks/02_infer_submit.py`

Before pushing the inference kernel, attach the `amyfang2024/optiver-artifacts` dataset and set `OPTIVER_BUNDLE_PATH` if the mounted path differs from the default.
