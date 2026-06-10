# Explanation Optimization Runbook

This runbook documents the command-first path for producing optimized explanation images from a trained global model checkpoint.

## 1. Train Or Locate A Checkpoint

Run a simulation that saves a global model, or provide `--checkpoint-path` directly to the generation command.

```bash
python fl_explainer/run_simulation.py \
  fl_explainer.entrypoints.optimize_fn fl_explainer.entrypoints.optimize_fn \
  -b process-pool \
  --num-workers 6 \
  --seed 12345 \
  --run-id journal-opt-0 \
  --fl-algorithm FedAvg \
  --partitioner IID \
  -r 25 \
  --overwrite-app-config '{"save-global-model": true}'
```

Expected checkpoint pattern:

```text
results/experiment-journal-opt-0/global.round.<round>.model.safetensors
```

## 2. Generate Optimized And Baseline Explanations

```bash
fl-generate-explanations \
  --run-id journal-opt-0 \
  --round 25 \
  --seed 12345 \
  --images-ours 20 \
  --images-baseline-total 20 \
  --baseline-method CAPTUM_SALIENCY \
  --baseline-method PYTORCH_GRAD_CAM \
  --save-heatmap-only
```

Outputs are written to:

```text
results/experiment-journal-opt-0/explanations/round-25/<timestamp>/
```

The `metadata/manifest.json` records the seed, sampled indices, selected baseline methods, output files, and optimized weights.

## 3. Optional CIFAR-10H Filtering

If using CIFAR-10H annotations to select human-distinguishable images:

```bash
fl-build-easy-indices \
  --annotations-path /path/to/cifar10h-annotations.csv \
  --output-dir results/cifar10h-easy

fl-generate-explanations \
  --run-id journal-opt-0 \
  --round 25 \
  --seed 12345 \
  --allowed-indices-json results/cifar10h-easy/easy_indices.json
```

## Reproducibility Notes

- Always pass `--seed`; it controls sample selection and optimizer seeding.
- Store the manifest with any figures used in the paper.
- Do not commit the generated `results/` tree unless a subset is explicitly promoted as a curated publication artifact.
