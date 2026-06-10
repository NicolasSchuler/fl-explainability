# Reproducibility Guide

This repository contains the code portion of the federated learning and XAI replication artifact. Large raw outputs are intentionally not tracked in Git; the historical thesis data archive is listed below, and journal-specific result tables should be mapped to exact commands before release.

## Environment

- Python: 3.12, matching `fl/.python-version`.
- Package manager: `uv`, using `fl/pyproject.toml` and `fl/uv.lock`.
- Platform: Linux with CUDA is the intended full-run environment. The dependency set includes `cupy-cuda12x`, which is not installable on macOS arm64.
- Data: CIFAR-10 is loaded through `flwr-datasets` as `uoft-cs/cifar10`. Optional CIFAR-10H annotations are user-supplied.

## Clean Setup

```bash
git clone https://github.com/NicolasSchuler/fl-explainability.git
cd fl-explainability/fl
uv sync
source .venv/bin/activate
```

Lightweight source checks:

```bash
ruff check --no-fix --select F,E9 fl_explainer
python -m compileall -q fl_explainer
```

## Fast Functional Smoke Run

This disables explanation storage and XAI metrics to keep the check focused on the simulation path:

```bash
python fl_explainer/run_simulation.py \
  fl_explainer.entrypoints.baseline_fn fl_explainer.entrypoints.baseline_fn \
  -b process-pool \
  --num-workers 2 \
  --seed 12345 \
  --run-id artifact-smoke \
  --fl-algorithm FedAvg \
  --partitioner IID \
  -r 2 \
  --overwrite-app-config '{"store-client-explanations": false, "store-global-explanations": false, "compute-xai-metrics": false}'
```

Expected outputs are written below `fl/results/experiment-artifact-smoke/`, including `config.json`, logs, distribution files, and validation `.npz` files.

## Explanation Artifact Workflow

After a run with saved global checkpoints, generate qualitative explanation outputs:

```bash
fl-generate-explanations \
  --run-id artifact-smoke \
  --round 2 \
  --seed 12345 \
  --images-ours 20 \
  --images-baseline-total 20 \
  --baseline-method CAPTUM_SALIENCY \
  --baseline-method PYTORCH_GRAD_CAM
```

The command writes overlays and a manifest under `fl/results/experiment-<run-id>/explanations/`.

## Data And Archived Outputs

The thesis-era raw experiment data and notebooks are archived externally:

https://doi.org/10.7910/DVN/PNMARJ

For the journal artifact, record any additional data, checkpoints, result tables, and figure-generation notebooks or scripts here before release. Include checksums or archive DOIs when available.

## Claim-To-Artifact Matrix

| Claim or artifact target | Entry point | Inputs | Expected outputs | Status |
| --- | --- | --- | --- | --- |
| FL simulation engine runs controlled CIFAR-10 experiments | `fl/fl_explainer/run_simulation.py` | `uoft-cs/cifar10`, `pyproject.toml`, seed, partitioner, FL algorithm | `fl/results/experiment-<run-id>/config.json`, logs, validation `.npz` | Statically inspected; smoke command documented |
| Explainer optimization produces weighted aggregate explanations | `fl-generate-explanations`, `MetricsOptimizer` | Trained global checkpoint, baseline explainer set, seed | overlays, heatmaps, `metadata/manifest.json`, optimizer weights | Statically inspected; runbook documented |
| Historical thesis figures and tables can be regenerated | External archive notebooks and raw results | Harvard Dataverse archive above | thesis figures/tables | Documented only in this repository |
| Journal publication tables and figures | To be defined before release | final paper configs, archived data/checkpoints | paper tables/figures with tolerances | Missing claim-to-command mapping |

## Known Limitations

- Full reproduction is compute-intensive and may require CUDA GPUs.
- The repository currently provides a command-first smoke path, but not yet a verified full paper rerun.
- Full Ruff modernization checks report legacy cleanup items; the lightweight `F,E9` check is the current non-mutating hygiene gate.
