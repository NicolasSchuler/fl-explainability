# Federated Learning Explainability Replication Artifact

This repository contains the code for federated learning simulations with integrated explainability (XAI), prepared as a replication artifact for a journal publication. The Python package and experiment workflows live under `fl/`.

The project originated from the master's thesis "Integrating Explainability into Federated Learning: A Non-functional Requirement Perspective" and now focuses on command-first reproducibility for journal review.

## Repository Layout

- `fl/fl_explainer/`: Python package for FL simulation, XAI methods, metrics, and optimization.
- `fl/pyproject.toml`, `fl/uv.lock`: package metadata and locked dependency set.
- `fl/docs/`: architecture notes and runbooks for reviewer-facing workflows.
- `REPRODUCIBILITY.md`: clean setup, smoke run, output expectations, and current claim-to-artifact matrix.
- `CITATION.cff`: software citation metadata.

Raw outputs, checkpoints, downloaded data, logs, and local environments are intentionally ignored.

## Quick Setup

Use a Linux CUDA environment for full runs; the dependency set includes CUDA-oriented packages such as `cupy-cuda12x`.

```bash
git clone https://github.com/NicolasSchuler/fl-explainability.git
cd fl-explainability/fl
uv sync
source .venv/bin/activate
```

Lightweight checks that do not require datasets or GPUs:

```bash
ruff check --no-fix --select F,E9 fl_explainer
python -m compileall -q fl_explainer
```

## Smoke Run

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

Outputs are written to `fl/results/experiment-artifact-smoke/`.

## Reproduction And Data

Start with `REPRODUCIBILITY.md` for the reviewer runbook, current evidence level, and known limitations. Detailed package notes are in `fl/README.md`.

The historical thesis raw experiment data and notebooks are archived separately:

https://doi.org/10.7910/DVN/PNMARJ

Journal-specific tables, figures, checkpoints, and tolerances should be added to the claim-to-artifact matrix before final release.

## Citation

Use `CITATION.cff` for software citation metadata. Add the final journal article citation and DOI once available.

## License

Code is released under the MIT License. See `LICENSE` and `fl/LICENSE`.
