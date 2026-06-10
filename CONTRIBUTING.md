# Contributing

This repository is being prepared as a replication artifact for a journal publication. Keep changes small, reviewable, and tied to either the experiment workflow, reproducibility documentation, or artifact hygiene.

## Development Setup

The Python package lives in `fl/`. Use Python 3.12 and `uv`:

```bash
cd fl
uv sync
source .venv/bin/activate
```

The full dependency set includes CUDA-oriented packages such as `cupy-cuda12x`; use a Linux CUDA environment for full simulation runs.

## Checks

Before opening a pull request, run the lightweight checks that do not require datasets or GPUs:

```bash
cd fl
ruff check --no-fix --select F,E9 fl_explainer
python -m compileall -q fl_explainer
```

For behavior changes, also run the smallest relevant simulation or explanation-generation command from `REPRODUCIBILITY.md`.

## Artifact Hygiene

Do not commit raw experiment outputs, logs, virtual environments, downloaded datasets, model checkpoints, or generated figures unless they are explicitly promoted to curated publication artifacts. Raw run outputs belong under `fl/results/`, which is ignored by default.

## Pull Requests

Include a short motivation, changed commands or configuration, verification performed, and any impact on paper-facing outputs. If a change affects reproducibility, update `REPRODUCIBILITY.md` or the relevant `fl/docs/` runbook in the same PR.
