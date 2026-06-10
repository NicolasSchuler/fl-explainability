# Federated Learning + XAI Experiments

This repository contains a Flower-based federated learning (FL) experimentation stack with integrated explainability (XAI), explainability metrics, and explainer aggregation/optimization workflows.

The project targets CIFAR-10 classification with an EfficientNetV2-S backbone and is designed for controlled simulation runs, not production serving.

## Repository Layout

- `fl_explainer/`: Main Python package.
- `results/`: Experiment outputs (`experiment-<run_id>/...`).
- `pyproject.toml`: Dependencies, tooling config, and default Flower config.
- `start_simulation.sh`: Helper script for GPU memory logging + `flwr run`.
- `docs/architecture.md`: Detailed architecture and workflow reference.

## Architecture At A Glance

Runtime stack (top to bottom):

1. `fl_explainer/run_simulation.py`
- CLI entrypoint for custom simulation engines.
- Loads `pyproject.toml`, merges CLI overrides, initializes logging/results.
- Selects backend: `process-pool` or `ray-task`.

2. `fl_explainer/simulation/`
- `process_pool.py`: Multiprocessing backend with shared-memory parameter transfer.
- `ray_task.py`: Ray-task backend using object store for parameter payloads.
- Both drive the same strategy/client interfaces round by round.

3. `fl_explainer/strategies/`
- `explainer.py`: FL strategies augmented with server-side global evaluation, explanation generation, metric scoring, optional DP clipping/noise.
- `explainer_optimize.py`: Same idea, but triggers explainer-weight optimization (via `optimization/optimizer.py`) late in training.
- `optimize.py`: Custom `FedXAI` aggregation strategy using class-distribution-aware weighting.
- `central.py`: Non-federated baseline strategy.

4. `fl_explainer/clients/`
- `explainer_client.py`: Main client implementation (fit/evaluate/get_parameters), local explanation/metric generation, optional client-side DP.
- `dummy_client.py`: Minimal no-op testing client.

5. `fl_explainer/xai/`, `fl_explainer/metrics/`, `fl_explainer/optimization/`
- XAI method implementations (Captum, SHAP, Grad-CAM, LIME, custom aggregate).
- Metric execution layer (Quantus, Captum metrics, custom IROF/IAUC/DAUC helpers).
- Explainer-weight optimization (CVXPY, GA/DE, PyMOO paths).

6. Shared utilities
- `task.py`: Dataset partitioning/loading, train/test loops, weight serialization helpers.
- `models.py`: EfficientNetV2-S model factory.
- `settings.py`: Default enabled explainers/metrics and metric kwargs.
- `common.py`: enums and explainer method dispatch.
- `constants.py`, `utils.py`, `exceptions.py`.

## Core Workflows

### 1) Custom Simulation (primary workflow)

Run:

```bash
python fl_explainer/run_simulation.py \
  fl_explainer.entrypoints.optimize_fn fl_explainer.entrypoints.optimize_fn \
  -b process-pool \
  --num-workers 6 \
  --run-id local-0 \
  --seed 12345 \
  --fl-algorithm FedAvg \
  --partitioner IID \
  -r 25
```

Flow:

1. CLI parses config and creates `results/experiment-<run_id>/`.
2. Backend creates Flower `Context` objects for server/clients.
3. Strategy configures fit for selected clients.
4. Clients train local model, optionally produce explanations + metric artifacts, return updates.
5. Strategy aggregates updates (possibly with DP and/or custom FedXAI weighting).
6. Server evaluates global model, optionally stores explanations + metrics.
7. Strategy configures client evaluation and aggregates eval metrics.
8. Repeat for all rounds.

### 2) Native Flower App Mode (`flwr run`)

- `fl_explainer/server_app.py` uses `strategies/explainer.py`.
- `fl_explainer/fn.py` exposes `client_app` and also sets `server_fn` alias used by custom simulator.
- For custom simulation, prefer explicit entrypoints:
  - `fl_explainer.entrypoints.baseline_fn`
  - `fl_explainer.entrypoints.optimize_fn`
- `start_simulation.sh` wraps `flwr run` and logs GPU memory.

### 3) Explainer Optimization Workflow

- `strategies/explainer_optimize.py` calls `MetricsOptimizer` (from `optimization/optimizer.py`) in late rounds.
- The optimizer computes per-class/per-metric explainer weights and tests custom weighted aggregation (`ExplainerMethods.CUSTOM_AGGREGATE`).
- Intermediate optimization artifacts are written as CSV/NPZ files in working/results paths.

## Main Output Artifacts

Each run writes to `results/experiment-<run_id>/`:

- `config.json`: Effective config snapshot.
- `logs/*.log`: Flower/runtime logs.
- `distribution.csv`, `train-distribution.png`: Partition distribution.
- `global.round.<r>.validation.npz`
- `local.client.<id>.round.<r>.validation.npz`
- Optional model checkpoints (`*.safetensors`) and explanation/metric dumps (`*.npz`, `*.pickle(.gz)`).

## Development Commands

```bash
uv sync
source .venv/bin/activate

ruff check --no-fix --select F,E9 fl_explainer
ruff format .
python -m compileall -q fl_explainer
```

The full dependency set targets Linux/CUDA environments. On macOS, `uv sync` can fail because `cupy-cuda12x` does not provide a compatible wheel.

Recommended smoke test after behavior changes:

```bash
python fl_explainer/run_simulation.py \
  fl_explainer.entrypoints.baseline_fn fl_explainer.entrypoints.baseline_fn \
  -b process-pool \
  --num-workers 2 \
  --seed 12345 \
  --run-id smoke-0 \
  --fl-algorithm FedAvg \
  --partitioner IID \
  -r 2
```

Generate explanation image sets from a trained global checkpoint:

```bash
fl-generate-explanations \
  --run-id smoke-0 \
  --round 2 \
  --seed 12345 \
  --images-ours 20 \
  --images-baseline-total 20 \
  --baseline-method CAPTUM_SALIENCY \
  --baseline-method PYTORCH_GRAD_CAM
```

Optional: build a CIFAR-10H-based allowlist of human-distinguishable image indices and use it during generation:

```bash
fl-build-easy-indices --annotations-path /path/to/cifar10h-annotations.csv --output-dir results/cifar10h-easy
fl-generate-explanations --run-id smoke-0 --round 2 --allowed-indices-json results/cifar10h-easy/easy_indices.json
```

## Where To Start For Changes

- New FL algorithm wiring: `strategies/explainer.py` and `strategies/explainer_optimize.py`.
- Client training/eval behavior: `clients/explainer_client.py` and `task.py`.
- Add/modify explainers: `common.py` enum mapping + `xai/methods.py`.
- Add/modify metrics: `common.py` enum + `metrics/metrics.py` (+ `settings.py` defaults).
- Backend/runtime behavior: `simulation/process_pool.py`, `simulation/ray_task.py`, `run_simulation.py`.

## Detailed Reference

See `docs/architecture.md` for a full module-by-module map, sequence-level workflows, and extension guidance.

For train+generate commands tailored to explanation optimization, see:

- `docs/runbook-explanation-optimization.md`

For reviewer-facing setup, artifact status, data notes, and the claim-to-artifact matrix, see the repository-level `../REPRODUCIBILITY.md`.
