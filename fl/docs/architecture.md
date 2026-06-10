# Architecture

The package is organized around a custom Flower simulation workflow with optional XAI generation, metric scoring, and explainer-weight optimization.

## Runtime Flow

1. `fl_explainer/run_simulation.py` parses CLI options, merges overrides into the Flower app config, sets `FL_SEED`, and creates `results/experiment-<run_id>/`.
2. `fl_explainer/simulation/` selects either the `process-pool` backend or the `ray-task` backend.
3. Server strategies in `fl_explainer/strategies/` configure client training and evaluation rounds.
4. `fl_explainer/clients/explainer_client.py` trains local models, optionally stores explanations, optionally computes XAI metrics, and returns model updates.
5. Strategies aggregate updates, evaluate the global model, and write validation outputs.
6. Optional optimization paths call `fl_explainer/optimization/optimizer.py` to compute per-class explainer weights.

## Main Modules

- `task.py`: CIFAR-10 loading, partitioning, transforms, training, testing, and weight serialization.
- `models.py`: EfficientNetV2-S model factory.
- `common.py`: enum definitions and explainer dispatch.
- `settings.py`: default enabled explainers, metrics, and metric kwargs.
- `xai/`: Captum, SHAP, Grad-CAM, LIME, and aggregate explanation implementations.
- `metrics/`: Quantus/Captum metric orchestration and custom IROF helpers.
- `entrypoints/`: explicit client/server functions for baseline and optimization workflows.

## Output Contract

Runs write under `results/experiment-<run_id>/`. The stable reviewer-facing files are `config.json`, logs, distribution summaries, validation `.npz` files, optional checkpoints, and optional explanation/metric artifacts. Raw result directories remain ignored by Git unless explicitly curated for publication.
