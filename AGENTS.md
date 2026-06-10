# Repository Guidelines

## Project Structure & Module Organization

This repository contains a Flower-based federated learning and explainability experiment stack. The active package lives in `fl/fl_explainer/`. Key areas are `clients/` for Flower clients, `strategies/` for FL aggregation behavior, `simulation/` for `process-pool` and `ray-task` backends, `xai/` for explanation methods, `metrics/` for scoring, and `optimization/` for explainer-weight search. Project metadata and tool config are in `fl/pyproject.toml`; `fl/uv.lock` pins the environment. Large generated outputs belong under `fl/results/` and are intentionally ignored.

## Build, Test, and Development Commands

Run commands from `fl/` unless noted.

- `uv sync && source .venv/bin/activate`: create and activate the local environment.
- `uv sync`: install runtime and development dependencies from `pyproject.toml` and `uv.lock`.
- `ruff check --no-fix --select F,E9 fl_explainer`: run the current non-mutating fatal lint gate.
- `ruff format .`: format Python files with double quotes, spaces, and 120-character line length.
- `python -m compileall -q fl_explainer`: run a lightweight syntax check that does not need datasets or GPUs.
- `python fl_explainer/run_simulation.py fl_explainer.entrypoints.baseline_fn fl_explainer.entrypoints.baseline_fn -b process-pool --num-workers 2 --seed 12345 --run-id smoke-0 --fl-algorithm FedAvg --partitioner IID -r 2`: minimal simulation smoke run.
- `./start_simulation.sh <run-id>`: run `flwr run` while logging GPU memory to `memory<run-id>.csv`.

## Coding Style & Naming Conventions

Use Python 3.12-compatible code. Follow existing module boundaries and keep experiment probes out of core modules unless they become durable workflows. Prefer descriptive snake_case for functions, variables, and module names; use PascalCase for classes and enums. Ruff is authoritative for formatting and lint fixes.

## Testing Guidelines

There is no committed unit-test suite yet. For behavior changes, run `ruff check --no-fix --select F,E9 fl_explainer`, `python -m compileall -q fl_explainer`, and at least one targeted smoke simulation. Use `fl/test.py` only as a CUDA availability and matrix-multiply smoke probe. Name new tests `test_<feature>.py` and place them in a conventional `tests/` tree.

## Commit & Pull Request Guidelines

History is mostly concise, imperative summaries such as `optimize`, `bugfix`, and occasional `feat: ...`. Prefer a short subject that states the user-visible or experiment-facing change. PRs should include the motivation, changed workflow or configuration, verification commands, and notes on generated artifacts. Do not commit large results, logs, datasets, virtual environments, or files ignored by `.gitignore`.

## Agent-Specific Instructions

When working through Codex shell tooling in this checkout, prefix shell commands with `rtk`, for example `rtk git status` or `rtk ruff check .`.
