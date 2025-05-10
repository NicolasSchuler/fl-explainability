# Source Code for the Federated Learning Simulation Engine

This repository contains the source code for the federated learning simulations for the master's thesis: Integrating Explainability into Federated Learning: A Non-functional Requirement Perspective.

## Setup

Clone this repository and then use the package manager https://github.com/astral-sh/uv for installing the project requirements:

`$ git clone git@gitlab.kit.edu:Nicolas.Schuler/fl.git`

`$ cd fl && uv venv .venv && source .ven/bin/activate && uv pip install -r pyproject.toml`

## Usage

```
Usage: run_simulation.py [OPTIONS] CLIENT_FN SERVER_FN [FEDERATION]

  This script runs a federated learning simulation

Options:
  -b, --backend [ray-task|process-pool]
                                  Select which simulation backend to be used
                                  [required]
  -n, --num-clients INTEGER       Number of clients participating in the
                                  federation
  -r, --fl-rounds INTEGER         Number of federated learning rounds
  --num-gpus-total FLOAT          Number of GPUs to be used for the *whole*
                                  simulation. If not specified all available
                                  are used. Only applicable for ray-task
  --num-cpus-total INTEGER        Number of CPUs to be used for the *whole*
                                  simulation. If not specified all available
                                  are used
  --num-workers INTEGER           Number of total workers used during the
                                  *whole* simulation. If not explicitly given,
                                  it will be calculated from the settings in
                                  the pyproject.toml or if not possible
                                  default to 1
  --num-threads INTEGER           Set number of threads for torch,
                                  OMP_NUM_THREADS, MKL_NUM_THREADS,
                                  OPENBLAS_NUM_THREADS
  --max-concurrency-training INTEGER
                                  Sets the number of maximum Clients calling
                                  concurrently train. Note: Only process-pool
                                  backend is currently supported for this
  --max-tasks-per-child INTEGER   Maximum number of calls a worker process can
                                  execute before it gets replaced by a fresh
                                  one. Applicable for ray-task and process
                                  pool backend. Set to a low number e.g., 1 if
                                  memory leakage is a problem. Defaults to 1
                                  for ray-task and infinity for process-pool
  --num-cpus-worker INTEGER       Number of CPUs each worker can utilize
  --num-gpus-worker FLOAT         Number of GPUs each worker can utilize. Only
                                  applicable for ray-task
  --max-memory-total INTEGER      Total maximum memory to be utilized. Only
                                  applicable for ray-task
  --max-memory-worker FLOAT       Specify maximum memory a worker uses (in
                                  GB). Only applicable for ray-task
  --overwrite-app-config TEXT     JSON formatted string that overwrites values
                                  in pyproject.toml [tool.flwr.app.config]
                                  section
  --overwrite-federation-config TEXT
                                  JSON formatted string that overwrites values
                                  in pyproject.toml [tool.flwr.federations.*]
                                  section
  --ray-address TEXT              Address for ray cluster
  --ray-dashboard                 Activate Ray Dashboard
  --ray-dashboard-port INTEGER    Ray Dashboard port
  --ray-dashboard-host TEXT       Ray Dashboard host
  --ray-namespace TEXT            Namespace for Ray Cluster that is going to
                                  be used
  --run-id TEXT                   ID for the current run. Defaults to
                                  generated UUID4  [required]
  --print-config BOOLEAN          Prints the parsed configuration at the
                                  beginning of the simulation
  --partitioner [IID|Dirichlet|Natural|Exponential|Square|Shard|Linear|Pathological|InnerDirichlet]
                                  Partitioner to be used for data partitioning
                                  [required]
  --fl-algorithm [FedAvg|FedProx|FedOpt|FedAvgM|FedMedian|FedTrimmedAvg|Krum|FedXAI]
                                  Choose FL algorithm that used for the
                                  simulation  [required]
  --dp [ClientSideAdaptiveClipping|ClientSideFixedClipping|ServerSideAdaptiveClipping|ServerSideFixedClipping]
                                  Activate Differential Privacy Mechanisms for
                                  the Simulation
  --help                          Show this message and exit.

```
## Examples
Run simulation for 25 rounds with 6 workers and the process-pool engine with the federated learning algorithm FedAvg and data partitioning schema IID.


> `$ python fl_explainer/run_simulation.py fl_explainer.fn fl_explainer.fn -b process-pool --num-workers 6 --run-id n-0 --fl-algorithm FedAvg --partitioner IID -r 25`

## Thesis Results Replication

The thesis results can be replicated by running the federated learning simulation as stated in the thesis documentation for each experiment. Because of the size of the results obtained, we packaged all data in a separate repository:

> https://doi.org/10.7910/DVN/PNMARJ

This separate repository also includes the Jupyter notebooks used for creating the figures in the final master's thesis.

The folder `/analysis` contains jupyter-notebooks for single experimental runs and `/fl/results` contains the raw experiment data, as well as Jupyter notebooks for experiments that evaluated multiple runs and the survey. 

Additionally, it contains the python-package versions for the virtual environment used, as well as the results for the survey.