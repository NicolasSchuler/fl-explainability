import copy
import importlib
import json
import os
import pprint
import secrets
import signal
import sys
import uuid
from datetime import datetime
from multiprocessing import active_children, cpu_count, set_start_method
from pathlib import Path

import click
import psutil
import torch
from click.core import ParameterSource
from flwr.common import configure

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


@click.command()
@click.option(
    "-b",
    "--backend",
    required=True,
    type=click.Choice(["ray-task", "process-pool"]),
    help="Select which simulation backend to be used",
)
@click.option("-n", "--num-clients", type=int, help="Number of clients participating in the federation")
@click.option("-r", "--fl-rounds", type=int, help="Number of federated learning rounds")
@click.option(
    "--num-gpus-total",
    type=float,
    help="Number of GPUs to be used for the *whole* simulation. If not specified all available are used. Only applicable for ray-task",
)
@click.option(
    "--num-cpus-total",
    type=int,
    help="Number of CPUs to be used for the *whole* simulation. If not specified all available are used",
)
@click.option(
    "--num-workers",
    type=int,
    help="Number of total workers used during the *whole* simulation. If not explicitly given, it will be calculated from the settings in the pyproject.toml or if not possible default to 1",
)
@click.option(
    "--num-threads",
    type=int,
    default=cpu_count(),
    help="Set number of threads for torch, OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS",
)
@click.option(
    "--max-concurrency-training",
    type=int,
    default=5,
    help="Sets the number of maximum Clients calling concurrently train. Note: Only process-pool backend is currently supported for this",
)
@click.option(
    "--max-tasks-per-child",
    type=int,
    default=None,
    help="Maximum number of calls a worker process can execute before it gets replaced by a fresh one. Applicable for ray-task and process pool backend. Set to a low number e.g., 1 if memory leakage is a problem. Defaults to 1 for ray-task and infinity for process-pool",
)
@click.option("--num-cpus-worker", type=int, help="Number of CPUs each worker can utilize")
@click.option(
    "--num-gpus-worker", type=float, help="Number of GPUs each worker can utilize. Only applicable for ray-task"
)
@click.option("--max-memory-total", type=int, help="Total maximum memory to be utilized. Only applicable for ray-task")
@click.option(
    "--max-memory-worker",
    type=float,
    default=4,
    help="Specify maximum memory a worker uses (in GB). Only applicable for ray-task",
)
@click.option(
    "--overwrite-app-config",
    type=str,
    help="JSON formatted string that overwrites values in pyproject.toml [tool.flwr.app.config] section",
)
@click.option(
    "--overwrite-federation-config",
    type=str,
    help="JSON formatted string that overwrites values in pyproject.toml [tool.flwr.federations.*] section",
)
@click.option("--ray-address", type=str, default="local", help="Address for ray cluster")
@click.option("--ray-dashboard", is_flag=True, type=bool, default=False, help="Activate Ray Dashboard")
@click.option("--ray-dashboard-port", type=int, default=8265, help="Ray Dashboard port")
@click.option("--ray-dashboard-host", type=str, default="127.0.0.1", help="Ray Dashboard host")
@click.option(
    "--ray-namespace", type=str, default="flwr-simulation", help="Namespace for Ray Cluster that is going to be used"
)
@click.option("--run-id", type=str, required=True, help="ID for the current run. Defaults to generated UUID4")
@click.option("--seed", type=int, required=False, help="Optional seed for statistical reproducibility")
@click.option(
    "--print-config",
    type=bool,
    default=False,
    help="Prints the parsed configuration at the beginning of the simulation",
)
@click.option(
    "--partitioner",
    type=click.Choice([
        "IID",
        "Dirichlet",
        "Natural",
        "Exponential",
        "Square",
        "Shard",
        "Linear",
        "Pathological",
        "InnerDirichlet",
    ]),
    required=True,
    help="Partitioner to be used for data partitioning",
)
@click.option(
    "--fl-algorithm",
    type=click.Choice(["FedAvg", "FedProx", "FedOpt", "FedAvgM", "FedMedian", "FedTrimmedAvg", "Krum", "FedXAI"]),
    required=True,
    help="Choose FL algorithm that used for the simulation",
)
@click.option(
    "--dp",
    type=click.Choice([
        "ClientSideAdaptiveClipping",
        "ClientSideFixedClipping",
        "ServerSideAdaptiveClipping",
        "ServerSideFixedClipping",
    ]),
    help="Activate Differential Privacy Mechanisms for the Simulation",
    required=False,
)
@click.argument("client_fn", nargs=1, type=str)
@click.argument("server_fn", nargs=1, type=str)
@click.argument("federation", nargs=1, type=str, required=False)
def simulation(**kwargs):
    """This script runs a federated learning simulation"""
    if kwargs["seed"] is None:
        kwargs["seed"] = secrets.SystemRandom().randint(0, 2**32 - 1)
    os.environ["FL_SEED"] = str(kwargs["seed"])
    click.echo(f"Using seed: {kwargs['seed']}")

    from fl_explainer.common import init
    from fl_explainer.constants import BASE_PATH
    from fl_explainer.simulation.process_pool import ProcessPoolSimulator
    from fl_explainer.simulation.ray_task import RayTaskSimulator

    click.echo("Reading configuration")
    # Set multiprocessing start method
    set_start_method("spawn")
    # Init Libraries
    init()
    # Set number of MP Threads
    os.environ["OMP_NUM_THREADS"] = str(kwargs["num_threads"])
    os.environ["OPENBLAS_NUM_THREADS"] = str(kwargs["num_threads"])
    os.environ["MKL_NUM_THREADS"] = str(kwargs["num_threads"])
    # Use offline datasets
    # os.environ["HF_DATASETS_OFFLINE"] = "1"
    torch.set_num_threads(kwargs["num_threads"])

    pyproject_path = Path(os.path.dirname(__file__)) / "../pyproject.toml"
    if not pyproject_path.exists():
        click.echo(f"pyproject.toml not found: {pyproject_path}", err=True)
        exit(-1)
    pyproject = None
    try:
        with open(pyproject_path, "rb") as f:
            pyproject = tomllib.load(f, parse_float=float)
    except tomllib.TOMLDecodeError:
        click.echo("Could not parse the toml file. Check if the toml file is valid!", err=True)
        exit(-1)

    config = validate_config(kwargs, pyproject, BASE_PATH)
    write_config(config, BASE_PATH)
    set_logging(config["run_id"], BASE_PATH)

    if config["kwargs"]["print_config"]:
        click.echo(click.style("Configuration to be used: ", fg="green"))
        click.echo(pprint.pformat(config))

    backend = kwargs.pop("backend")
    if backend == "ray-task":
        if click.get_current_context().get_parameter_source("max_concurrency_training") == ParameterSource.COMMANDLINE:
            click.echo("--max-concurrency-training is not supported in RayTask Engine -> ignoring", err=True)

        click.echo("Ray-Task Simulation Engine has been chosen")
        sim = RayTaskSimulator(config)
        sim.run_loop()
    elif backend == "process-pool":
        if click.get_current_context().get_parameter_source("ray_address") == ParameterSource.COMMANDLINE:
            click.echo("--ray-address is not supported in ProcessPool Engine -> ignoring", err=True)
        if click.get_current_context().get_parameter_source("ray_dashboard") == ParameterSource.COMMANDLINE:
            click.echo("--ray-dashboard is not supported in ProcessPool Engine -> ignoring", err=True)
        if click.get_current_context().get_parameter_source("ray_dashboard_port") == ParameterSource.COMMANDLINE:
            click.echo("--ray-dashboard-port is not supported in ProcessPool Engine -> ignoring", err=True)
        if click.get_current_context().get_parameter_source("ray_dashboard_host") == ParameterSource.COMMANDLINE:
            click.echo("--ray-dashboard-host is not supported in ProcessPool Engine -> ignoring", err=True)

        if backend == "process-pool":
            click.echo("ProcessPool Simulation Engine has been chosen")
            sim = ProcessPoolSimulator(config)
            sim.run_loop()
    else:
        click.echo("Backend not known!", err=True)
        exit(-1)
    click.echo("Simulation Finished!")
    exit(0)


def validate_config(kwargs: dict, pyproject: dict, base_path: Path):
    config = {}

    try:
        mod_client_fn = importlib.import_module(kwargs["client_fn"])
        mod_server_fn = importlib.import_module(kwargs["server_fn"])
        config["client_fn"] = mod_client_fn.client_fn
        config["server_fn"] = mod_server_fn.server_fn

    except ModuleNotFoundError as e:
        click.echo("client_fn or server_fn could not be loaded. Check your paths", err=True)
        click.echo(e, err=True)
        exit(-1)

    if kwargs["overwrite_app_config"]:
        try:
            pyproject["tool"]["flwr"]["app"]["config"].update(json.loads(kwargs.pop("overwrite_app_config")))
        except Exception:
            click.echo("Something went wrong while overwriting the app config!", err=True)
            exit(-1)

    if kwargs["fl_rounds"]:
        config["fl_rounds"] = kwargs.pop("fl_rounds")
    else:
        try:
            config["fl_rounds"] = pyproject["tool"]["flwr"]["app"]["config"]["num-server-rounds"]
        except KeyError:
            click.echo(
                "Specify number of federated learning rounds either in [tool.flwr.app.config] or via '--fl-rounds'!",
                err=True,
            )
            exit(-1)

    if kwargs["federation"]:
        config["federation"] = kwargs.pop("federation")
    else:
        try:
            config["federation"] = pyproject["tool"]["flwr"]["federations"]["default"]
        except KeyError:
            click.echo(
                "Specify the name of the federation either in [tool.flwr.federations] via 'default' or via the positional federation parameter of the cli!",
                err=True,
            )
            exit(-1)
    if kwargs["overwrite_federation_config"]:
        try:
            pyproject["tool"]["flwr"]["federations"][config["federation"]].update(
                json.loads(kwargs.pop("overwrite_federation_config"))
            )
        except Exception:
            click.echo("Something went wrong while overwriting the federation config", err=True)
            exit(-1)

    if kwargs["num_clients"]:
        config["num_clients"] = kwargs.pop("num_clients")
    else:
        try:
            config["num_clients"] = pyproject["tool"]["flwr"]["federations"][config["federation"]]["options"][
                "num-supernodes"
            ]
        except KeyError:
            click.echo(
                "Specify number of clients participating in the federation either in [tool.flwr.federations.<federation>] or via '--num-clients'!",
                err=True,
            )
            exit(-1)
    if kwargs["num_cpus_worker"]:
        config["num_cpus_worker"] = kwargs.pop("num_cpus_worker")

        if kwargs["backend"] == "process-pool":
            click.echo("--num-cpus-worker option not supported when using ProcessPool Engine -> ignoring", err=True)
    else:
        try:
            config["num_cpus_worker"] = pyproject["tool"]["flwr"]["federations"][config["federation"]]["options"][
                "backend"
            ]["client-resources"]["num-cpus"]
        except Exception:
            config["num_cpus_worker"] = 1
            if kwargs["backend"] not in ["process-pool"]:
                click.echo("Could not determine number of cpus core each worker gets, will default to 1", err=True)

    if kwargs["num_gpus_worker"]:
        config["num_gpus_worker"] = kwargs.pop("num_gpus_worker")

        if kwargs["backend"] in ["process-pool"]:
            click.echo("--num-gpus-worker option not supported when using ProcessPool Engine -> ignoring", err=True)
    else:
        try:
            config["num_gpus_worker"] = pyproject["tool"]["flwr"]["federations"][config["federation"]]["options"][
                "backend"
            ]["client-resources"]["num-gpus"]
        except Exception:
            config["num_gpus_worker"] = 0
            if kwargs["backend"] not in ["process-pool"]:
                click.echo("Could not determine number of gpus each worker gets, will default to 0", err=True)

    if kwargs["num_cpus_total"]:
        config["num_cpus_total"] = kwargs.pop("num_cpus_total")

        if kwargs["backend"] in ["process-pool"]:
            click.echo("--num-cpus-total option not supported when using ProcessPool Engine -> ignoring", err=True)
    else:
        cpus = cpu_count()
        config["num_cpus_total"] = cpus
        if kwargs["backend"] not in ["process-pool"]:
            click.echo(f"Total number of cpus not provided assuming all core are used ({cpus})")

    if kwargs["num_gpus_total"]:
        config["num_gpus_total"] = kwargs.pop("num_gpus_total")

        if kwargs["backend"] in ["process-pool"]:
            click.echo("--num-gpus-total option not supported when using ProcessPool Engine -> ignoring", err=True)
    else:
        if kwargs["backend"] not in ["process-pool"]:
            click.echo("Total number of gpus not provided assuming none are used")
            config["num_gpus_total"] = torch.cuda.device_count()
        else:
            config["num_gpus_total"] = 0

    if kwargs["max_memory_total"]:
        config["max_memory_total"] = kwargs.pop("max_memory_total")

        if kwargs["backend"] in ["process-pool"]:
            click.echo("--max-memory-total option not supported when using ProcessPool Engine -> ignoring", err=True)
    else:
        if kwargs["backend"] not in ["process-pool"]:
            click.echo("Total maximum memory not provided, assuming 98% of total available memory")
            config["max_memory_total"] = int(psutil.virtual_memory().total * 0.98)

    if kwargs["num_workers"]:
        config["num_workers"] = kwargs.pop("num_workers")
    else:
        cpus_worker = max(1, int(config["num_cpus_worker"]))
        num_workers_cpu = max(1, int(config["num_cpus_total"]) // cpus_worker)
        if float(config["num_gpus_worker"]) > 0 and float(config["num_gpus_total"]) > 0:
            num_workers_gpu = max(1, int(float(config["num_gpus_total"]) // float(config["num_gpus_worker"])))
            num_workers = min(num_workers_cpu, num_workers_gpu)
        else:
            num_workers = num_workers_cpu
        config["num_workers"] = int(num_workers)
    num_workers = config["num_workers"]
    click.echo(f"According to the configuration, will use {num_workers} number of workers")
    if not kwargs["run_id"]:
        config["run_id"] = str(uuid.uuid4())
    else:
        config["run_id"] = kwargs["run_id"]

    # Data Partitioner alpha
    config["alpha"] = pyproject["tool"]["flwr"]["app"]["config"]["alpha"]
    config["seed"] = kwargs["seed"]

    config["kwargs"] = kwargs
    config["pyproject"] = pyproject

    # Create Experiment directory
    (base_path / f"experiment-{config['run_id']}").mkdir(parents=True, exist_ok=True)

    return config


def write_config(config: dict, base_path: Path):
    config_cp = copy.copy(config)
    # remove unpickable functions
    config_cp.pop("client_fn")
    config_cp.pop("server_fn")
    with open(base_path / f"experiment-{config['run_id']}/config.json", "w") as fp:
        fp.write(json.dumps(config_cp, indent=4, sort_keys=True))


def set_logging(run_id: str, base_path: Path):
    # Logging to file
    log_prefix = datetime.now().strftime("%d-%m-%Y %H-%M-%S")

    log_path = base_path / f"experiment-{run_id}/logs"

    # Create log folder if none existent
    log_path.mkdir(parents=True, exist_ok=True)

    # Set log path
    configure(identifier="FL-Experiment", filename=str(log_path / f"{log_prefix}.log"))


if __name__ == "__main__":
    # Add to Path
    sys.path.append(".")

    def signal_handler(sig, frame):
        click.echo(click.style("Killing Application", bold=True, fg="red"))
        active = active_children()
        for a in active:
            a.kill()
        exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    simulation()
