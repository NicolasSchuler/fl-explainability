import copy
import itertools
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import shared_memory
from typing import Optional, Union

import click
import numpy as np
from flwr.common import (
    Context,
    EvaluateRes,
    FitRes,
    Parameters,
    RecordSet,
)
from flwr.common.typing import UserConfig
from flwr.server import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import Strategy
from flwr_datasets import FederatedDataset

from fl_explainer.common import ClientMethods
from fl_explainer.simulation.simulation import Simulation
from fl_explainer.simulation.stubs import ClientManagerStub, ClientProxyStub
from fl_explainer.utils import cleanup

MAX_TASK_PER_CHILD = 5


class ProcessPoolSimulatorSharedMemory(Simulation):
    def __init__(self, config: dict):
        self._config = config
        self._fl_rounds = config["fl_rounds"]
        self._federation = config["federation"]
        self._num_clients = config["num_clients"]
        self._num_workers = config["num_workers"]
        self._client_fn = config["client_fn"]
        self._server_fn = config["server_fn"]
        self._run_id = config["run_id"]
        self._server_node_id = 0

    def run_loop(self):
        click.echo(click.style("Starting Simulation Engine", bold=True, underline=True, fg="green"))
        multiprocessing.set_start_method("spawn")
        # Create server context
        server_node_config = {}
        server_state = RecordSet(parameters_records={}, metrics_records={}, configs_records={})
        server_run_config = {**self._config["pyproject"]["tool"]["flwr"]["app"]["config"]}
        server_run_config["num-server-rounds"] = self._fl_rounds

        server_context = Context(
            run_id=self._run_id,
            node_id=self._server_node_id,
            node_config=server_node_config,
            state=server_state,
            run_config=server_run_config,
        )

        # Create client state and config
        client_states = {
            i: RecordSet(parameters_records={}, metrics_records={}, configs_records={})
            for i in range(self._num_clients)
        }
        client_configs = {i: copy.deepcopy(server_run_config) for i in range(self._num_clients)}
        # Create server
        fds = None  # load_fds(self._num_clients)
        server = self._server_fn(server_context, fds)
        client_mng = ClientManagerStub(self._num_clients)

        init_params = server.strategy.initial_parameters  # type: ignore
        strategy: Strategy = server.strategy
        global_params = init_params
        # FL loop
        for server_round in range(1, self._fl_rounds + 1):
            click.echo(click.style(f"Started Federated Learning Round: {server_round}", italic=True, fg="green"))
            configure_fit_res = self._configure_fit(strategy, server_round, global_params, client_mng)
            fit_res, fit_failures = self._fit_clients(configure_fit_res, client_states, client_configs, fds)
            agg_params, _agg_metrics = self._aggregate_fit(strategy, server_round, fit_res, fit_failures)
            params, eval_res = self._evaluate(strategy, server_round, agg_params, global_params)
            global_params = params
            configure_eval_res = self._configure_evaluate_clients(
                strategy, server_round, copy.deepcopy(global_params), client_mng
            )
            eval_res, eval_failures = self._evaluate_clients(configure_eval_res, client_states, client_configs, fds)
            _agg_loss, _agg_metrics = self._aggregate_evaluate(strategy, server_round, eval_res, eval_failures)
            click.echo(click.style(f"Finished Federated Learning Round: {server_round}", italic=True, fg="green"))
            cleanup()

        self._finalize()

    def _configure_fit(self, strategy: Strategy, server_round: int, init_params: Parameters, client_mng: ClientManager):
        click.echo(click.style(" >Configure Fit", italic=True, fg="green"))
        return strategy.configure_fit(server_round, init_params, client_mng)

    def _fit_clients(self, configure_fit_res, client_states, client_configs, fds: FederatedDataset):
        click.echo(click.style(" >Fit Clients", italic=True, fg="green"))
        return self._call_clients(configure_fit_res, client_states, client_configs, fds, ClientMethods.FIT)

    def _evaluate_clients(self, configure_eval_res, client_states, client_configs, fds: FederatedDataset):
        click.echo(click.style(" >Evaluate Clients", italic=True, fg="green"))
        return self._call_clients(configure_eval_res, client_states, client_configs, fds, ClientMethods.EVALUATE)

    def _call_clients(self, configure_res, client_states, client_configs, fds: FederatedDataset, method: ClientMethods):
        label = f"Calling {method} on Clients"
        with click.progressbar(
            length=self._num_clients,
            show_pos=True,
            width=shutil.get_terminal_size()[0] - len(label) - 12,
            label=label,
        ) as bar:
            with ProcessPoolExecutor(max_workers=self._num_workers, max_tasks_per_child=MAX_TASK_PER_CHILD) as p:
                tasks = {}
                sh_lists = {}

                # Check if parameters are going to be the same -> don't need to save multiple times in shared memory
                groups_ids = []  # grouped ids for same parameters e.g. [[1,2,3], [4,5,6]]
                groups_params = []  # grouped parameters
                for k, g in itertools.groupby(configure_res, lambda cres: cres[1].parameters.tensors):
                    ids = [int(x[0].cid) for x in g]
                    groups_ids.append(sorted(ids))
                    groups_params.append(k)

                # Call the clients
                dealt_with = []  # contains index of groups_id
                params_type = {}
                for c, ins in configure_res:
                    id = int(c.cid)

                    # get index of group
                    g_id = self._get_gid(id, groups_ids)
                    name = f"params-gid-{g_id}"
                    client_node_config: UserConfig = {
                        "partition-id": id,
                        "num-partitions": int(self._num_clients),
                        "shm-params-name": name,
                    }
                    # TODO: Make context compatible with state
                    client_context = Context(
                        self._run_id, id, client_node_config, client_states[id], client_configs[id]
                    )
                    if g_id in dealt_with:
                        # already saved shared memory instance
                        ins.parameters.tensor_type = "shared_memory.numpy.ndarray"
                        ins.parameters.tensors = []
                    else:
                        # create new shared memory https://github.com/python/cpython/issues/106939
                        params = np.array([tensor + b"\x01" for tensor in ins.parameters.tensors])
                        params_type[g_id] = (params.shape, params.dtype)
                        shm = shared_memory.SharedMemory(name=name, create=True, size=params.nbytes)
                        buf = np.ndarray(params.shape, dtype=params.dtype, buffer=shm.buf)
                        buf[:] = params[:]
                        ins.parameters.tensor_type = "shared_memory.numpy.ndarray"
                        ins.parameters.tensors = []  # Don't send parameters over ipc
                        sh_lists[g_id] = shm
                        dealt_with.append(g_id)
                    client_node_config["shm-params-shape"] = params_type[g_id][0]
                    client_node_config["shm-params-dtype"] = params_type[g_id][1]
                    tasks[p.submit(self._client_fn, client_context, method, fds, ins)] = id
                results: list[tuple[ClientProxy, Union[FitRes, EvaluateRes]]] = []
                dealt_with = []
                for task in as_completed(tasks.keys()):
                    results.append((ClientProxyStub(tasks[task]), task.result()))
                    id = tasks[task]
                    dealt_with.append(id)
                    g_id = self._get_gid(id, groups_ids)
                    if set(dealt_with) >= set(groups_ids[g_id]):
                        if sh_lists[g_id] is not None:
                            sh_lists[g_id].close()
                            sh_lists[g_id].unlink()
                            del sh_lists[g_id]
                        else:
                            pass
                    else:
                        pass
                    bar.update(1)
        cleanup()
        # assume no failures happened
        return results, []

    def _get_gid(self, id, group_ids):
        for idx, group in enumerate(group_ids):
            if id in group:
                return idx
            else:
                continue
        return ValueError

    def _aggregate_fit(self, strategy: Strategy, server_round, results, failures):
        click.echo(click.style(" >Aggregate Fit", italic=True, fg="green"))
        return strategy.aggregate_fit(server_round, results, failures)

    def _aggregate_evaluate(self, strategy: Strategy, server_round, results, failures):
        click.echo(click.style(" >Aggregate Evaluate", italic=True, fg="green"))
        return strategy.aggregate_evaluate(server_round, results, failures)

    def _evaluate(self, strategy: Strategy, server_round, params: Optional[Parameters], global_params: Parameters):
        click.echo(click.style(" >Evaluate", italic=True, fg="green"))
        if params is None:
            params = global_params
        return params, strategy.evaluate(server_round, params)

    def _configure_evaluate_clients(
        self, strategy: Strategy, server_round, params: Parameters, client_mng: ClientManager
    ):
        click.echo(click.style(" >Configure Evaluate", italic=True, fg="green"))
        return strategy.configure_evaluate(server_round, params, client_mng)

    def _finalize(self):
        click.echo(click.style("Shutdown Simulation Engine", bold=True, underline=True))
        exit(0)
