import collections
import copy
import itertools
import multiprocessing
from multiprocessing import Pipe, connection, shared_memory
from typing import Dict, Optional

import click
from flwr.common import (
    Context,
    Parameters,
    RecordSet,
)
from flwr.common.typing import UserConfig
from flwr.server import ClientManager
from flwr.server.strategy import Strategy
from tqdm import tqdm

from fl_explainer.common import ClientMethods
from fl_explainer.simulation.client_shm import ClientSharedMemory
from fl_explainer.simulation.simulation import Simulation
from fl_explainer.simulation.stubs import ClientManagerStub, ClientProxyStub
from fl_explainer.utils import cleanup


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
        self.max_task_per_child = 5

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
        client_node_configs: Dict[int, UserConfig] = {
            i: {"partition-id": i, "num-partitions": self._num_clients} for i in range(self._num_clients)
        }
        client_configs = {i: copy.deepcopy(server_run_config) for i in range(self._num_clients)}
        client_contexts = {
            i: Context(self._run_id, i, client_node_configs[i], client_states[i], client_configs[i])
            for i in range(self._num_clients)
        }
        # Create server
        server = self._server_fn(server_context)
        client_mng = ClientManagerStub(self._num_clients)

        init_params = server.strategy.initial_parameters  # type: ignore
        strategy: Strategy = server.strategy
        global_params = init_params
        cons = [Pipe(duplex=True) for i in range(self._num_clients)]
        actors = [ClientSharedMemory(self._client_fn, client_contexts[i], cons[i][1]) for i in range(self._num_clients)]
        for a in actors:
            a.start()
        # FL loop
        for server_round in range(1, self._fl_rounds + 1):
            click.echo(click.style(f"Started Federated Learning Round: {server_round}", italic=True, fg="green"))
            configure_fit_res = self._configure_fit(strategy, server_round, global_params, client_mng)
            fit_res, fit_failures = self._fit_clients(configure_fit_res, cons, actors)
            agg_params, agg_metrics = self._aggregate_fit(strategy, server_round, fit_res, fit_failures)
            click.echo(f"Aggregated Fit Metrics: {agg_metrics}")
            params, eval_res = self._evaluate(strategy, server_round, agg_params, global_params)
            global_params = params
            configure_eval_res = self._configure_evaluate_clients(
                strategy, server_round, copy.deepcopy(global_params), client_mng
            )
            eval_res, eval_failures = self._evaluate_clients(configure_eval_res, cons, actors)
            agg_loss, agg_metrics = self._aggregate_evaluate(strategy, server_round, eval_res, eval_failures)
            click.echo(f"Aggregated Eval Loss: {agg_loss} | Metrics: {agg_metrics}")
            click.echo(click.style(f"Finished Federated Learning Round: {server_round}", italic=True, fg="green"))
            cleanup()
        # close actors
        for p, _c in cons:
            p.send("DONE")

        self._finalize()

    def _configure_fit(self, strategy: Strategy, server_round: int, init_params: Parameters, client_mng: ClientManager):
        click.echo(click.style(" >Configure Fit", italic=True, fg="green"))
        return strategy.configure_fit(server_round, init_params, client_mng)

    def _fit_clients(self, configure_fit_res, cons, actors):
        click.echo(click.style(" >Fit Clients", italic=True, fg="green"))
        return self._call_clients(configure_fit_res, cons, actors, ClientMethods.FIT)

    def _evaluate_clients(self, configure_eval_res, cons, actors):
        click.echo(click.style(" >Evaluate Clients", italic=True, fg="green"))
        return self._call_clients(configure_eval_res, cons, actors, ClientMethods.EVALUATE)

    def _call_clients(self, configure_res, cons, actors, method: ClientMethods):
        with tqdm(total=self._num_clients, desc=f"Calling {method} on Clients", leave=True, unit="Client") as bar:
            sh_lists = {}
            # TODO: FIX_ME -> Accuracy stays wrong (maybe)
            # Check if parameters are going to be the same -> don't need to save multiple times in shared memory
            groups_ids = []  # grouped ids for same parameters e.g. [[1,2,3], [4,5,6]]
            active_queue = collections.deque([])
            done_queue = collections.deque([])
            waiting_queue = collections.deque([int(c.cid) for c, _ in configure_res])
            for k, g in itertools.groupby(configure_res, lambda cres: cres[1].parameters.tensors):
                ids = [int(x[0].cid) for x in g]
                groups_ids.append(sorted(ids))

            dealt_with = []  # contains index of groups_id
            results = []
            for c, ins in configure_res:
                id = int(c.cid)

                while len(done_queue) < self._num_clients:
                    if (
                        id not in active_queue
                        and id not in done_queue
                        and len(active_queue) < self._num_workers
                        and len(waiting_queue) > 0
                    ):
                        # Process can be created
                        # get index of group
                        g_id = self._get_gid(id, groups_ids)
                        if g_id in dealt_with:
                            # already saved shared memory instance
                            ins.parameters.tensor_type = "shared_memory.numpy.ndarray"
                            ins.parameters.tensors = []
                        else:
                            # create new shared memory https://github.com/python/cpython/issues/106939
                            padded_params = [tensor + b"\x01" for tensor in ins.parameters.tensors]
                            shm_name = f"ins-params-client-{id}"
                            _shm = shared_memory.ShareableList(padded_params, name=shm_name)
                            ins.parameters.tensor_type = "shared_memory.numpy.ndarray"
                            ins.parameters.tensors = []  # Don't send parameters over ipc
                            sh_lists[g_id] = _shm
                            dealt_with.append(g_id)

                        # Send Method
                        cons[id][0].send(method)
                        cons[id][0].send((sh_lists[g_id].shm.name, ins))
                        # Actor now working
                        active_queue.append(id)
                        # Remove from waiting queue
                        _id = waiting_queue.popleft()
                        assert id == _id
                        # iterate over next actor
                        continue
                    if len(waiting_queue) == 0 or len(active_queue) == self._num_workers:
                        # Enough Actors are working waiting for result
                        currently_active_cons = [cons[id][0] for id in active_queue]
                        for con in connection.wait(currently_active_cons):
                            # get id
                            id_in_queue = currently_active_cons.index(con)
                            id = active_queue[id_in_queue]
                            msg = con.recv()
                            match method:
                                case ClientMethods.FIT | ClientMethods.GET_PARAMETERS:
                                    padded_params_shm = shared_memory.ShareableList(name=msg)
                                    p = Parameters(
                                        tensors=copy.deepcopy(padded_params), tensor_type="padded.numpy.ndarray"
                                    )
                                    for e in p.tensors:
                                        e = e[:-1]
                                    p.tensor_type = "numpy.ndarray"
                                    res = con.recv()
                                    res.parameters = p
                                    padded_params_shm.shm.close()
                                    con.send("DELETE")
                                    results.append((ClientProxyStub(id), res))
                                case ClientMethods.EVALUATE:
                                    results.append((ClientProxyStub(id), msg))
                                case _:
                                    raise ValueError
                            # remove from active_queue
                            active_queue.remove(id)
                            # add to done_queue
                            done_queue.append(id)
                            # remove shared memory objects if necessary
                            g_id = self._get_gid(id, groups_ids)
                            if set(done_queue) >= set(groups_ids[g_id]):
                                if sh_lists[g_id] is not None:
                                    sh_lists[g_id].shm.close()
                                    sh_lists[g_id].shm.unlink()
                                    del sh_lists[g_id]
                                else:
                                    pass
                            else:
                                pass
                            bar.update(1)
                    else:
                        break
            # assert all objects cleaned
            assert len(done_queue) == self._num_clients
            assert len(active_queue) == 0
            assert len(waiting_queue) == 0

            assert sh_lists == {}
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
