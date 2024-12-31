import copy
import random
from logging import INFO
from typing import Optional

import click
import ray
from flwr.common import (
    Context,
    DisconnectRes,
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    GetParametersIns,
    GetParametersRes,
    GetPropertiesIns,
    GetPropertiesRes,
    ReconnectIns,
    RecordSet,
    log,
)
from flwr.common.typing import UserConfig
from flwr.server import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.criterion import Criterion

from fl_explainer.common import ClientMethods
from fl_explainer.simulation.simulation import Simulation
from fl_explainer.task import load_fds
from fl_explainer.utils import cleanup


class RayTaskSimulator(Simulation):
    def __init__(self, config: dict):
        self._config = config
        self._fl_rounds = config["fl_rounds"]
        self._federation = config["federation"]
        self._num_clients = config["num_clients"]
        self._num_cpus_worker = config["num_cpus_worker"]
        self._num_gpus_worker = config["num_gpus_worker"]
        self._num_cpus_total = config["num_cpus_total"]
        self._num_gpus_total = config["num_gpus_total"]
        self._num_workers = config["num_workers"]
        self._memory = config["kwargs"]["max_memory_worker"] * 1024 * 1024
        self._client_fn = config["client_fn"]
        self._server_fn = config["server_fn"]
        self._run_id = config["kwargs"]["run_id"]
        self._server_node_id = 0

        ray.init(
            address=config["kwargs"]["ray_address"],
            num_cpus=self._num_cpus_total,
            num_gpus=self._num_gpus_total,
            include_dashboard=config["kwargs"]["ray_dashboard"],
            dashboard_host=config["kwargs"]["ray_dashboard_host"],
            dashboard_port=config["kwargs"]["ray_dashboard_port"],
        )

    def run_loop(self):
        click.echo("Starting Simulation Engine")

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
        server = self._server_fn(server_context)
        client_manager = RayClientManager(self._num_clients)

        params = server.strategy.initial_parameters  # type: ignore
        fds = ray.put(load_fds(self._num_clients))
        # FL loop
        for i in range(1):
            log(INFO, f"[Round {i}]")
            configure_fit_res = server.strategy.configure_fit(i, params, client_manager)
            futures = []
            for c, ins in configure_fit_res:
                id = int(c.cid)
                client_node_config: UserConfig = {"partition-id": int(c.cid), "num-partitions": int(self._num_clients)}
                client_context = Context(self._run_id, id, client_node_config, client_states[id], client_configs[id])

                futures.append(
                    self._client_fn.options(
                        num_cpus=self._num_cpus_worker, num_gpus=self._num_gpus_worker, memory=self._memory
                    ).remote(client_context, ClientMethods.FIT, fds, ins)
                )

            remaining_refs = futures
            while remaining_refs:
                ready_refs, remaining_refs = ray.wait(remaining_refs, num_returns=1, timeout=None)
                for r in ready_refs:
                    print(ray.get(r).status)
                    ray.cancel(r, force=True, recursive=True)
            del futures
            cleanup()

        import time

        time.sleep(30)
        self._finalize()

    def _finalize(self):
        click.echo("Shutdown Simulation Engine")
        ray.shutdown()
        exit(0)


class RayClientManager(ClientManager):
    def __init__(self, num_clients):
        self.num_clients = num_clients
        self.clients = {f"{i}": ClientProxyStub(str(i)) for i in range(num_clients)}

    def num_available(self) -> int:
        return self.num_clients

    def register(self, client: ClientProxy) -> bool:
        raise NotImplementedError

    def unregister(self, client: ClientProxy) -> None:
        raise NotImplementedError

    def wait_for(self, num_clients: int, timeout: int) -> bool:
        raise NotImplementedError

    def all(self) -> dict[str, ClientProxy]:
        return self.clients  # type: ignore

    def sample(
        self, num_clients: int, min_num_clients: Optional[int] = None, criterion: Optional[Criterion] = None
    ) -> list[ClientProxy]:
        # Sample clients which meet the criterion
        available_cids = list(self.clients)
        if criterion is not None:
            available_cids = [cid for cid in available_cids if criterion.select(self.clients[cid])]

        if num_clients > len(available_cids):
            log(
                INFO,
                "Sampling failed: number of available clients" " (%s) is less than number of requested clients (%s).",
                len(available_cids),
                num_clients,
            )
            return []

        sampled_cids = random.sample(available_cids, num_clients)
        return [self.clients[cid] for cid in sampled_cids]


class ClientProxyStub(ClientProxy):
    def get_properties(
        self, ins: GetPropertiesIns, timeout: Optional[float], group_id: Optional[int]
    ) -> GetPropertiesRes:
        return None  # type: ignore

    def get_parameters(
        self, ins: GetParametersIns, timeout: Optional[float], group_id: Optional[int]
    ) -> GetParametersRes:
        return None  # type: ignore

    def fit(self, ins: FitIns, timeout: Optional[float], group_id: Optional[int]) -> FitRes:
        return None  # type: ignore

    def evaluate(self, ins: EvaluateIns, timeout: Optional[float], group_id: Optional[int]) -> EvaluateRes:
        return None  # type: ignore

    def reconnect(self, ins: ReconnectIns, timeout: Optional[float], group_id: Optional[int]) -> DisconnectRes:
        return None  # type: ignore
