from logging import DEBUG, INFO
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from flwr.common import (
    Context,
    Parameters,
    ParametersRecord,
    Scalar,
    array_from_numpy,
    log,
    ndarrays_to_parameters,
)
from flwr.server import ServerAppComponents, ServerConfig
from flwr.server.strategy import Strategy
from sklearn.metrics import accuracy_score
from torch.nn import Module

from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.constants import BASE_PATH
from fl_explainer.metrics.metrics import Metric
from fl_explainer.models import get_model
from fl_explainer.settings import (
    device,
    explainer_methods,
    explainer_metrics,
    explainer_metrics_kwargs,
)
from fl_explainer.task import (
    get_weights,
    load_data,
    load_fds,
    load_validation_data,
    test_validation_prediction,
    train,
)
from fl_explainer.utils import cleanup, save_model
from fl_explainer.xai.explainer import Explainer


class Central(Strategy):
    def __init__(
        self,
        context: Context,
        model_fn: Callable[[], Module],
        device: torch.device,
        explainer_methods: List[ExplainerMethods] = [],
        explainer_methods_kwargs: Dict[ExplainerMethods, Dict] = {},
        explainer_metrics: List[ExplainerMetrics] = [],
        explainer_metrics_kwargs: Dict[ExplainerMetrics, Dict[str, Any]] = {},
        initial_parameters: Optional[Parameters] = None,
        num_clients: int = 1,
        partition_id: int = 0,
        batch_size: int = 128,
        local_epochs: int = 1,
        store_model: bool = False,
        fds=None,
    ):
        self.context = context
        self.explainer_methods = explainer_methods
        self.explainer_methods_kwargs = explainer_methods_kwargs
        self.store_model: bool = bool(self.context.run_config["save-global-model"])
        self.store_explanations = bool(self.context.run_config["store-global-explanations"])
        self.compute_xai_metrics = bool(self.context.run_config.get("compute-xai-metrics", True))
        self.explainer_metrics = explainer_metrics
        self.explainer_metrics_kwargs = explainer_metrics_kwargs
        self.model_fn: Callable[[], Module] = model_fn
        self.model = self.model_fn().to(device)
        self.device = device
        self.number_partitions: int | None = None
        self.initial_parameters = initial_parameters
        self.num_clients = num_clients
        self.partition_id = partition_id
        self.batch_size = batch_size
        self.store_model = bool(self.context.run_config["save-global-model"]) or store_model
        self.local_epochs = local_epochs
        self.fds = fds
        self.run_id = self.context.run_id
        self.partitioner = str(self.context.run_config["partitioner"])
        self.alpha = float(self.context.run_config["alpha"])
        self._set_context_state()

    def _set_context_state(self):
        if "net_parameters" not in self.context.state.parameters_records:
            p_record = ParametersRecord()
            for k, v in self.model.state_dict().items():
                p_record[k] = array_from_numpy(v.detach().cpu().numpy())
            self.context.state.parameters_records["net_parameters"] = p_record
        assert "net_parameters" in self.context.state.parameters_records
        log(DEBUG, "[Global] Added net parameters to Context State")

    def _update_params(self):
        log(DEBUG, "[Global] Set net parameters to Context State")
        del self.context.state.parameters_records["net_parameters"]
        p_record = ParametersRecord()
        for k, v in self.model.state_dict().items():
            p_record[k] = array_from_numpy(v.detach().cpu().numpy())
        self.context.state.parameters_records["net_parameters"] = p_record

    def _set_model_params(self):
        log(DEBUG, "[Global] Get net parameters from Context State")
        assert "net_parameters" in self.context.state.parameters_records
        assert self.model is not None
        state_dict = {}
        p_record = self.context.state.parameters_records["net_parameters"]

        for k, v in p_record.items():
            state_dict[k] = torch.from_numpy(v.numpy())

        self.model.load_state_dict(state_dict)

    def initialize_parameters(self, client_manager):
        log(DEBUG, "[Global] Initialise Parameters")
        initial_parameters = self.initial_parameters
        self.initial_parameters = None
        return initial_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        # Discard Clients
        return []

    def aggregate_fit(self, server_round, results, failures):
        # We discard clients and just send saved parameters back
        return None, {}

    def configure_evaluate(self, server_round, parameters, client_manager):
        # Discard Clients
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        # Discard Clients
        return None, {}

    def evaluate(self, server_round: int, parameters: Parameters):
        self.model = self.model_fn()
        self._set_model_params()
        self.model.to(self.device)
        if self.fds is None:
            self.fds = load_fds(self.num_clients, partitioner_str=self.partitioner, alpha=self.alpha)
        trainloader, _valloader = load_data(
            self.partition_id, self.batch_size, self.fds, BASE_PATH / f"experiment-{self.run_id}"
        )
        valloader = load_validation_data(self.fds)
        log(INFO, f"[ROUND {server_round}] Global Model Fit")
        model_path = BASE_PATH / f"experiment-{self.run_id}/global.round.{server_round}.model.safetensors"
        train_loss = train(self.model, trainloader, self.local_epochs, self.device)
        self._update_params()
        log(INFO, f"[ROUND {server_round}] Global Model Test")
        val_labels, val_predictions = test_validation_prediction(self.model, valloader, self.device, self.batch_size)
        val_loss = accuracy_score(val_labels, np.argmax(val_predictions, 1))
        self._save_validation_results(val_labels, val_predictions, server_round)
        log(INFO, f"[ROUND {server_round}] Global Model Explanations/Metrics")
        self.model.eval()
        if self.explainer_methods and (self.store_explanations or self.compute_xai_metrics):
            for method in self.explainer_methods:
                log(INFO, f"[Global] explanation with: {method}, in Round {server_round}")
                explainer = Explainer.create_explainer(method, **self.explainer_methods_kwargs.get(method, {}))
                if self.store_explanations:
                    explanation_path = BASE_PATH / f"experiment-{self.run_id}/global.round.{server_round}.{method}"
                    explanation = explainer.explain(self.model, valloader, self.device, timeit=True)
                    explanation.save(explanation_path, True)
                if self.explainer_metrics and self.compute_xai_metrics:
                    for metric in self.explainer_metrics:
                        self._calculate_metric(metric, explainer, server_round, valloader)
                del explainer
                cleanup()

        if self.store_model:
            save_model(self.model, model_path)
        log(INFO, f"[Round {server_round}] Global Model Execution Finished")

        # Make sure to delete objects
        del valloader, val_predictions, val_labels
        cleanup()
        metrics: Dict[str, Scalar] = {"validation_loss": float(val_loss)}
        return float(train_loss), metrics

    def _save_validation_results(self, val_labels, val_predictions, server_round):
        np.savez_compressed(
            BASE_PATH / f"experiment-{self.run_id}/global.round.{server_round}.validation",
            val_labels=val_labels,
            val_predictions=val_predictions,
        )

    def _calculate_metric(self, metric, explainer: Explainer, server_round, valloader):
        log(
            INFO,
            f"[Global] metric={metric}, in Round {server_round}",
        )
        metrics_kwargs = self.explainer_metrics_kwargs.get(metric, {})
        metric_instance = Metric(self.model, self.device, explainer)
        metric_result = metric_instance.score(
            metric, valloader, one_per_class=True, batch_size=self.batch_size, **metrics_kwargs
        )
        log(
            DEBUG,
            f"[Global] metric={metric}, in Round {server_round}, Result: {metric_result}",
        )
        metric_instance.save_last(
            BASE_PATH
            / f"experiment-{self.run_id}/global.round.{server_round}.{metric}.{explainer._get_explainer_method()}",
        )
        del metric_instance


@staticmethod
def central_server_fn(context: Context, fds=None, algorithm: str = "", dp=None):
    num_rounds = int(context.run_config["num-server-rounds"])
    # Initialize model parameters
    ndarrays = get_weights(get_model())
    parameters = ndarrays_to_parameters(ndarrays)
    strategy = Central(
        context,
        get_model,
        device,
        explainer_methods,
        explainer_metrics_kwargs,  # pyright: ignore[reportArgumentType]
        explainer_metrics,
        explainer_metrics_kwargs,
        parameters,
        fds=fds,
    )
    config = ServerConfig(num_rounds=num_rounds, round_timeout=None)

    return ServerAppComponents(strategy=strategy, config=config)
