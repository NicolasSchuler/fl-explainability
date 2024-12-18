from logging import DEBUG, INFO
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from flwr.client import Client, ClientApp
from flwr.common import (
    Code,
    Context,
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    GetParametersIns,
    GetParametersRes,
    MetricsRecord,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.logger import log
from sklearn.metrics import accuracy_score

from fl_explainer.clients.dummy_client import dummy_client_fn
from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.constants import RESULT_PATH
from fl_explainer.explainer import Explainer
from fl_explainer.metrics import Metric
from fl_explainer.models import get_model
from fl_explainer.settings import (
    device,
    explainer_methods,
    explainer_methods_kwargs,
    explainer_metrics,
    explainer_metrics_kwargs,
)
from fl_explainer.task import (
    get_weights,
    load_data,
    load_validation_data,
    set_weights,
    test,
    test_validation_prediction,
    train,
)
from fl_explainer.utils import cleanup, save_model


class FlowerClient(Client):
    def __init__(
        self,
        context: Context,
        net: torch.nn.Module,
        device: torch.device,
        explainer_methods: List[ExplainerMethods],
        explainer_methods_kwargs: Dict[ExplainerMethods, Dict],
        explainer_metrics: List[ExplainerMetrics],
        explainer_metrics_kwargs: Dict[ExplainerMetrics, Dict],
    ):
        self.device = device
        self.client_state = context.state
        self.set_client_state()
        self.net = net
        self.partition_id = int(context.node_config["partition-id"])
        self.num_partitions = int(context.node_config["num-partitions"])

        self.local_epochs = int(context.run_config["local-epochs"])
        self.batch_size = int(context.run_config["batch-size"])
        self.store_model = bool(context.run_config["save-client-model"])
        self.store_explanations = bool(context.run_config["store-client-explanations"])

        self.trainloader, self.valloader = load_data(self.partition_id, self.num_partitions, self.batch_size)
        self.net.to(self.device)
        self.explainer_methods = explainer_methods
        self.explainer_methods_kwargs = explainer_methods_kwargs
        self.explainer_metrics = explainer_metrics
        self.explainer_metrics_kwargs = explainer_metrics_kwargs
        cleanup()

    def set_client_state(self):
        log(DEBUG, self.client_state)
        if "model-transfer-sizes" not in self.client_state.metrics_records:
            model_transfer_sizes_metric = MetricsRecord({"sizes": []})
            self.client_state.metrics_records["model-transfer-sizes"] = model_transfer_sizes_metric

    def fit(self, ins: FitIns) -> FitRes:
        log(INFO, f"[Client {self.partition_id}] fit, config: {ins.config}")
        server_round = int(ins.config["server_round"])
        model_path = Path(RESULT_PATH / f"local.client.{self.partition_id}.round.{server_round}.model.pth")

        parameters_original = ins.parameters
        ndarrays_original = parameters_to_ndarrays(parameters_original)
        set_weights(self.net, ndarrays_original)
        train_loss = train(self.net, self.trainloader, self.local_epochs, self.device)
        ndarrays_updated = get_weights(self.net)
        self.client_state.metrics_records["model-transfer-sizes"]["sizes"].append(
            sum([x.nbytes for x in ndarrays_updated])
        )
        parameters_updated = ndarrays_to_parameters(ndarrays_updated)
        valloader = load_validation_data(self.num_partitions)
        self.net.eval()
        if self.explainer_methods:
            for method in self.explainer_methods:
                # Generate Explanations
                log(
                    INFO,
                    f"[Client: {self.partition_id}] explanation={method}, in Round {server_round}",
                )

                explainer = Explainer.create_explainer(method, **self.explainer_methods_kwargs.get(method, {}))
                if self.store_explanations:
                    explanation_path = Path(
                        RESULT_PATH / f"local.client.{self.partition_id}.round.{server_round}.{method}"
                    )
                    explanation = explainer.explain(self.net, valloader, self.device, timeit=True)
                    explanation.save(explanation_path, True)

                # Explainer metrics
                if self.explainer_metrics:
                    for metric in self.explainer_metrics:
                        self._calculate_metric(metric, explainer, server_round, valloader)
                del explainer
                cleanup()

        val_labels, val_predictions = test_validation_prediction(self.net, valloader, self.device)
        self._save_validation_results(val_labels, val_predictions, server_round)

        if self.store_model:
            save_model(self.net, model_path)

        val_loss = accuracy_score(val_labels, np.argmax(val_predictions, 1))
        #  -- End explanations
        del valloader, val_predictions, val_labels, self.net
        status = Status(code=Code.OK, message="Success")
        cleanup()

        return FitRes(
            status=status,
            parameters=parameters_updated,
            num_examples=len(self.trainloader),
            metrics={"train_loss": train_loss, "val_loss": val_loss},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        log(INFO, f"[Client {self.partition_id}] evaluate, config: {ins.config}")
        # Deserialize parameters to NumPy ndarray's
        parameters_original = ins.parameters
        ndarrays_original = parameters_to_ndarrays(parameters_original)

        set_weights(self.net, ndarrays_original)
        loss, accuracy = test(self.net, self.valloader, self.device)
        log(
            INFO,
            f"[Client {self.partition_id}] evaluation loss: {loss:.6f}; accuracy: {accuracy:.6f}",
        )
        del self.net
        cleanup()

        # Build and return response
        status = Status(code=Code.OK, message="Success")
        log(INFO, f"[Client {self.partition_id}] accuracy: {float(accuracy)}")
        return EvaluateRes(
            status=status,
            loss=float(loss),
            num_examples=len(self.valloader),
            metrics={"accuracy": float(accuracy)},
        )

    def _save_validation_results(self, val_labels, val_predictions, server_round: int):
        np.savez_compressed(
            RESULT_PATH / f"local.client.{self.partition_id}.round.{server_round}.validation",
            val_labels=val_labels,
            val_predictions=val_predictions,
        )

    def _calculate_metric(
        self,
        metric: ExplainerMetrics,
        explainer: Explainer,
        server_round: int,
        valloader,
    ):
        log(
            INFO,
            f"[Client: {self.partition_id}] metric={metric}, in Round {server_round}",
        )
        metrics_kwargs = self.explainer_metrics_kwargs.get(metric, {})
        metric_instance = Metric(self.net, self.device, explainer)
        metric_result = metric_instance.score(metric, valloader, one_per_class=True, **metrics_kwargs)
        log(
            DEBUG,
            f"[Client: {self.partition_id}] metric={metric}, in Round {server_round}, Result: {metric_result}",
        )
        metric_instance.save_last(
            RESULT_PATH
            / f"local.client.{self.partition_id}.round.{server_round}.{metric}.{explainer._get_explainer_method()}",
        )
        del metric_instance

    def get_parameters(self, ins: GetParametersIns) -> GetParametersRes:
        log(INFO, f"[Client {self.partition_id}] get_parameters")

        # Get parameters as a list of NumPy ndarray's
        ndarrays: List[np.ndarray] = get_weights(self.net)

        # Serialize ndarray's into a Parameters object
        parameters = ndarrays_to_parameters(ndarrays)

        # Build and return response
        status = Status(code=Code.OK, message="Success")
        return GetParametersRes(
            status=status,
            parameters=parameters,
        )


def client_fn(context: Context):
    net = get_model()
    return FlowerClient(
        context,
        net,
        device,
        explainer_methods,
        explainer_methods_kwargs,
        explainer_metrics,
        explainer_metrics_kwargs,
    ).to_client()


# Flower ClientApp
app = ClientApp(
    dummy_client_fn,
)
