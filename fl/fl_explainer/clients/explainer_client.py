from logging import DEBUG, INFO
from collections.abc import Sized
from typing import Any, Callable, Dict, List, Optional, cast

import numpy as np
import ray
import torch
from flwr.client import Client
from flwr.common import (
    Code,
    Context,
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    GetParametersIns,
    GetParametersRes,
    NDArrays,
    Parameters,
    Scalar,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.differential_privacy import (
    compute_adaptive_clip_model_update,
)
from flwr.common.differential_privacy_constants import KEY_NORM_BIT
from flwr.common.logger import log
from flwr_datasets import FederatedDataset
from sklearn.metrics import accuracy_score

from fl_explainer.common import ClientMethods, ExplainerMethods, ExplainerMetrics
from fl_explainer.constants import BASE_PATH
from fl_explainer.metrics.metrics import Metric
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
    load_fds,
    load_validation_data,
    remove_padding_shm,
    set_weights,
    test,
    test_validation_prediction,
    train,
)
from fl_explainer.utils import gpu_stats, save_model
from fl_explainer.xai.explainer import Explainer


class FlowerClient(Client):
    def __init__(
        self,
        context: Context,
        device: torch.device,
        explainer_methods: List[ExplainerMethods],
        explainer_methods_kwargs: Dict[ExplainerMethods, Dict],
        explainer_metrics: List[ExplainerMetrics],
        explainer_metrics_kwargs: Dict[ExplainerMetrics, Dict],
        fds: Optional[FederatedDataset] = None,
        model_fn: Optional[Callable[[], torch.nn.Module]] = None,
        model: Optional[torch.nn.Module] = None,
    ):
        self.device = device
        self.context = context
        self.client_state = self.context.state
        if model_fn:
            self.net = model_fn()
        elif model:
            self.net = model
        else:
            raise ValueError("You need to specify a model to be used")

        self.partition_id = int(self.context.node_config["partition-id"])
        self.num_partitions = int(self.context.node_config["num-partitions"])

        self.local_epochs = int(self.context.run_config["local-epochs"])
        self.batch_size = int(self.context.run_config["batch-size"])
        self.store_model = bool(self.context.run_config["save-client-model"])
        self.store_explanations = bool(self.context.run_config["store-client-explanations"])
        self.run_id = self.context.run_id
        self.partitioner_str = str(self.context.run_config["partitioner"])
        self.alpha = float(self.context.run_config["alpha"])

        if fds is None:
            self.fds = load_fds(self.num_partitions, partitioner_str=self.partitioner_str, alpha=self.alpha)
        else:
            self.fds = fds
        self.trainloader, self.valloader = load_data(
            self.partition_id, self.batch_size, self.fds, BASE_PATH / f"experiment-{self.run_id}"
        )
        self.net.to(self.device)
        self.explainer_methods = explainer_methods
        self.explainer_methods_kwargs = explainer_methods_kwargs
        self.explainer_metrics = explainer_metrics
        self.explainer_metrics_kwargs = explainer_metrics_kwargs

    @gpu_stats(device=device)
    def fit(self, ins: FitIns) -> FitRes:
        server_round = int(ins.config["server_round"])
        metrics: dict[str, Scalar] = {"train_loss": 0.0, "val_loss": 0.0}
        log(INFO, f"[Client {self.partition_id}] fit, config: {ins.config}")
        model_path = (
            BASE_PATH / f"experiment-{self.run_id}/local.client.{self.partition_id}.round.{server_round}.model.pth"
        )
        params = self._get_params(ins)
        set_weights(self.net, params)
        weight_decay = 0
        if "weight_decay" in ins.config:
            weight_decay = float(ins.config["weight_decay"])
            log(INFO, f"Use weight_decay: {weight_decay}")

        if "semaphore" in self.context.node_config:
            semaphore = cast(Any, self.context.node_config.pop("semaphore"))
            semaphore.acquire()  # type: ignore
            train_loss = train(
                self.net,
                self.trainloader,
                self.local_epochs,
                self.device,
                weight_decay=weight_decay,
            )
            semaphore.release()  # type: ignore
        else:
            train_loss = train(self.net, self.trainloader, self.local_epochs, self.device)

        valloader = load_validation_data(self.fds)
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
                    explanation_path = (
                        BASE_PATH
                        / f"experiment-{self.run_id}/local.client.{self.partition_id}.round.{server_round}.{method}"
                    )
                    explanation = explainer.explain(self.net, valloader, self.device, timeit=True)
                    explanation.save(explanation_path, True)

                # Explainer metrics
                if self.explainer_metrics:
                    for metric in self.explainer_metrics:
                        self._calculate_metric(metric, explainer, server_round, valloader)
                del explainer

        val_labels, val_predictions = test_validation_prediction(self.net, valloader, self.device, self.batch_size)
        self._save_validation_results(val_labels, val_predictions, server_round)

        if self.store_model:
            save_model(self.net, model_path)
        # Perform Differential Privacy -> if after
        self._differential_privacy(self._get_params(ins), get_weights(self.net), ins.config, metrics, False)
        val_loss = accuracy_score(val_labels, np.argmax(val_predictions, 1))
        status = Status(code=Code.OK, message="Success")
        ndarrays_updated = get_weights(self.net)
        parameters_updated = ndarrays_to_parameters(ndarrays_updated)
        metrics["train_loss"] = train_loss
        metrics["val_loss"] = val_loss

        # if self.partition_id in [5]:
        #     # Over-reporting
        #     num_examples = math.ceil(len(self.trainloader) * 2)
        # else:
        # if self.partition_id in [5, 6, 7, 8]:
        #     pyt = PyTorchModel(self.net, device=str(self.device))
        #     gen = pyt.get_random_layer_generator(seed=SEED)
        #     *_, last = gen
        #     _name, m = last
        #     ndarrays_updated = get_weights(m)
        #     parameters_updated = ndarrays_to_parameters(ndarrays_updated)
        # else:
        #     pass
        num_examples = len(cast(Sized, self.trainloader.dataset))
        return FitRes(status=status, parameters=parameters_updated, num_examples=num_examples, metrics=metrics)

    @gpu_stats(device=device)
    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        log(INFO, f"[Client {self.partition_id}] evaluate, config: {ins.config}")
        # Deserialize parameters to NumPy ndarray's
        params = self._get_params(ins)

        set_weights(self.net, params)
        loss, accuracy = test(self.net, self.valloader, self.device)
        log(
            INFO,
            f"[Client {self.partition_id}] evaluation loss: {loss:.6f}; accuracy: {accuracy:.6f}",
        )

        # Build and return response
        status = Status(code=Code.OK, message="Success")
        log(INFO, f"[Client {self.partition_id}] accuracy: {accuracy}")
        return EvaluateRes(
            status=status,
            loss=loss,
            num_examples=len(cast(Sized, self.valloader.dataset)),
            metrics={"accuracy": accuracy},
        )
        # DO NOTHING HERE
        # return EvaluateRes(status=Status(code=Code.OK, message="Success"), loss=1, num_examples=1, metrics={})

    def _save_validation_results(self, val_labels, val_predictions, server_round: int):
        np.savez_compressed(
            BASE_PATH / f"experiment-{self.run_id}/local.client.{self.partition_id}.round.{server_round}.validation",
            val_labels=val_labels,
            val_predictions=val_predictions,
        )

    def _differential_privacy(self, server_to_client_params, client_to_server_params, config, metrics, before):
        if "dp" in config:
            log(INFO, "Performing Differential Privacy")
            if config["dp.mode"] == "adaptive":
                norm_bit = compute_adaptive_clip_model_update(
                    client_to_server_params, server_to_client_params, float(config["dp.clipping_norm"])
                )
                metrics[KEY_NORM_BIT] = norm_bit
            elif config["dp.mode"] == "fixed":
                updates = [np.subtract(x, y) for (x, y) in zip(client_to_server_params, server_to_client_params)]
                for idx, _ in enumerate(updates):
                    updates[idx] = updates[idx] * min(1, config["dp.clipping_norm"] / np.linalg.norm(updates[idx]))

                for idx, _ in enumerate(client_to_server_params):
                    client_to_server_params[idx] = np.array(server_to_client_params[idx] + updates[idx])

                set_weights(self.net, client_to_server_params)
                std = float(
                    config["dp.sensitivity"] * np.sqrt(2 * np.log(1.25 / config["dp.delta"])) / config["dp.epsilon"]
                )

                with torch.no_grad():
                    for name, param in self.net.named_parameters():
                        noise = (torch.randn(param.size()) * std).to(self.device)
                        # param.add_(noise)
                        if "block" in name:
                            # DO NOTHING!
                            pass
                        elif "classifier" in name:
                            # DO NOTHING!
                            pass
                        elif "bias" in name:
                            param.add_(noise)

                        elif "fc" in name:
                            param.add_(noise)
                        elif "features.0" in name:
                            param.add_(noise)
                        elif "features.7" in name:
                            param.add_(noise)
                        else:
                            raise ValueError("Unprocessed Layer")
                noise_value = (
                    float(config["dp.sensitivity"])
                    * np.sqrt(2 * np.log(1.25 / float(config["dp.delta"])))
                    / float(config["dp.epsilon"])
                )

                log(INFO, f"Local Differential Privacy Noise applied with: {noise_value}")
        else:
            log(DEBUG, "Skipped performing Differential Privacy")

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
        metric_result = metric_instance.score(
            metric, valloader, one_per_class=True, batch_size=self.batch_size, **metrics_kwargs
        )
        log(
            DEBUG,
            f"[Client: {self.partition_id}] metric={metric}, in Round {server_round}, Result: {metric_result}",
        )
        metric_instance.save_last(
            BASE_PATH
            / f"experiment-{self.run_id}/local.client.{self.partition_id}.round.{server_round}.{metric}.{explainer._get_explainer_method()}",
        )
        del metric_instance

    def _get_params(self, ins: EvaluateIns | FitIns) -> NDArrays:
        match ins.parameters.tensor_type:
            case "padded.numpy.ndarray":
                return parameters_to_ndarrays(remove_padding_shm(ins))
            case "ray.store":
                params_tensors = ray.get(cast(ray.ObjectRef, ins.parameters.tensors))
                # delete reference
                del ins.parameters.tensors
                params = Parameters(
                    tensors=cast(list[bytes], params_tensors),
                    tensor_type="numpy.ndarray",
                )
                ins.parameters = params
                return parameters_to_ndarrays(params)
            case "numpy.ndarray":
                ndarrays_original = parameters_to_ndarrays(ins.parameters)
                return ndarrays_original
            case _:
                raise ValueError("paremeters.tensor_type not recognized")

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


def client_fn(
    context: Context, *args, method: Optional[ClientMethods] = None, fds: Optional[FederatedDataset] = None, **kwargs
) -> tuple[FitRes | EvaluateRes | GetParametersRes, Context] | Client:
    enable_client_explanations = bool(context.run_config.get("store-client-explanations", False))
    enable_client_metrics = enable_client_explanations and bool(context.run_config.get("compute-xai-metrics", True))

    client = FlowerClient(
        context,
        device,
        explainer_methods if enable_client_explanations else [],
        explainer_methods_kwargs if enable_client_explanations else {},
        explainer_metrics if enable_client_metrics else [],
        explainer_metrics_kwargs if enable_client_metrics else {},
        fds=fds,
        model_fn=get_model,
    ).to_client()
    if method is None:
        return client
    else:
        res = None
        match method:
            case ClientMethods.FIT:
                res = client.fit(*args)
            case ClientMethods.EVALUATE:
                res = client.evaluate(*args)
            case ClientMethods.GET_PARAMETERS:
                res = client.get_parameters(*args)
            case _:
                raise NotImplementedError
        client = None
        return res, context
