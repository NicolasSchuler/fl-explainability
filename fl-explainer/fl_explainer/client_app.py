from logging import INFO
from typing import List

import numpy as np
from pandas.core.generic import Expanding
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
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.logger import log

from fl_explainer.common import RESULT_PATH, ExplainerMethod, cleanup, free_cuda
from fl_explainer.explainer import Explainer
from fl_explainer.task import (
    get_weights,
    load_data,
    load_validation_data,
    set_weights,
    test,
    test_validation_prediction,
    train,
    get_model,
)


class FlowerClient(Client):
    def __init__(self, context, net, explainer_methods):
        self.device: torch.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.client_state = context.state
        self.net = net
        self.partition_id = context.node_config["partition-id"]
        self.num_partitions = context.node_config["num-partitions"]
        self.local_epochs = context.run_config["local-epochs"]
        self.batch_size = context.run_config["batch-size"]
        self.trainloader, self.valloader = load_data(
            self.partition_id, self.num_partitions, self.batch_size
        )
        self.net.to(self.device)
        self.explainer_methods = explainer_methods

    def fit(self, ins: FitIns):
        log(INFO, f"[Client {self.partition_id}] fit, config: {ins.config}")

        parameters_original = ins.parameters
        ndarrays_original = parameters_to_ndarrays(parameters_original)

        set_weights(self.net, ndarrays_original)
        train_loss = train(self.net, self.trainloader, self.local_epochs, self.device)
        ndarrays_updated = get_weights(self.net)

        parameters_updated = ndarrays_to_parameters(ndarrays_updated)

        status = Status(code=Code.OK, message="Success")
        del self.net

        return FitRes(
            status=status,
            parameters=parameters_updated,
            num_examples=len(self.trainloader),
            metrics={"train_loss": train_loss},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        log(INFO, f"[Client {self.partition_id}] evaluate, config: {ins.config}")
        server_round = ins.config["server_round"]
        # Deserialize parameters to NumPy ndarray's
        parameters_original = ins.parameters
        ndarrays_original = parameters_to_ndarrays(parameters_original)

        set_weights(self.net, ndarrays_original)
        # TODO: Fix double evaluation here
        loss, accuracy = test(self.net, self.valloader, self.device)

        torch.save(
            self.net.state_dict(),
            RESULT_PATH + f"model.client.{self.partition_id}.{server_round}.pth",
        )
        log(
            INFO,
            f"[Client {self.partition_id}] evaluation loss: {loss:.6f}; accuracy: {accuracy:.6f}",
        )
        valloader = load_validation_data(self.num_partitions)
        if self.explainer_methods:
            for method in self.explainer_methods:
                # Generate Explanations
                log(
                    INFO,
                    f"Generate Local Explanation for Client: {self.partition_id} in Round {server_round} with {method}",
                )
                explainer = Explainer.create_explainer(method)
                explanation = explainer.explain(self.net, valloader, self.device)
                explainer.save_explanation(
                    RESULT_PATH
                    + f"{method}.local.client.{self.partition_id}.round.{server_round}",
                    explanation,  # pyright: ignore[reportArgumentType]
                )
                del explainer
        val_labels, val_predictions = test_validation_prediction(
            self.net, valloader, self.device
        )
        np.savez_compressed(
            RESULT_PATH
            + f"validation.local.client.{self.partition_id}.round.{server_round}",
            val_labels=val_labels,
            val_predictions=val_predictions,
        )
        #  -- End explanations
        del valloader, val_predictions, val_labels, self.net
        # Build and return response
        status = Status(code=Code.OK, message="Success")
        log(INFO, f"[Client {self.partition_id}] accuracy: {float(accuracy)}")

        cleanup()
        return EvaluateRes(
            status=status,
            loss=float(loss),
            num_examples=len(self.valloader),
            metrics={"accuracy": float(accuracy)},
        )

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
    net = torch.compile(get_model())
    explainer_methods = [
        # ExplainerMethod.PYTORCH_GRAD_CAM,
        ExplainerMethod.SHAP_GRADIENT_EXPLAINER,
        ExplainerMethod.CAPTUM_DEEPLIFT_SHAP,
        ExplainerMethod.CAPTUM_SALIENCY,
    ]
    return FlowerClient(context, net, explainer_methods).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn,
)
