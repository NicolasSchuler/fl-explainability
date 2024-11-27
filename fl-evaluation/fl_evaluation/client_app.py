import torch

from flwr.client import ClientApp, Client
from flwr.common import (
    Context,
    FitIns,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
    Status,
    FitRes,
    Code,
    EvaluateIns,
    EvaluateRes,
    GetParametersIns,
    GetParametersRes,
)
from fl_evaluation.task import Net, load_data, test, train, get_weights, set_weights
from typing import List
import numpy as np
from logging import INFO
from flwr.common.logger import log


class FlowerClient(Client):
    def __init__(self, context, partition_id, net, trainloader, valloader):
        self.client_state = context.state
        self.partition_id = partition_id
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.local_epochs = context.run_config["local-epochs"]
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device)

    def fit(self, ins: FitIns):
        print(f"[Client {self.partition_id}] fit, config: {ins.config}")

        parameters_original = ins.parameters
        ndarrays_original = parameters_to_ndarrays(parameters_original)

        set_weights(self.net, ndarrays_original)
        train_loss = train(self.net, self.trainloader, self.local_epochs)
        ndarrays_updated = get_weights(self.net)

        parameters_updated = ndarrays_to_parameters(ndarrays_updated)

        status = Status(code=Code.OK, message="Success")

        return FitRes(
            status=status,
            parameters=parameters_updated,
            num_examples=len(self.trainloader),
            metrics={"train_loss": train_loss},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        print(f"[Client {self.partition_id}] evaluate, config: {ins.config}")

        # Deserialize parameters to NumPy ndarray's
        parameters_original = ins.parameters
        ndarrays_original = parameters_to_ndarrays(parameters_original)

        set_weights(self.net, ndarrays_original)
        loss, accuracy = test(self.net, self.valloader)

        # Build and return response
        status = Status(code=Code.OK, message="Success")
        log(INFO, f"[Client {self.partition_id}] accuracy: {float(accuracy)}")
        return EvaluateRes(
            status=status,
            loss=float(loss),
            num_examples=len(self.valloader),
            metrics={"accuracy": float(accuracy)},
        )

    def get_parameters(self, ins: GetParametersIns) -> GetParametersRes:
        print(f"[Client {self.partition_id}] get_parameters")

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
    net = Net()
    print(context)
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    batch_size = int(context.run_config["batch-size"])
    trainloader, valloader = load_data(partition_id, num_partitions, batch_size)

    return FlowerClient(context, partition_id, net, trainloader, valloader)


# Flower ClientApp
app = ClientApp(
    client_fn,
)
