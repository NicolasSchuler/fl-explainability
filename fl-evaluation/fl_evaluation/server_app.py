from flwr.common import Context, ndarrays_to_parameters, NDArrays, Scalar, log
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from typing import Dict, Optional, Tuple
from fl_evaluation.task import (
    Net,
    get_weights,
    load_data_global,
    calc_attribution,
    set_weights,
    test_validation_accuracy,
    DEVICE,
)
from logging import INFO
import os
import numpy as np


def get_evaluate_fn(context: Context):
    def evaluate_fn(
        server_round: int, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        log(INFO, f"Evaluate Global Model Round: {server_round}")
        net = Net()
        set_weights(net, parameters)
        net = net.to(DEVICE)
        dataloader = load_data_global(
            int(context.run_config["num-supernodes"]),
            int(context.run_config["batch-size"]),
        )

        attribution, test_images, attribution_predictions = calc_attribution(
            net, dataloader
        )

        result, result_probabilities = test_validation_accuracy(net, dataloader)
        accuracy = 100*sum([1 if true_label == prediction else 0 for true_label, prediction in result]) / len(result)
        log(INFO, f"Accuracy Global on validation data: {accuracy}")
        np.savez_compressed(
            os.getcwd()
            + f"/results/experiment-1/attribution-global-{server_round}.npz",
            attribution=attribution,
            test_images=test_images,
            attribution_predictions=attribution_predictions,
            result=result,
            result_probabilities=result_probabilities
        )
        log(INFO, f"Wrote global evaluation data for Round: {server_round}")
        del net

    return evaluate_fn


def server_fn(context: Context):
    # Read from config
    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_fit = float(context.run_config["fraction-fit"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    min_evaluate_clients = int(context.run_config["min-evaluate-clients"])

    # Initialize model parameters
    ndarrays = get_weights(Net())
    parameters = ndarrays_to_parameters(ndarrays)

    # Define strategy
    strategy = FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_available_clients=min_evaluate_clients,
        initial_parameters=parameters,
        evaluate_fn=get_evaluate_fn(context),
    )
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


# Create ServerApp
app = ServerApp(server_fn=server_fn)
