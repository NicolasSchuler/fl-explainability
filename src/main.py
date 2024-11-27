import flwr as fl
from dataset import load_datasets
from client import generate_client_fn
import random
import numpy as np
import torch

def get_evaluate_fn(context: Context):
    def evaluate_fn(
        server_round: int, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        log(INFO, f"Evaluate Global Model Round: {server_round}")
        net = Net()
        set_weights(net, parameters)
        net = net.to(DEVICE)
        print(context)
        dataloader = load_data_global(
            int(context.run_config["num-supernodes"]),
            int(context.run_config["batch-size"]),
        )

        attribution, test_images, attribution_predictions = calc_attribution(
            net, dataloader
        )
        correct_pred, total_pred, result = test_class_accuracy(net, dataloader)
        np.savez_compressed(
            os.getcwd()
            + f"/results/experiment-1/attribution-global-{server_round}.npz",
            attribution=attribution,
            test_images=test_images,
            attribution_predictions=attribution_predictions,
            correct_pred=correct_pred,
            total_pred=total_pred,
            result=result,
        )

    return evaluate_fn

def main():
    device = "cuda"
    num_clients = 10
    num_rounds=10
    batch_size=128
    seed = 42
    # set fixed seed
    random.seed(seed)
    np.random.seed(seed+1)
    torch.manual_seed(seed+2)

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=num_clients,
        fraction_evaluate=1.0,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
    )

    history = fl.simulation.start_simulation(
        client_fn=generate_client_fn(device=device,num_partitions=num_clients,batch_size=batch_size),
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={
            "num_cpus": 1.0,
            "num_gpus": 0.1,    # `num_gpus` is a ratio indicating the portion of gpu memory that a client needs.
        },
        ray_init_args = { "ignore_reinit_error": True, "include_dashboard": True}

    )
    print(history)

if __name__ == "__main__":
    main()