from logging import INFO
from pathlib import Path
from typing import List, Type, Union

import numpy as np
import torch
from flwr.common import (
    ConfigsRecord,
    Context,
    EvaluateIns,
    FitIns,
    Parameters,
    log,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg, Strategy

from fl_explainer.common import ExplainerMethods
from fl_explainer.constants import RESULT_PATH
from fl_explainer.explainer import Explainer
from fl_explainer.models import get_model
from fl_explainer.task import (
    get_weights,
    load_validation_data,
    set_weights,
    test_validation_prediction,
)
from fl_explainer.utils import cleanup, save_model


def generate_explainer_strategy(adapted_strategy: Type[Strategy]):
    class ExplainerStrategy(adapted_strategy):
        def __init__(self, *pos_args, **kwargs):
            self.context = kwargs.pop("context")
            self.explainer_methods: List[ExplainerMethods] = kwargs.pop(
                "explainer_methods", []
            )
            self.store_model = bool(self.context.run_config["save-global-model"])
            self.explainer_methods_kwargs = kwargs.pop("explainer_methods_kwargs", {})
            self.explainer_methods_metrics = kwargs.pop("explainer_methods_metrics", {})
            self.model = kwargs.pop("model")
            self.device: torch.device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )
            self.number_partitions: Union[int, None] = None
            super().__init__(*pos_args, **kwargs)

        def evaluate(self, server_round, parameters):
            log(INFO, f"[ROUND {server_round}] Evaluate Global Model")
            model_path = Path(RESULT_PATH / f"global.round.{server_round}.model.pth")
            parameters_ndarrays = parameters_to_ndarrays(parameters)
            # Don't evaluate first two rounds
            if server_round > 1:
                # Load model
                net = self.model()
                set_weights(net, parameters_ndarrays)
                net.to(self.device)  # pyright: ignore[reportFunctionMemberAccess]
                num_clients = int(
                    self.context.state.configs_records["config"]["num-clients"]
                )
                # Start evaluation
                valloader = load_validation_data(num_clients)

                if self.explainer_methods:
                    for method in self.explainer_methods:
                        log(INFO, f"[Global] evaluate, explanation with: {method}")
                        explanation_path = (
                            RESULT_PATH / f"global.round.{server_round}.{method}"
                        )
                        explainer = Explainer.create_explainer(
                            method, self.explainer_methods_kwargs.pop(method, {})
                        )
                        explanation = explainer.explain(net, valloader, self.device)
                        explanation.save(explanation_path, True)
                        cleanup()
                val_labels, val_predictions = test_validation_prediction(
                    net, valloader, self.device
                )
                np.savez_compressed(
                    RESULT_PATH / f"global.round.{server_round}.validation",
                    val_labels=val_labels,
                    val_predictions=val_predictions,
                )
                if self.store_model:
                    save_model(net, model_path)

                # Make sure to delete objects
                del valloader, val_predictions, val_labels, net
            cleanup()
            return None

        def _set_number_clients(self, num_clients: int):
            if "num-clients" not in self.context.state.configs_records:
                self.context.state.configs_records["config"] = ConfigsRecord()
            self.context.state.configs_records["config"]["num-clients"] = num_clients

        def configure_evaluate(
            self,
            server_round: int,
            parameters: Parameters,
            client_manager: ClientManager,
        ) -> list[tuple[ClientProxy, EvaluateIns]]:
            self._set_number_clients(client_manager.num_available())
            eval_ins = super().configure_evaluate(
                server_round, parameters, client_manager
            )
            # Pass server_round to clients
            for _, ins in eval_ins:
                ins.config.update({"server_round": server_round})
            return eval_ins

        def configure_fit(
            self,
            server_round: int,
            parameters: Parameters,
            client_manager: ClientManager,
        ) -> list[tuple[ClientProxy, FitIns]]:
            # Set number of clients
            self._set_number_clients(client_manager.num_available())
            return super().configure_fit(server_round, parameters, client_manager)

    return ExplainerStrategy


def server_fn(context: Context):
    # Read from config
    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_fit = float(context.run_config["fraction-fit"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    min_available_clients = int(context.run_config["min-available-clients"])

    # Initialize model parameters
    ndarrays = get_weights(get_model())
    parameters = ndarrays_to_parameters(ndarrays)

    ExplainerStrategy = generate_explainer_strategy(FedAvg)
    strategy = ExplainerStrategy(
        context=context,
        model=get_model,
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_available_clients=min_available_clients,
        initial_parameters=parameters,
        explainer_methods=[
            # ExplainerMethods.CAPTUM_SALIENCY,
            # ExplainerMethods.CAPTUM_DEEPLIFT_SHAP,
            # ExplainerMethods.SHAP_GRADIENT_EXPLAINER,
        ],
    )  # type: ignore
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


# Create ServerApp
app = ServerApp(server_fn=server_fn)
