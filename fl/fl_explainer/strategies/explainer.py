import copy
from logging import DEBUG, INFO
from typing import Callable, Dict, List, Optional, Type, Union

from fl_explainer.strategies.optimize import FedXAI
from flwr.common.differential_privacy import add_gaussian_noise_to_params, compute_clip_model_update, compute_stdv
import numpy as np
from pandas import Int64Dtype
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score
import torch
from flwr.common import (
    ConfigsRecord,
    Context,
    EvaluateIns,
    FitIns,
    FitRes,
    Parameters,
    Scalar,
    log,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerAppComponents, ServerConfig
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import (
    DifferentialPrivacyClientSideAdaptiveClipping,
    DifferentialPrivacyClientSideFixedClipping,
    DifferentialPrivacyServerSideAdaptiveClipping,
    FedAvg,
    FedAvgM,
    FedMedian,
    FedOpt,
    FedProx,
    FedTrimmedAvg,
    Krum,
    Strategy,
)
from flwr.server.strategy.dp_fixed_clipping import DifferentialPrivacyServerSideFixedClipping

from fl_explainer.common import ExplainerMethods, ExplainerMetrics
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
    load_fds,
    load_validation_data,
    set_weights,
    test_validation_prediction,
)
from fl_explainer.utils import cleanup, save_model
from fl_explainer.xai.explainer import Explainer


def generate_explainer_strategy(adapted_strategy: Type[Strategy]):
    class ExplainerStrategy(adapted_strategy):
        def __init__(self, *pos_args, **kwargs):
            self.context: Context = kwargs.pop("context")
            self.explainer_methods: List[ExplainerMethods] = kwargs.pop("explainer_methods", [])
            self.explainer_methods_kwargs: Dict[ExplainerMethods, Dict] = kwargs.pop("explainer_methods_kwargs", {})
            self.batch_size = int(self.context.run_config["batch-size"])
            self.store_model: bool = bool(self.context.run_config["save-global-model"])
            self.store_explanations = bool(self.context.run_config["store-global-explanations"])
            self.explainer_metrics: List[ExplainerMetrics] = kwargs.pop("explainer_metrics", [])
            self.explainer_metrics_kwargs: Dict[ExplainerMethods, Dict] = kwargs.pop("explainer_metrics_kwargs", {})
            self.model_fn: Callable = kwargs.pop("model_fn")
            self.device: torch.device = kwargs.pop("device")
            self.number_partitions: Union[int, None] = None
            self.fds = kwargs.pop("fds")
            self.run_id = self.context.run_id
            self.partitioner = str(self.context.run_config["partitioner"])
            self.alpha = float(self.context.run_config["alpha"])
            self.initial_parameters = kwargs["initial_parameters"]
            self.net = self.model_fn()
            self.net.to(self.device)
            self.explanations = {}
            self.dp = kwargs.pop("dp")
            self.dp_config = kwargs.pop("dp_config")
            self.strategy = self
            super().__init__(*pos_args, **kwargs)

        def evaluate(self, server_round, parameters):
            log(INFO, f"[ROUND {server_round}] Evaluate Global Model")
            model_path = BASE_PATH / f"experiment-{self.run_id}/global.round.{server_round}.model.safetensors"
            parameters_ndarrays = parameters_to_ndarrays(parameters)
            set_weights(self.net, parameters_ndarrays)
            self.net.eval()
            # Don't evaluate first two rounds
            if server_round > 1:
                # Load model
                num_clients = int(self.context.state.configs_records["config"]["num-clients"])  # pyright: ignore[reportArgumentType]
                # Start evaluation on validation set
                if self.fds is None:
                    self.fds = load_fds(num_clients, partitioner_str=self.partitioner, alpha=self.alpha)
                valloader = load_validation_data(self.fds)
                val_labels, val_predictions = test_validation_prediction(
                    self.net, valloader, self.device, self.batch_size
                )
                val_loss = accuracy_score(val_labels, np.argmax(val_predictions, 1))
                log(INFO, f"Validation Loss: {val_loss}")
                self._save_validation_results(val_labels, val_predictions, server_round)

                if self.explainer_methods:
                    for method in self.explainer_methods:
                        log(INFO, f"[Global] evaluate, explanation with: {method}, in Round {server_round}")
                        explainer = Explainer.create_explainer(method, **self.explainer_methods_kwargs.get(method, {}))
                        if self.store_explanations:
                            explanation_path = (
                                BASE_PATH / f"experiment-{self.run_id}/global.round.{server_round}.{method}"
                            )
                            explanation = explainer.explain(self.net, valloader, self.device, timeit=True)
                            self.explanations[server_round] = explanation
                            explanation.save(explanation_path, True)
                        if self.explainer_metrics:
                            for metric in self.explainer_metrics:
                                self._calculate_metric(self.net, metric, explainer, server_round, valloader)
                        cleanup()

                if self.store_model:
                    save_model(self.net, model_path)
                # Make sure to delete objects
                del valloader, val_predictions, val_labels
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
            eval_ins = super().configure_evaluate(server_round, parameters, client_manager)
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
            self.initial_parameters = parameters
            self._set_number_clients(client_manager.num_available())
            decay = self._calculate_decay(server_round)
            fit_ins = super().configure_fit(server_round, parameters, client_manager)
            for _, ins in fit_ins:
                ins.config.update({"server_round": server_round})
                ins.config.update({"weight_decay": 0})
            return fit_ins

        def _calculate_decay(self, server_round):
            if len(self.explanations) < 2:
                return 0
            else:
                ex_new = self.explanations[server_round - 1]
                ex_old = self.explanations[server_round - 2]

                cors = []
                for i in range(10):
                    im0 = ex_new.attribution[i]
                    im1 = ex_old.attribution[i]
                    cors.append(spearmanr(im0, im1, axis=None).statistic)
                return float(1 - np.mean(cors)) / 100

        def _save_validation_results(self, val_labels, val_predictions, server_round):
            np.savez_compressed(
                BASE_PATH / f"experiment-{self.run_id}/global.round.{server_round}.validation",
                val_labels=val_labels,
                val_predictions=val_predictions,
            )

        def _calculate_metric(self, net, metric, explainer: Explainer, server_round, valloader):
            log(
                INFO,
                f"[Global] metric={metric}, in Round {server_round}",
            )
            metrics_kwargs = self.explainer_metrics_kwargs.get(metric, {})
            metric_instance = Metric(net, self.device, explainer)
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

        def initialize_parameters(self, client_manager: ClientManager) -> Optional[Parameters]:
            return self.initial_parameters

        def aggregate_fit(
            self,
            server_round: int,
            results: list[tuple[ClientProxy, FitRes]],
            failures: list[Union[tuple[ClientProxy, FitRes], BaseException]],
        ) -> tuple[Optional[Parameters], dict[str, Scalar]]:
            # TODO: Adaptive Clipping Support
            if self.dp == "ServerSideFixedClipping" or self.dp == "ClientSideFixedClipping":
                if failures:
                    return None, {}

                if "ServerSideFixedClipping":
                    cur_params = get_weights(self.net)

                    for _, res in results:
                        params = parameters_to_ndarrays(res.parameters)
                        # Compute and clip update
                        updates = [np.subtract(x, y) for (x, y) in zip(params, cur_params)]

                        for idx, _ in enumerate(updates):
                            updates[idx] = updates[idx] * min(
                                1, self.dp_config["clipping_norm"] / np.linalg.norm(updates[idx])
                            )

                        for i, _ in enumerate(cur_params):
                            params[i] = cur_params[i] + updates[i]

                        log(
                            INFO,
                            "aggregate_fit: parameters are clipped by value: %.4f.",
                            self.dp_config["clipping_norm"],
                        )
                        # Convert back to parameters
                        res.parameters = ndarrays_to_parameters(params)

                # Pass the new parameters for aggregation
                aggregated_params, metrics = super().aggregate_fit(server_round, results, failures)

                # Add Gaussian Noise
                set_weights(self.net, parameters_to_ndarrays(aggregated_params))
                std = float(
                    (self.dp_config["noise_multiplier"] * self.dp_config["clipping_norm"])
                    / self.dp_config["num_sampled_clients"]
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
                aggregated_params = ndarrays_to_parameters(get_weights(self.net))
                log(
                    INFO,
                    "aggregate_fit: central DP noise with %.4f stdev added",
                    compute_stdv(
                        self.dp_config["noise_multiplier"],
                        self.dp_config["clipping_norm"],
                        self.dp_config["num_sampled_clients"],
                    ),
                )

                return aggregated_params, metrics
            else:
                return super().aggregate_fit(server_round, results, failures)

    return ExplainerStrategy


@staticmethod
def explainer_server_fn(context: Context, fds=None, algorithm: str = "FedAvg", dp: Optional[str] = None):
    # Read from config
    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_fit = float(context.run_config["fraction-fit"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    min_available_clients = int(context.run_config["min-available-clients"])

    # Initialize model parameters
    ndarrays = get_weights(get_model())
    parameters = ndarrays_to_parameters(ndarrays)
    run_id = context.run_id

    config = {}
    base_strategy = None
    # Choose FL-Algorithm
    match algorithm:
        case "FedAvg":
            base_strategy = FedAvg
        case "FedProx":
            base_strategy = FedProx
            config["proximal_mu"] = context.run_config.pop("proximal_mu", 1.0)
        case "FedOpt":
            base_strategy = FedOpt
            config["beta_1"] = float(context.run_config["beta_1"])
            config["beta_2"] = float(context.run_config["beta_2"])
            config["eta"] = float(context.run_config["eta"])
            config["tau"] = float(context.run_config["tau"])
            config["eta_l"] = float(context.run_config["eta_l"])
        case "FedAvgM":
            base_strategy = FedAvgM
            config["server_momentum"] = float(context.run_config["server_momentum"])
            config["server_learning_rate"] = float(context.run_config["server_learning_rate"])
        case "FedMedian":
            base_strategy = FedMedian
        case "FedTrimmedAvg":
            base_strategy = FedTrimmedAvg
            config["beta"] = float(context.run_config["beta"])
        case "Krum":
            base_strategy = Krum
            config["num_malicious_clients"] = int(context.run_config["num_malicious_clients"])
            config["num_clients_to_keep"] = int(context.run_config["num_clients_to_keep"])
        case "FedXAI":
            base_strategy = FedXAI
            config["run_id"] = run_id
            config["distance"] = str(context.run_config["distance"])

    dp_config = {}
    match dp:
        case "ClientSideAdaptiveClipping" | "ServerSideAdaptiveClipping":
            dp_config["noise_multiplier"] = float(context.run_config["noise_multiplier"])
            dp_config["num_sampled_clients"] = min_available_clients
            dp_config["initial_clipping_norm"] = float(context.run_config["initial_clipping_norm"])
            dp_config["target_clipped_quantile"] = float(context.run_config["target_clipped_quantile"])
            dp_config["clip_norm_lr"] = float(context.run_config["clip_norm_lr"])
            dp_config["clipped_count_stddev"] = float(context.run_config["clipped_count_stddev"])
            # if dp == "ClientSideAdaptiveClipping":
            #     strategy = DifferentialPrivacyClientSideAdaptiveClipping(strategy, **dp_config)
            # else:
            #     strategy = DifferentialPrivacyServerSideAdaptiveClipping(strategy, **dp_config)
        case "ClientSideFixedClipping" | "ServerSideFixedClipping":
            dp_config["noise_multiplier"] = float(context.run_config["noise_multiplier"])
            dp_config["clipping_norm"] = float(context.run_config["clipping_norm"])
            dp_config["num_sampled_clients"] = min_available_clients
        case None:
            # do nothing
            pass
        case _:
            raise ValueError("Differential Privacy method not recognized")

    ExplainerStrategy = generate_explainer_strategy(base_strategy)  # type: ignore
    strategy = ExplainerStrategy(
        context=context,
        model_fn=get_model,
        device=device,
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_available_clients=min_available_clients,
        initial_parameters=parameters,
        explainer_methods=explainer_methods,
        explainer_methods_kwargs=explainer_methods_kwargs,
        explainer_metrics=explainer_metrics,
        explainer_metrics_kwargs=explainer_metrics_kwargs,
        **config,
        fds=fds,
        dp=dp,
        dp_config=dp_config,
    )  # type: ignore

    config = ServerConfig(num_rounds=num_rounds, round_timeout=None)

    return ServerAppComponents(strategy=strategy, config=config)
