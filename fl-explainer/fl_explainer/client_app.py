from functools import partial
from logging import INFO
from pathlib import Path
from typing import Dict, List

import numpy as np
import quantus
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

from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.constants import RESULT_PATH
from fl_explainer.explainer import Explainer
from fl_explainer.metrics import Metric
from fl_explainer.models import get_model
from fl_explainer.task import (
    get_weights,
    load_data,
    load_validation_data,
    set_weights,
    test,
    test_validation_prediction,
    train,
)
from fl_explainer.utils import cleanup, perturb_fn_random_noise, save_model


class FlowerClient(Client):
    def __init__(
        self,
        context: Context,
        net: torch.nn.Module,
        device: torch.device,
        explainer_methods: List[ExplainerMethods],
        explainer_metrics: List[ExplainerMetrics],
        explainer_metrics_kwargs: Dict[ExplainerMetrics, dict],
    ):
        self.device = device
        self.client_state = context.state
        self.net = net
        self.partition_id = int(context.node_config["partition-id"])
        self.num_partitions = int(context.node_config["num-partitions"])

        self.local_epochs = int(context.run_config["local-epochs"])
        self.batch_size = int(context.run_config["batch-size"])
        self.store_model = bool(context.run_config["save-client-model"])
        self.store_explanations = bool(context.run_config["store-explanations"])

        self.trainloader, self.valloader = load_data(
            self.partition_id, self.num_partitions, self.batch_size
        )
        self.net.to(self.device)
        self.explainer_methods = explainer_methods
        self.explainer_metrics = explainer_metrics
        self.explainer_metrics_kwargs = explainer_metrics_kwargs

    def fit(self, ins: FitIns) -> FitRes:
        log(INFO, f"[Client {self.partition_id}] fit, config: {ins.config}")

        parameters_original = ins.parameters
        ndarrays_original = parameters_to_ndarrays(parameters_original)

        set_weights(self.net, ndarrays_original)
        train_loss = train(self.net, self.trainloader, self.local_epochs, self.device)
        ndarrays_updated = get_weights(self.net)

        parameters_updated = ndarrays_to_parameters(ndarrays_updated)

        status = Status(code=Code.OK, message="Success")
        del self.net
        cleanup()

        return FitRes(
            status=status,
            parameters=parameters_updated,
            num_examples=len(self.trainloader),
            metrics={"train_loss": train_loss},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        log(INFO, f"[Client {self.partition_id}] evaluate, config: {ins.config}")
        server_round = int(ins.config["server_round"])
        model_path = Path(
            RESULT_PATH
            / f"local.client.{self.partition_id}.round.{server_round}.model.pth"
        )
        # Deserialize parameters to NumPy ndarray's
        parameters_original = ins.parameters
        ndarrays_original = parameters_to_ndarrays(parameters_original)

        set_weights(self.net, ndarrays_original)
        # TODO: Fix double evaluation here
        loss, accuracy = test(self.net, self.valloader, self.device)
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
                    f"[Client: {self.partition_id}] explanation={method}, in Round {server_round}",
                )

                explainer = Explainer.create_explainer(method)
                if self.store_explanations:
                    explanation_path = Path(
                        RESULT_PATH
                        / f"local.client.{self.partition_id}.round.{server_round}.{method}"
                    )
                    explanation = explainer.explain(self.net, valloader, self.device)
                    explanation.save(explanation_path, True)

                # Explainer metrics
                if self.explainer_metrics:
                    for metric in self.explainer_metrics:
                        self._calculate_metric(
                            metric, explainer, server_round, valloader
                        )
                cleanup()

        val_labels, val_predictions = test_validation_prediction(
            self.net, valloader, self.device
        )
        self._save_validation_results(val_labels, val_predictions, server_round)

        if self.store_model:
            save_model(self.net, model_path)

        #  -- End explanations
        del valloader, val_predictions, val_labels, self.net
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
            RESULT_PATH
            / f"local.client.{self.partition_id}.round.{server_round}.validation",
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
        metrics_kwargs = self.explainer_metrics_kwargs.pop(metric, {})
        metric_instance = Metric(self.net, self.device, explainer)
        metric_result = metric_instance.score(
            metric, valloader, one_per_class=True, **metrics_kwargs
        )
        log(
            INFO,
            f"[Client: {self.partition_id}] metric={metric}, in Round {server_round}, Result: {metric_result}",
        )
        metric_instance.save_last(
            RESULT_PATH
            / f"local.client.{self.partition_id}.round.{server_round}.{metric}",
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = get_model()
    explainer_methods: List[ExplainerMethods] = [
        ExplainerMethods.CAPTUM_SALIENCY,
        # ExplainerMethods.CAPTUM_DEEPLIFT_SHAP,
        # ExplainerMethods.CAPTUM_GRADIENT_SHAP,
        # ExplainerMethods.SHAP_GRADIENT_EXPLAINER,
        # ExplainerMethods.PYTORCH_GRAD_CAM,
        # ExplainerMethods.PYTORCH_GRAD_CAM_ELEMENTWISE,
        # ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS,
        # ExplainerMethods.PYTORCH_GRAD_CAM_X,
        # ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN,
        # ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN_GRAD,
        # ExplainerMethods.PYTORCH_GRAD_CAM_LAYER,
        # ExplainerMethods.PYTORCH_GRAD_CAM_FULL,
        # ExplainerMethods.PYTORCH_GRAD_CAM_KPCA,
        # ExplainerMethods.CAPTUM_DEEPLIFT,
        # ExplainerMethods.CAPTUM_DECONVOLUTION,
        # ExplainerMethods.CAPTUM_GUIDED_BACKPROP,
        # ExplainerMethods.CAPTUM_INPUT_X_GRADIENT,
        # ExplainerMethods.CAPTUM_INTEGRATED_GRADIENTS,
        # ExplainerMethods.CAPTUM_GUIDED_GRADCAM,
    ]
    explainer_metrics: List[ExplainerMetrics] = [
        ExplainerMetrics.QUANTUS_FAITHFULNESS_SUFFICIENCY,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_INFIDELITY,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY,
        # ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY,
        # ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY,
        # ExplainerMetrics.QUANTUS_ROBUSTNESS_CONSISTENCY,
        # ExplainerMetrics.QUANTUS_AXIOMATIC_NON_SENSITIVITY,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY_CORRELATION,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_SENSITIVITY_N,
        # ExplainerMetrics.QUANTUS_ROBUSTNESS_CONTINUITY,
        # ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_INPUT_STABILITY,
        # ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_OUTPUT_STABILITY,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_IROF,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD,
        # ExplainerMetrics.QUANTUS_AXIOMATIC_INPUT_INVARIANCE,
        # ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING,
        # ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE,
        # ExplainerMetrics.QUANTUS_COMPLEXITY_EFFECTIVE,
        # ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION,
        # ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT,
        # ExplainerMetrics.QUANTUS_RANDOMISATION_SMOOTH_MPRT,
        # ExplainerMetrics.QUANTUS_RANDOMISATION_EFFICIENT_MPRT,
        # ExplainerMetrics.QUANTUS_RANDOMISATION_RANDOM_LOGIT,
        # ExplainerMetrics.QUANTUS_AXIOMATIC_COMPLETENESS,
        # ExplainerMetrics.QUANTUS_LOCALISATION_POINTING_GAME,
        # ExplainerMetrics.PYTORCH_GRADCAM_ROAD_MOST_RELEVANT_FIRST,
        # ExplainerMetrics.PYTORCH_GRADCAM_ROAD_LEAST_RELEVANT_FIRST,
        # ExplainerMetrics.CAPTUM_INFIDELITY,
    ]
    explainer_metrics_kwargs: Dict[ExplainerMetrics, dict] = {
        ExplainerMetrics.QUANTUS_FAITHFULNESS_SUFFICIENCY: {
            "threshold": 0.6,
            "distance_func": "seuclidean",  # see scipy
            "normalise": False,
            "return_aggregate": False,
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION: {
            "nr_runs": 100,
            "subset_size": 224,
            "perturb_baseline": "black",
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
            "similarity_func": quantus.similarity_func.correlation_pearson,
            "abs": False,
            "return_aggregate": False,
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_INFIDELITY: {
            "loss_func": "mse",
            "perturb_patch_sizes": [8],
            "abs": False,
            "normalise": False,
            "perturb_baseline": "uniform",
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
            "n_perturb_samples": 5,
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY: {
            "patch_size": 8,
            "abs": False,
            "normalise": False,
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
            "return_aggregate": False,
            "perturb_baseline": "black",
        },
        ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS: {},
        ExplainerMetrics.QUANTUS_COMPLEXITY_EFFECTIVE: {},
        ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY: {
            "nr_samples": 10,
            "lower_bound": 0.2,
            "norm_numerator": quantus.norm_func.fro_norm,
            "norm_denominator": quantus.norm_func.fro_norm,
            "perturb_func": quantus.perturb_func.uniform_noise,
            "similarity_func": quantus.similarity_func.difference,
        },
        ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY: {
            "nr_samples": 10,
            "lower_bound": 0.2,
            "norm_numerator": quantus.norm_func.fro_norm,
            "norm_denominator": quantus.norm_func.fro_norm,
            "perturb_func": quantus.perturb_func.uniform_noise,
            "similarity_func": quantus.similarity_func.difference,
        },
        ExplainerMetrics.QUANTUS_AXIOMATIC_NON_SENSITIVITY: {
            "abs": True,
            "eps": 1e-5,
            "n_samples": 10,
            "perturb_baseline": "black",
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
            "features_in_step": 1,
        },
        ExplainerMetrics.QUANTUS_ROBUSTNESS_CONSISTENCY: {
            "discretise_func": quantus.discretise_func.top_n_sign,
            "return_aggregate": False,
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION: {
            "patch_size": 8,
            "regions_evaluation": 8,
            "perturb_baseline": "uniform",
            "normalise": True,
        },
        ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE: {
            "nr_samples": 10,
            "perturb_std": 0.2,
            "perturb_mean": 0.0,
            "norm_numerator": quantus.similarity_func.distance_euclidean,
            "norm_denominator": quantus.similarity_func.distance_euclidean,
            "perturb_func": quantus.perturb_func.gaussian_noise,
            "similarity_func": quantus.similarity_func.lipschitz_constant,
        },
        ExplainerMetrics.QUANTUS_ROBUSTNESS_CONTINUITY: {
            "patch_size": 8,
            "nr_steps": 10,
            "perturb_baseline": "uniform",
            "similarity_func": quantus.similarity_func.correlation_spearman,
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY: {
            "features_in_step": 128,
            "perturb_baseline": "black",
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY_CORRELATION: {
            "nr_samples": 10,
            "features_in_step": 128,
            "perturb_baseline": "uniform",
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
            "similarity_func": quantus.similarity_func.correlation_spearman,
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE: {
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
            "similarity_func": quantus.similarity_func.correlation_pearson,
            "features_in_step": 128,
            "perturb_baseline": "black",
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_SENSITIVITY_N: {
            "features_in_step": 128,
            "n_max_percentage": 0.8,
            "similarity_func": quantus.similarity_func.correlation_pearson,
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
            "perturb_baseline": "uniform",
            "return_aggregate": False,
        },
        ExplainerMetrics.QUANTUS_ROBUSTNESS_CONTINUITY: {
            "patch_size": 8,
            "nr_steps": 10,
            "perturb_baseline": "uniform",
            "similarity_func": quantus.similarity_func.correlation_spearman,
        },
        ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_INPUT_STABILITY: {"nr_samples": 5},
        ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_OUTPUT_STABILITY: {
            "nr_samples": 5
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_IROF: {
            "segmentation_method": "slic",
            "perturb_baseline": "mean",
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
            "return_aggregate": False,
        },
        ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD: {
            "noise": 0.01,
            "perturb_func": quantus.perturb_func.noisy_linear_imputation,
            "percentages": list(range(1, 50, 2)),
        },
        ExplainerMetrics.QUANTUS_AXIOMATIC_INPUT_INVARIANCE: {"abs": False},
        ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING: {
            "features_in_step": 128,
            "perturb_baseline": "black",
            "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
        },
        ExplainerMetrics.QUANTUS_COMPLEXITY_EFFECTIVE: {"eps": 1e-5},
        ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION: {
            "patch_size": 14,
            "regions_evaluation": 10,
            "perturb_baseline": "uniform",
            "normalise": True,
        },
        ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT: {
            "layer_order": "bottom_up",
            "similarity_func": quantus.similarity_func.correlation_spearman,
            "normalise": True,
        },
        ExplainerMetrics.QUANTUS_RANDOMISATION_SMOOTH_MPRT: {
            "layer_order": "bottom_up",
            "similarity_func": quantus.similarity_func.correlation_spearman,
            "normalise": True,
        },
        ExplainerMetrics.QUANTUS_RANDOMISATION_EFFICIENT_MPRT: {
            "layer_order": "bottom_up",
            "similarity_func": quantus.similarity_func.correlation_spearman,
            "normalise": True,
        },
        ExplainerMetrics.QUANTUS_RANDOMISATION_RANDOM_LOGIT: {
            "num_classes": 10,
            "similarity_func": quantus.similarity_func.ssim,
        },
        ExplainerMetrics.QUANTUS_AXIOMATIC_COMPLETENESS: {
            "abs": False,
        },
        ExplainerMetrics.QUANTUS_LOCALISATION_POINTING_GAME: {},
        ExplainerMetrics.CAPTUM_INFIDELITY: {
            "perturb_func": partial(perturb_fn_random_noise, device=device),
            "n_perturb_samples": 10,
            "normalize": False,
        },
        ExplainerMetrics.CAPTUM_SENSITIVITY: {
            "perturb_func": partial(perturb_fn_random_noise, device=device),
            "n_perturb_samples": 10,
            "norm_ord": "fro",
        },
    }

    return FlowerClient(
        context,
        net,
        device,
        explainer_methods,
        explainer_metrics,
        explainer_metrics_kwargs,
    ).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn,
)
