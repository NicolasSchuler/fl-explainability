from functools import partial
from typing import Dict, List

import numpy as np
import quantus
import torch

from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.utils import perturb_fn_random_noise, perturb_fn_squares

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
N_PERTURB_SAMPLES = 250
explainer_methods: List[ExplainerMethods] = [
    # ExplainerMethods.CAPTUM_SALIENCY,
    # ExplainerMethods.CAPTUM_DEEPLIFT_SHAP,
    # ExplainerMethods.CAPTUM_GRADIENT_SHAP,
    # ExplainerMethods.PYTORCH_GRAD_CAM,
    # ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS,
    # ExplainerMethods.PYTORCH_GRAD_CAM_X,
    # ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN,
    # ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN_GRAD,
    # ExplainerMethods.PYTORCH_GRAD_CAM_KPCA,
    # ExplainerMethods.PYTORCH_GRAD_CAM_ABLATION,
    # ExplainerMethods.PYTORCH_GRAD_CAM_HIRES,
    # ExplainerMethods.PYTORCH_GRAD_CAM_SCORE,
    # ExplainerMethods.PYTORCH_SHAPLEY_CAM,
    # ExplainerMethods.CAPTUM_DEEPLIFT,
    # ExplainerMethods.CAPTUM_DECONVOLUTION,
    # ExplainerMethods.CAPTUM_GUIDED_BACKPROP,
    # ExplainerMethods.CAPTUM_INPUT_X_GRADIENT,
    # ExplainerMethods.CAPTUM_INTEGRATED_GRADIENTS,
    # ExplainerMethods.CAPTUM_GUIDED_GRADCAM,
    # ExplainerMethods.PYTHON_LIME,
]
explainer_methods_kwargs: Dict[ExplainerMethods, Dict] = {}
explainer_metrics: List[ExplainerMetrics] = [
    # ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE,  # NOT FOR LONG TAKING METHODS
    # ExplainerMetrics.CAPTUM_ATTACK_COMPARATOR,
    # ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION,
    # ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING,
    # ExplainerMetrics.CAPTUM_INFIDELITY,
    # ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT,  # NOT FOR LONG TAKING METHODS
    # ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION,
    # ExplainerMetrics.IROF,
    # ExplainerMetrics.IAUC,
    # ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE,
    # ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD,
    # ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS,
    # ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY,
    # ExplainerMetrics.CAPTUM_SENSITIVITY,  # NOT FOR LONG TAKING METHODS
    # TODO: FIX following metrics
    # ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY,  # NOT FOR LONG TAKING METHODS
    # ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY,
]
explainer_metrics_kwargs: Dict[ExplainerMetrics, Dict] = {
    ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION: {
        "nr_runs": N_PERTURB_SAMPLES,
        "subset_size": 32,
        "perturb_baseline": "black",
        "similarity_func": quantus.correlation_pearson,
        "abs": False,
        "return_aggregate": False,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY: {
        "patch_size": 8,
        "abs": False,
        "normalise": False,
        "return_aggregate": False,
        "perturb_baseline": "black",
    },
    ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS: {
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY: {
        "nr_samples": N_PERTURB_SAMPLES,
        "lower_bound": 0.2,
        "upper_bound": 0.8,
        "norm_numerator": quantus.norm_func.l2_norm,
        "norm_denominator": quantus.norm_func.fro_norm,
        "perturb_func": quantus.perturb_func.uniform_noise,
        "similarity_func": quantus.difference,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY: {
        "nr_samples": N_PERTURB_SAMPLES,
        "lower_bound": 0.2,
        "upper_bound": 0.8,
        "norm_numerator": quantus.norm_func.l2_norm,
        "norm_denominator": quantus.norm_func.fro_norm,
        "perturb_func": quantus.perturb_func.uniform_noise,
        "similarity_func": quantus.difference,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION: {
        "patch_size": 8,
        "regions_evaluation": 100,
        "order": "morf",
        "perturb_baseline": "black",
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE: {
        "nr_samples": N_PERTURB_SAMPLES,
        "perturb_std": 0.2,
        "normalise": True,
        "perturb_mean": 0.01,
        "norm_numerator": quantus.distance_euclidean,
        "norm_denominator": quantus.distance_euclidean,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE: {
        "features_in_step": 1,
        "normalise": True,
        "similarity_func": quantus.correlation_pearson,
        "perturb_baseline": "black",
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD: {
        "noise": 0.01,
        "perturb_func": partial(
            quantus.baseline_replacement_by_indices, perturb_baseline=0, indexed_axes=np.arange(0, 3).tolist()
        ),
        "percentages": list(range(1, 100, 1)),
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING: {
        "features_in_step": 2,
        "perturb_baseline": "black",
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION: {
        "patch_size": 14,
        "regions_evaluation": 10,
        "perturb_baseline": "uniform",
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT: {
        "similarity_func": quantus.correlation_spearman,
        "normalise": True,
    },
    ExplainerMetrics.CAPTUM_INFIDELITY: {
        "perturb_func": perturb_fn_squares,
        "n_perturb_samples": N_PERTURB_SAMPLES,
        "max_examples_per_batch": 25,
        "normalize": True,
    },
    ExplainerMetrics.CAPTUM_SENSITIVITY: {
        "perturb_func": partial(perturb_fn_random_noise, device=device),
        "n_perturb_samples": N_PERTURB_SAMPLES,
        "max_examples_per_batch": 25,  # very memory intensive
        "perturb_radius": 0.1,
        "norm_ord": "fro",
    },
}
