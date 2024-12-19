from functools import partial
from typing import Dict, List

import numpy as np
import quantus
import torch

from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.utils import perturb_fn_random_noise, perturb_fn_squares

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
explainer_methods: List[ExplainerMethods] = [
    # ExplainerMethods.CAPTUM_SALIENCY,
    ExplainerMethods.CAPTUM_DEEPLIFT_SHAP,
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
    # ExplainerMethods.PYTHON_LIME,
]
explainer_methods_kwargs: Dict[ExplainerMethods, Dict] = {}
explainer_metrics: List[ExplainerMetrics] = [
    ExplainerMetrics.CAPTUM_ATTACK_COMPARATOR,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_INFIDELITY,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY,
    ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY,
    ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY,
    # ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY_CORRELATION,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_SENSITIVITY_N,
    ExplainerMetrics.QUANTUS_ROBUSTNESS_CONTINUITY,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD,
    ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING,
    ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE,
    ExplainerMetrics.QUANTUS_COMPLEXITY_EFFECTIVE,
    ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION,
    ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT,
    ExplainerMetrics.QUANTUS_RANDOMISATION_RANDOM_LOGIT,
    # ExplainerMetrics.PYTORCH_GRADCAM_ROAD_MOST_RELEVANT_FIRST,
    # ExplainerMetrics.PYTORCH_GRADCAM_ROAD_LEAST_RELEVANT_FIRST,
    ExplainerMetrics.CAPTUM_INFIDELITY,
    ExplainerMetrics.IROF,
    ExplainerMetrics.DAUC,
    ExplainerMetrics.IAUC,
    ExplainerMetrics.CAPTUM_SENSITIVITY,
]
explainer_metrics_kwargs: Dict[ExplainerMetrics, Dict] = {
    ExplainerMetrics.QUANTUS_FAITHFULNESS_SUFFICIENCY: {
        "threshold": 0.7,
        "distance_func": "seuclidean",  # see scipy
        "normalise": True,
        "return_aggregate": False,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION: {
        "nr_runs": 250,
        "subset_size": 32,
        "perturb_baseline": "black",
        "similarity_func": quantus.similarity_func.correlation_pearson,
        "abs": False,
        "return_aggregate": False,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_INFIDELITY: {
        "loss_func": "mse",
        "perturb_patch_sizes": [4, 7, 9, 12, 15],
        "abs": False,
        "normalise": True,
        "perturb_baseline": "black",
        "n_perturb_samples": 25,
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
    ExplainerMetrics.QUANTUS_COMPLEXITY_EFFECTIVE: {
        "eps": 1e-2,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY: {
        # reduce number for other xai methods
        "nr_samples": 250,
        "lower_bound": 0.2,
        "upper_bound": 0.8,
        "norm_numerator": quantus.norm_func.l2_norm,
        "norm_denominator": quantus.norm_func.fro_norm,
        "perturb_func": quantus.perturb_func.uniform_noise,
        "similarity_func": quantus.similarity_func.difference,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY: {
        "nr_samples": 250,
        "lower_bound": 0.2,
        "upper_bound": 0.8,
        "norm_numerator": quantus.norm_func.l2_norm,
        "norm_denominator": quantus.norm_func.fro_norm,
        "perturb_func": quantus.perturb_func.uniform_noise,
        "similarity_func": quantus.similarity_func.difference,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_AXIOMATIC_NON_SENSITIVITY: {
        "abs": True,
        "eps": 1e-2,
        "n_samples": 250,
        "normalise": True,
        "perturb_baseline": "black",
        "perturb_func": quantus.perturb_func.baseline_replacement_by_indices,
        "features_in_step": 1,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_CONSISTENCY: {
        "normalise": True,
        "discretise_func": quantus.discretise_func.top_n_sign,
        "return_aggregate": False,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION: {
        "patch_size": 8,
        "regions_evaluation": 100,
        "order": "morf",
        "perturb_baseline": "black",
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE: {
        "nr_samples": 200,
        "perturb_std": 0.2,
        "normalise": True,
        "perturb_mean": 0.01,
        "norm_numerator": quantus.similarity_func.distance_euclidean,
        "norm_denominator": quantus.similarity_func.distance_euclidean,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_CONTINUITY: {
        "patch_size": 8,
        "normalise": True,
        "nr_steps": 50,
        "perturb_baseline": "uniform",
        "similarity_func": quantus.similarity_func.correlation_spearman,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY: {
        "features_in_step": 2,
        "normalise": True,
        "perturb_baseline": "black",
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY_CORRELATION: {
        "nr_samples": 100,
        "eps": 1e-4,
        "features_in_step": 2,
        "normalise": True,
        "perturb_baseline": "uniform",
        "similarity_func": quantus.similarity_func.correlation_spearman,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE: {
        "features_in_step": 1,
        "normalise": True,
        "similarity_func": quantus.similarity_func.correlation_pearson,
        "perturb_baseline": "black",
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_SENSITIVITY_N: {
        "features_in_step": 1,
        "n_max_percentage": 0.8,
        "similarity_func": quantus.similarity_func.correlation_pearson,
        "perturb_baseline": "black",
        "return_aggregate": False,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_CONTINUITY: {
        "patch_size": 8,
        "nr_steps": 10,
        "perturb_baseline": "uniform",
        "similarity_func": quantus.similarity_func.correlation_spearman,
    },
    ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_INPUT_STABILITY: {"nr_samples": 200, "normalise": True},
    ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_OUTPUT_STABILITY: {"nr_samples": 200, "normalise": True},
    ExplainerMetrics.QUANTUS_FAITHFULNESS_IROF: {
        "segmentation_method": "slic",
        "normalise": True,
        "return_aggregate": False,
    },
    ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD: {
        "noise": 0.01,
        "perturb_func": partial(
            quantus.perturb_func.baseline_replacement_by_indices, perturb_baseline=0, indexed_axes=np.arange(0, 3)
        ),
        "percentages": list(range(1, 100, 1)),
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_AXIOMATIC_INPUT_INVARIANCE: {"abs": False},
    ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING: {
        "features_in_step": 2,
        "perturb_baseline": "black",
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_COMPLEXITY_EFFECTIVE: {"eps": 1e-5},
    ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION: {
        "patch_size": 14,
        "regions_evaluation": 10,
        "perturb_baseline": "uniform",
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT: {
        "similarity_func": quantus.similarity_func.correlation_spearman,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_RANDOMISATION_SMOOTH_MPRT: {
        "similarity_func": quantus.similarity_func.correlation_spearman,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_RANDOMISATION_EFFICIENT_MPRT: {
        "similarity_func": quantus.similarity_func.correlation_spearman,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_RANDOMISATION_RANDOM_LOGIT: {
        "num_classes": 10,
        "similarity_func": quantus.similarity_func.ssim,
        "normalise": True,
    },
    ExplainerMetrics.QUANTUS_AXIOMATIC_COMPLETENESS: {
        "abs": False,
    },
    ExplainerMetrics.QUANTUS_LOCALISATION_POINTING_GAME: {},
    ExplainerMetrics.CAPTUM_INFIDELITY: {
        "perturb_func": perturb_fn_squares,
        "n_perturb_samples": 100,
        "max_examples_per_batch": 100,
        "normalize": True,
    },
    ExplainerMetrics.CAPTUM_SENSITIVITY: {
        "perturb_func": perturb_fn_random_noise,
        "n_perturb_samples": 100,
        "max_examples_per_batch": 10,
        "norm_ord": "fro",
    },
}
