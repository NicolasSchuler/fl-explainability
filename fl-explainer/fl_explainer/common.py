import os
import time
from enum import StrEnum
from typing import NamedTuple
from flwr.common import log
from logging import INFO
import numpy as np
import torch
import gc

# Constants
SEED = 28467
BACKGROUND_SIZE = 50
RESULT_PATH = os.getcwd() + "/results/experiment-1/"
LR = 0.001
MOMENTUM = 0.9
TEST_SIZE = 0.2


class ExplainerMethod(StrEnum):
    # https://github.com/shap/shap
    SHAP_DEEP_EXPLAINER = "shap.deep_explainer"
    SHAP_GRADIENT_EXPLAINER = "shap.gradient_explainer"

    # https://github.com/pytorch/captum
    CAPTUM_INTEGRATED_GRADIENTS = "captum.integrated_gradients"
    CAPTUM_SALIENCY = "captum.saliency"
    CAPTUM_DEEPLIFT = "captum.deeplift"
    CAPTUM_DEEPLIFT_SHAP = "captum.deeplift_shap"
    CAPTUM_GRADIENT_SHAP = "captum.gradient_shap"
    CAPTUM_INPUT_X_GRADIENT = "captum.input_x_gradient"
    CAPTUM_GUIDED_BACKPROP = "captum.guided_backprop"
    CAPTUM_GUIDED_GRADCAM = "captum.guided_gradcam"
    CAPTUM_DECONVOLUTION = "captum.deconvolution"
    CAPTUM_LIME = "captum.lime"

    # https://github.com/jacobgil/pytorch-grad-cam
    PYTORCH_GRAD_CAM = "pytorch.gradcam"

    # TODO: Implement the following
    CAPTUM_FEATURE_ABLATION = "captum.feature_ablation"
    CAPTUM_OCCLUSION = "captum.occlusion"
    CAPTUM_FEATURE_PERMUTATION = "captum.feature_permutation"
    CAPTUM_SHAPLEY_VALUE_SAMPLING = "captum.shapley_value_sampling"
    CAPTUM_KERNEL_SHAP = "captum.kernel_shap"
    CAPTUM_LRP = "captum.lrp"
    CAPTUM_LAYER_CONDUCTANCE = "captum.layer_conductance"
    CAPTUM_LAYER_ACTIVATION = "captum.layer_activation"
    CAPTUM_LAYER_INFLUENCE = "captum.layer_influence"
    CAPTUM_LAYER_GRADIENT_X_ACTIVATION = "captum.layer_gradient_x_activation"
    CAPTUM_LAYER_GRADCAM = "captum.layer_gradcam"
    CAPTUM_LAYER_DEEPLIFT = "captum.layer_deeplift"
    CAPTUM_LAYER_DEEPLIFT_SHAP = "captum.layer_deeplift_shap"
    CAPTUM_LAYER_GRADIENT_SHAP = "captum.layer_gradient_shap"
    CAPTUM_LAYER_INTEGRATED_GRADIENTS = "captum.layer_integrated_gradients"
    CAPTUM_LAYER_FEATURE_ABLATION = "captum.layer_feature_ablation"
    CAPTUM_LAYER_FEATURE_PERMUTATION = "captum.layer_feature_permutation"
    CAPTUM_LAYER_LRP = "captum.layer_lrp"
    CAPTUM_NEURON_GRADIENT = "captum.neuron_gradient"
    CAPTUM_NEURON_INTEGRATED_GRADIENTS = "captum.neuron_integrated_gradients"
    CAPTUM_NEURON_CONDUCTANCE = "captum.neuron_conductance"
    CAPTUM_NEURON_DEEPLIFT = "captum.neuron_deeplift"
    CAPTUM_NEURON_DEEPLIFT_SHAP = "captum.neuron_deeplift_shap"
    CAPTUM_NEURON_GRADIENT_SHAP = "captum.neuron_gradient_shap"
    CAPTUM_NEURON_GUIDED_BACKPROP = "captum.neuron_guided_backprop"
    CAPTUM_NEURON_DECONVOLUTION = "captum.neuron_deconvolution"
    CAPTUM_NEURON_FEATURE_ABLATION = "captum.neuron_feature_ablation"
    PYTORCH_GRAD_CAM_HIRES = "pytorch.gradcam_hires"
    PYTORCH_GRAD_CAM_ELEMENTWISE = "pytorch.gradcam_elementwise"
    PYTORCH_GRAD_CAM_PLUS_PLUS = "pytorch.gradcam_plus_plus"
    PYTORCH_GRAD_CAM_X = "pytorch.gradcam_x"
    PYTORCH_GRAD_CAM_ABLATION = "pytorch.gradcam_ablation"
    PYTORCH_GRAD_CAM_SCORE = "pytorch.gradcam_score"
    PYTORCH_GRAD_CAM_EIGEN = "pytorch.gradcam_eigen"
    PYTORCH_GRAD_CAM_EIGEN_GRAD = "pytorch.gradcam_eigen_grad"
    PYTORCH_GRAD_CAM_LAYER = "pytorch.gradcam_layer"
    PYTORCH_GRAD_CAM_FULL = "pytorch.gradcam_full"
    PYTORCH_GRAD_CAM_DEEP_FEATURE = "pytorch.grad_cam_deep_feature"
    PYTORCH_GRAD_CAM_KPCA = "pytorch.grad_cam_kpca"


class ExplainerMetrics(StrEnum):
    # TODO: Implement the following
    CAPTUM_INFIDELITY = "captum.infidelity"
    CAPTUM_SENSITIVITY = "captum.sensitivity"
    PYTORCH_GRADCAM_ROAD = "pytorch.gradcam_road"
    # https://github.com/understandable-machine-intelligence-lab/Quantus
    QUANTUS_FAITHFULNESS_CORRELATION = "quantus.faithfulness_correlation"
    QUANTUS_FAITHFULNESS_ESTIMATE = "quantus.faithfulness_estimate"
    QUANTUS_FAITHFULNESS_PIXEL_FLIPPING = "quantus.faithfulness_pixel_flipping"
    QUANTUS_FAITHFULNESS_REGION_PERTURBATION = (
        "quantus.faithfulness_region_perturbation"
    )
    QUANTUS_FAITHFULNESS_MONOTONICITY = "quantus.faithfulness_monotonicity"
    QUANTUS_FAITHFULNESS_MONOTONICITY_CORRELATION = (
        "quantus.faithfulness_monotonicity_correlation"
    )
    QUANTUS_FAITHFULNESS_SELECTIVITY = "quantus.faithfulness_selectivity"
    QUANTUS_FAITHFULNESS_SENSITIVITY_N = "quantus.faithfulness_sensitivity_n"
    QUANTUS_FAITHFULNESS_IROF = "quantus.faithfulness_irof"
    QUANTUS_FAITHFULNESS_ROAD = "quantus.faithfulness_road"
    QUANTUS_FAITHFULNESS_INFIDELITY = "quantus.faithfulness_infidelity"
    QUANTUS_FAITHFULNESS_SUFFICIENCY = "quantus.faithfulness_sufficiency"
    QUANTUS_ROBUSTNESS_CONTINUITY = "quantus.robustness_continuity"
    QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE = (
        "quantus.robustness_local_lipschitz_estimate"
    )
    QUANTUS_ROBUSTNESS_MAX_SENSITIVITY = "quantus.robustness_max_sensitivity"
    QUANTUS_ROBUSTNESS_AVG_SENSITIVITY = "quantus.robustness_avg_sensitivity"
    QUANTUS_ROBUSTNESS_CONSISTENCY = "quantus.robustness_consistency"
    QUANTUS_ROBUSTNESS_RELATIVE_INPUT_STABILITY = (
        "quantus.robustness_relative_input_stability"
    )
    QUANTUS_ROBUSTNESS_RELATIVE_OUTPUT_STABILITY = (
        "quantus.robustness_relative_output_stability"
    )
    QUANTUS_ROBUSTNESS_RELATIVE_REPRESENTATION_STABILITY = (
        "quantus.robustness_relative_representation_stability"
    )
    QUANTUS_LOCALISATION_POINTING_GAME = "quantus.localisation_pointing_game"
    QUANTUS_LOCALISATION_TOP_K_INTERSECTION = "quantus.localisation_top_k_intersection"
    QUANTUS_LOCALISATION_RELEVANCE_MASS_ACCURACY = (
        "quantus.localisation_relevance_mass_accuracy"
    )
    QUANTUS_LOCALISATION_RELEVANCE_RANK_ACCURACY = (
        "quantus.localisation_relevance_rank_accuracy"
    )
    QUANTUS_LOCALISATION_ATTRIBUTION = "quantus.localisation_attribution"
    QUANTUS_LOCALISATION_AUC = "quantus.localisation_auc"
    QUANTUS_LOCALISATION_FOCUS = "quantus.localisation_focus"
    QUANTUS_COMPLEXITY_SPARSENESS = "quantus.complexity_sparseness"
    QUANTUS_COMPLEXITY_EFFECTIVE = "quantus.complexity_effective"
    QUANTUS_RANDOMISATION_MPRT = "quantus.randomisation_mprt"
    QUANTUS_RANDOMISATION_SMOOTH_MPRT = "quantus.randomisation_smooth_mprt"
    QUANTUS_RANDOMISATION_EFFICIENT_MPRT = "quantus.randomisation_efficient_mprt"
    QUANTUS_RANDOMISATION_RANDOM_LOGIT = "quantus.randomisation_random_logit"
    QUANTUS_AXIOMATIC_COMPLETENESS = "quantus.axiomatic_completeness"
    QUANTUS_AXIOMATIC_NON_SENSITIVITY = "quantus.axiomatic_non_sensitivity"
    QUANTUS_AXIOMATIC_INPUT_INVARIANCE = "quantus.axiomatic_input_invariance"


class ExplainerAttacks(StrEnum):
    # TODO: Implement the following
    CAPTUM_FGSM = "captum.fgsm"
    CAPTUM_PGD = "captum.pgd"
    CAPTUM_MIN_PARAM_PERTURBATION = "captum.min_param_perturbation"


class Explanation(NamedTuple):
    attribution: np.ndarray
    test_images: np.ndarray
    attribution_predictions: np.ndarray


# Wrapper functions


def timeit(func):
    """Measures function execution time and logs as INFO."""

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        elapsed = end - start
        log(INFO, f"Time taken: {elapsed:.6f} seconds")
        return result

    return wrapper


def free_cuda(func):
    """Frees cuda cache after function execution"""

    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        torch.cuda.empty_cache()
        return result

    return wrapper


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
