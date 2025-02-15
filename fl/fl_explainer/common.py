from functools import partial
import logging
import os
import random
import sys
import warnings
from enum import unique

import numpy as np
import torch
from torch.backends import cudnn

from fl_explainer.constants import SEED
from fl_explainer.exceptions import ExplainerNotImplemented, ExplainerUnsupported
from fl_explainer.xai.methods import (
    calc_captum_deconvolution,
    calc_captum_deeplift,
    calc_captum_deeplift_shap,
    calc_captum_gradient_shap,
    calc_captum_guided_backprop,
    calc_captum_guided_gradcam,
    calc_captum_input_x_gradient,
    calc_captum_integrated_gradients,
    calc_captum_saliency,
    calc_python_lime,
    calc_pytorch_gradcam,
    calc_pytorch_gradcam_ablation,
    calc_pytorch_gradcam_eigen,
    calc_pytorch_gradcam_eigen_grad,
    calc_pytorch_gradcam_elementwise,
    calc_pytorch_gradcam_full,
    calc_pytorch_gradcam_kpca,
    calc_pytorch_gradcam_layer,
    calc_pytorch_gradcam_plusplus,
    calc_pytorch_gradcam_score,
    calc_pytorch_gradcam_x,
    calc_pytorch_hirescam,
    calc_shap_gradient_exaplainer,
    calc_pytorch_shapleycam,
    custom_explainer,
)

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from strenum import StrEnum


@unique
class ExplainerMethods(StrEnum):
    # https://github.com/jacobgil/pytorch-grad-cam
    # https://github.com/pytorch/captum
    # https://github.com/shap/shap
    CAPTUM_DECONVOLUTION = "explainer.captum.deconvolution"
    CAPTUM_DEEPLIFT = "explainer.captum.deeplift"
    CAPTUM_DEEPLIFT_SHAP = "explainer.captum.deeplift_shap"
    CAPTUM_GRADIENT_SHAP = "explainer.captum.gradient_shap"
    CAPTUM_GUIDED_BACKPROP = "explainer.captum.guided_backprop"
    CAPTUM_GUIDED_GRADCAM = "explainer.captum.guided_gradcam"
    CAPTUM_INPUT_X_GRADIENT = "explainer.captum.input_x_gradient"
    CAPTUM_INTEGRATED_GRADIENTS = "explainer.captum.integrated_gradients"
    CAPTUM_SALIENCY = "explainer.captum.saliency"
    PYTHON_LIME = "explainer.python.lime"
    PYTORCH_GRAD_CAM = "explainer.pytorch.gradcam"
    PYTORCH_GRAD_CAM_ABLATION = "explainer.pytorch.gradcam_ablation"
    PYTORCH_GRAD_CAM_EIGEN = "explainer.pytorch.gradcam_eigen"
    PYTORCH_GRAD_CAM_EIGEN_GRAD = "explainer.pytorch.gradcam_eigen_grad"
    PYTORCH_GRAD_CAM_ELEMENTWISE = "explainer.pytorch.gradcam_elementwise"
    PYTORCH_GRAD_CAM_FULL = "explainer.pytorch.gradcam_full"
    PYTORCH_GRAD_CAM_HIRES = "explainer.pytorch.gradcam_hires"
    PYTORCH_GRAD_CAM_KPCA = "explainer.pytorch.grad_cam_kpca"
    PYTORCH_GRAD_CAM_LAYER = "explainer.pytorch.gradcam_layer"
    PYTORCH_GRAD_CAM_PLUS_PLUS = "explainer.pytorch.gradcam_plus_plus"
    PYTORCH_GRAD_CAM_SCORE = "explainer.pytorch.gradcam_score"
    PYTORCH_GRAD_CAM_X = "explainer.pytorch.gradcam_x"
    PYTORCH_SHAPLEY_CAM = "explainer.pytorch.shapley_cam"
    SHAP_GRADIENT_EXPLAINER = "explainer.shap.gradient_explainer"
    CUSTOM_AGGREGATE = "explainer.custom.aggregate_explainer"

    # TODO: Unsupported for now -> Implement the following
    CAPTUM_FEATURE_ABLATION = "explainer.captum.feature_ablation"
    CAPTUM_FEATURE_PERMUTATION = "explainer.captum.feature_permutation"
    CAPTUM_KERNEL_SHAP = "explainer.captum.kernel_shap"
    CAPTUM_LAYER_ACTIVATION = "explainer.captum.layer_activation"
    CAPTUM_LAYER_CONDUCTANCE = "explainer.captum.layer_conductance"
    CAPTUM_LAYER_DEEPLIFT = "explainer.captum.layer_deeplift"
    CAPTUM_LAYER_DEEPLIFT_SHAP = "explainer.captum.layer_deeplift_shap"
    CAPTUM_LAYER_FEATURE_ABLATION = "explainer.captum.layer_feature_ablation"
    CAPTUM_LAYER_FEATURE_PERMUTATION = "explainer.captum.layer_feature_permutation"
    CAPTUM_LAYER_GRADCAM = "explainer.captum.layer_gradcam"
    CAPTUM_LAYER_GRADIENT_SHAP = "explainer.captum.layer_gradient_shap"
    CAPTUM_LAYER_GRADIENT_X_ACTIVATION = "explainer.captum.layer_gradient_x_activation"
    CAPTUM_LAYER_INFLUENCE = "explainer.captum.layer_influence"
    CAPTUM_LAYER_INTEGRATED_GRADIENTS = "explainer.captum.layer_integrated_gradients"
    CAPTUM_LAYER_LRP = "explainer.captum.layer_lrp"
    CAPTUM_LIME = "explainer.captum.lime"  # Needs Segmentation
    CAPTUM_LRP = "explainer.captum.lrp"  # Does not support SiLU Function
    CAPTUM_NEURON_CONDUCTANCE = "explainer.captum.neuron_conductance"
    CAPTUM_NEURON_DECONVOLUTION = "explainer.captum.neuron_deconvolution"
    CAPTUM_NEURON_DEEPLIFT = "explainer.captum.neuron_deeplift"
    CAPTUM_NEURON_DEEPLIFT_SHAP = "explainer.captum.neuron_deeplift_shap"
    CAPTUM_NEURON_FEATURE_ABLATION = "explainer.captum.neuron_feature_ablation"
    CAPTUM_NEURON_GRADIENT = "explainer.captum.neuron_gradient"
    CAPTUM_NEURON_GRADIENT_SHAP = "explainer.captum.neuron_gradient_shap"
    CAPTUM_NEURON_GUIDED_BACKPROP = "explainer.captum.neuron_guided_backprop"
    CAPTUM_NEURON_INTEGRATED_GRADIENTS = "explainer.captum.neuron_integrated_gradients"
    CAPTUM_OCCLUSION = "explainer.captum.occlusion"
    CAPTUM_SHAPLEY_VALUE_SAMPLING = "explainer.captum.shapley_value_sampling"
    PYTORCH_GRAD_CAM_DEEP_FEATURE = "explainer.pytorch.grad_cam_deep_feature"
    SHAP_DEEP_EXPLAINER = "explainer.shap.deep_explainer"  # https://github.com/shap/shap/issues/3466

    def get_calculate_func(self, kwargs=None):
        match self:
            case ExplainerMethods.SHAP_DEEP_EXPLAINER:
                # return calc_shap_deepexplainer
                raise ExplainerUnsupported
            case ExplainerMethods.CAPTUM_INTEGRATED_GRADIENTS:
                return calc_captum_integrated_gradients
            case ExplainerMethods.CAPTUM_SALIENCY:
                return calc_captum_saliency
            case ExplainerMethods.CAPTUM_DEEPLIFT:
                return calc_captum_deeplift
            case ExplainerMethods.CAPTUM_DEEPLIFT_SHAP:
                return calc_captum_deeplift_shap
            case ExplainerMethods.CAPTUM_GRADIENT_SHAP:
                return calc_captum_gradient_shap
            case ExplainerMethods.CAPTUM_INPUT_X_GRADIENT:
                return calc_captum_input_x_gradient
            case ExplainerMethods.CAPTUM_GUIDED_BACKPROP:
                return calc_captum_guided_backprop
            case ExplainerMethods.CAPTUM_GUIDED_GRADCAM:
                return calc_captum_guided_gradcam
            case ExplainerMethods.CAPTUM_DECONVOLUTION:
                return calc_captum_deconvolution
            case ExplainerMethods.CAPTUM_LRP:
                raise ExplainerUnsupported
            case ExplainerMethods.CAPTUM_LIME:
                return calc_python_lime
            case ExplainerMethods.PYTORCH_GRAD_CAM:
                return calc_pytorch_gradcam
            case ExplainerMethods.PYTORCH_GRAD_CAM_HIRES:
                return calc_pytorch_hirescam
            case ExplainerMethods.PYTORCH_GRAD_CAM_ELEMENTWISE:
                return calc_pytorch_gradcam_elementwise
            case ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS:
                return calc_pytorch_gradcam_plusplus
            case ExplainerMethods.PYTORCH_GRAD_CAM_X:
                return calc_pytorch_gradcam_x
            case ExplainerMethods.PYTORCH_GRAD_CAM_ABLATION:
                return calc_pytorch_gradcam_ablation
            case ExplainerMethods.PYTORCH_GRAD_CAM_SCORE:
                return calc_pytorch_gradcam_score
            case ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN:
                return calc_pytorch_gradcam_eigen
            case ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN_GRAD:
                return calc_pytorch_gradcam_eigen_grad
            case ExplainerMethods.PYTORCH_GRAD_CAM_LAYER:
                return calc_pytorch_gradcam_layer
            case ExplainerMethods.PYTORCH_GRAD_CAM_FULL:
                return calc_pytorch_gradcam_full
            case ExplainerMethods.PYTORCH_GRAD_CAM_DEEP_FEATURE:
                raise ExplainerUnsupported
            case ExplainerMethods.PYTORCH_GRAD_CAM_KPCA:
                return calc_pytorch_gradcam_kpca
            case ExplainerMethods.PYTORCH_SHAPLEY_CAM:
                return calc_pytorch_shapleycam
            case ExplainerMethods.SHAP_GRADIENT_EXPLAINER:
                return calc_shap_gradient_exaplainer
            case ExplainerMethods.PYTHON_LIME:
                return calc_python_lime
            case ExplainerMethods.CUSTOM_AGGREGATE:
                return partial(custom_explainer, **kwargs)
            case _:
                raise ExplainerNotImplemented

    @classmethod
    def get_gradcam_methods(cls):
        return [
            ExplainerMethods.PYTORCH_GRAD_CAM,
            ExplainerMethods.PYTORCH_GRAD_CAM_ABLATION,
            ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN,
            ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN_GRAD,
            ExplainerMethods.PYTORCH_GRAD_CAM_ELEMENTWISE,
            ExplainerMethods.PYTORCH_GRAD_CAM_FULL,
            ExplainerMethods.PYTORCH_GRAD_CAM_HIRES,
            ExplainerMethods.PYTORCH_GRAD_CAM_KPCA,
            ExplainerMethods.PYTORCH_GRAD_CAM_LAYER,
            ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS,
            ExplainerMethods.PYTORCH_GRAD_CAM_SCORE,
            ExplainerMethods.PYTORCH_GRAD_CAM_X,
        ]


@unique
class ExplainerMetrics(StrEnum):
    CAPTUM_ATTACK_COMPARATOR = "metric.captum.attack_comparator"
    CAPTUM_INFIDELITY = "metric.captum.infidelity"
    CAPTUM_SENSITIVITY = "metric.captum.sensitivity"
    DAUC = "metric.misc.dauc"
    IAUC = "metric.misc.iauc"
    IROF = "metric.misc.irof"
    PYTORCH_GRADCAM_ROAD_LEAST_RELEVANT_FIRST = "metric.pytorch.gradcam_road_least_relevant_first"
    PYTORCH_GRADCAM_ROAD_MOST_RELEVANT_FIRST = "metric.pytorch.gradcam_road_most_relevant_first"
    QUANTUS_AXIOMATIC_COMPLETENESS = "metric.quantus.axiomatic_completeness"
    QUANTUS_AXIOMATIC_NON_SENSITIVITY = "metric.quantus.axiomatic_non_sensitivity"
    QUANTUS_COMPLEXITY_EFFECTIVE = "metric.quantus.complexity_effective"
    QUANTUS_COMPLEXITY_SPARSENESS = "metric.quantus.complexity_sparseness"
    QUANTUS_FAITHFULNESS_CORRELATION = "metric.quantus.faithfulness_correlation"
    QUANTUS_FAITHFULNESS_ESTIMATE = "metric.quantus.faithfulness_estimate"
    QUANTUS_FAITHFULNESS_INFIDELITY = "metric.quantus.faithfulness_infidelity"
    QUANTUS_FAITHFULNESS_IROF = "metric.quantus.faithfulness_irof"
    QUANTUS_FAITHFULNESS_MONOTONICITY = "metric.quantus.faithfulness_monotonicity"
    QUANTUS_FAITHFULNESS_MONOTONICITY_CORRELATION = "metric.quantus.faithfulness_monotonicity_correlation"
    QUANTUS_FAITHFULNESS_PIXEL_FLIPPING = "metric.quantus.faithfulness_pixel_flipping"
    QUANTUS_FAITHFULNESS_REGION_PERTURBATION = "metric.quantus.faithfulness_region_perturbation"
    QUANTUS_FAITHFULNESS_ROAD = "metric.quantus.faithfulness_road"
    QUANTUS_FAITHFULNESS_SELECTIVITY = "metric.quantus.faithfulness_selectivity"
    QUANTUS_FAITHFULNESS_SENSITIVITY_N = "metric.quantus.faithfulness_sensitivity_n"
    QUANTUS_FAITHFULNESS_SUFFICIENCY = "metric.quantus.faithfulness_sufficiency"
    QUANTUS_RANDOMISATION_EFFICIENT_MPRT = "metric.quantus.randomisation_efficient_mprt"
    QUANTUS_RANDOMISATION_MPRT = "metric.quantus.randomisation_mprt"
    QUANTUS_RANDOMISATION_RANDOM_LOGIT = "metric.quantus.randomisation_random_logit"
    QUANTUS_RANDOMISATION_SMOOTH_MPRT = "metric.quantus.randomisation_smooth_mprt"
    QUANTUS_ROBUSTNESS_AVG_SENSITIVITY = "metric.quantus.robustness_avg_sensitivity"
    QUANTUS_ROBUSTNESS_CONSISTENCY = "metric.quantus.robustness_consistency"
    QUANTUS_ROBUSTNESS_CONTINUITY = "metric.quantus.robustness_continuity"
    QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE = "metric.quantus.robustness_local_lipschitz_estimate"
    QUANTUS_ROBUSTNESS_MAX_SENSITIVITY = "metric.quantus.robustness_max_sensitivity"
    QUANTUS_ROBUSTNESS_RELATIVE_INPUT_STABILITY = "metric.quantus.robustness_relative_input_stability"
    QUANTUS_ROBUSTNESS_RELATIVE_OUTPUT_STABILITY = "metric.quantus.robustness_relative_output_stability"
    QUANTUS_ROBUSTNESS_RELATIVE_REPRESENTATION_STABILITY = "metric.quantus.robustness_relative_representation_stability"

    # TODO: Unsupported for now -> Implement the following
    QUANTUS_AXIOMATIC_INPUT_INVARIANCE = "metric.quantus.axiomatic_input_invariance"
    QUANTUS_LOCALISATION_ATTRIBUTION = "metric.quantus.localisation_attribution"
    QUANTUS_LOCALISATION_AUC = "metric.quantus.localisation_auc"
    QUANTUS_LOCALISATION_FOCUS = "metric.quantus.localisation_focus"
    QUANTUS_LOCALISATION_POINTING_GAME = "metric.quantus.localisation_pointing_game"
    QUANTUS_LOCALISATION_RELEVANCE_MASS_ACCURACY = "metric.quantus.localisation_relevance_mass_accuracy"
    QUANTUS_LOCALISATION_RELEVANCE_RANK_ACCURACY = "metric.quantus.localisation_relevance_rank_accuracy"
    QUANTUS_LOCALISATION_TOP_K_INTERSECTION = "metric.quantus.localisation_top_k_intersection"


@unique
class ExplainerAttacks(StrEnum):
    # TODO: Unsupported for now -> Implement the following
    CAPTUM_FGSM = "attack.captum.fgsm"
    CAPTUM_PGD = "attack.captum.pgd"
    CAPTUM_MIN_PARAM_PERTURBATION = "attack.captum.min_param_perturbation"


@unique
class ClientMethods(StrEnum):
    GET_PARAMETERS = "get_parameters"
    FIT = "fit"
    EVALUATE = "evaluate"


@unique
class StrategyMethods(StrEnum):
    INITIALIZE_PARAMETERS = "initialize_parameters"
    CONFIGURE_FIT = "configure_fit"
    AGGREGATE_FIT = "aggregate_fit"
    CONFIGURE_EVALUATE = "configure_evaluate"
    AGGREGATE_EVALUATE = "aggregate_evaluate"


def init():
    # Seeding RGs
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Set torch precision
    torch.set_float32_matmul_precision("high")

    # Optimize Convolution Layers
    cudnn.benchmark = True

    # Deactivate debug APIs
    torch.autograd.set_detect_anomaly(False)
    torch.autograd.profiler.profile(enabled=False)

    logger = logging.getLogger("flwr")
    logger.setLevel(logging.INFO)
    os.environ["RAY_DEDUP_LOGS"] = "1"

    # ignore depreaction warning from shap `np.inexact` or `np.floating`
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
