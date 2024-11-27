from abc import ABC, abstractmethod

import numpy as np

from fl_explainer.common import ExplainerMethod, Explanation
from fl_explainer.task import (
    calc_captum_deconvolution,
    calc_captum_deeplift,
    calc_captum_deeplift_shap,
    calc_captum_gradient_shap,
    calc_captum_guided_backprop,
    calc_captum_guided_gradcam,
    calc_captum_input_x_gradient,
    calc_captum_integrated_gradients,
    calc_captum_lime,
    calc_captum_saliency,
    calc_pytorch_gradcam,
    calc_shap_deepexplainer_attribution,
    calc_shap_gradientexplainer_attribution,
)
import torch


class ExplanationNotCalculated(Exception):
    pass


class ExplainerNotImplemented(Exception):
    pass


class Explainer(ABC):
    @abstractmethod
    def explain(self, net, data, device: torch.device):
        pass

    @abstractmethod
    def save_explanation(self, filepath: str, explanation):
        pass

    @staticmethod
    def create_explainer(method: ExplainerMethod, method_kwargs={}):
        class ConcreteExplainer(Explainer):
            def __init__(self, method, kwargs):
                self.__dict__.update(kwargs)
                self.method = method
                match self.method:
                    case ExplainerMethod.SHAP_DEEP_EXPLAINER:
                        self.explain = calc_shap_deepexplainer_attribution  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_INTEGRATED_GRADIENTS:
                        self.explain = calc_captum_integrated_gradients  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_SALIENCY:
                        self.explain = calc_captum_saliency  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_DEEPLIFT:
                        self.explain = calc_captum_deeplift  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_DEEPLIFT_SHAP:
                        self.explain = calc_captum_deeplift_shap  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_GRADIENT_SHAP:
                        self.explain = calc_captum_gradient_shap  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_INPUT_X_GRADIENT:
                        self.explain = calc_captum_input_x_gradient  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_GUIDED_BACKPROP:
                        self.explain = calc_captum_guided_backprop  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_GUIDED_GRADCAM:
                        self.explain = calc_captum_guided_gradcam  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_DECONVOLUTION:
                        self.explain = calc_captum_deconvolution  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.CAPTUM_LIME:
                        self.explain = calc_captum_lime  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.PYTORCH_GRAD_CAM:
                        self.explain = calc_pytorch_gradcam  # pyright: ignore[reportAttributeAccessIssue]
                    case ExplainerMethod.SHAP_GRADIENT_EXPLAINER:
                        self.explain = calc_shap_gradientexplainer_attribution  # pyright: ignore[reportAttributeAccessIssue]
                    case _:
                        raise ExplainerNotImplemented()

            def explain(self, net, data, device: torch.device):
                # ignore because pyright does not like these constructs, assumes code unreachable
                pass

            def save_explanation(self, filepath: str, explanation: Explanation):
                np.savez_compressed(
                    filepath,
                    attribution=explanation.attribution,
                    test_images=explanation.test_images,
                    attribution_predictions=explanation.attribution_predictions,
                )

        return ConcreteExplainer(method, method_kwargs)
