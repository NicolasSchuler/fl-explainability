import random
from typing import Optional

import numpy as np
import quantus
import torch

from fl_explainer.common import ExplainerMetrics
from fl_explainer.constants import BACKGROUND_SIZE
from fl_explainer.exceptions import MetricNotImplemented
from fl_explainer.task import pytorch_transforms


class Metric:
    def __init__(self, model, device, explainer):
        self.model = model.to(device)
        self.device = device
        self.explainer = explainer

    def _explainer_func_callable(self, model, inputs, targets, **kwargs):
        result = self.explainer.explain_with_input(
            model,
            self.device,
            torch.from_numpy(inputs),
            torch.from_numpy(targets),
            torch.from_numpy(kwargs["x_background"]),
            torch.from_numpy(kwargs["y_background"]),
        )

        # SHAP Library case
        if result.attribution.ndim == 5:
            predictions_index = result.attribution_predictions.argmax(axis=0)
            attribution = np.array(
                [
                    result.attribution[i][predictions_index[i]]
                    for i in range(len(result.attribution))
                ]
            )
            # swap color channel
            attribution = np.transpose(attribution, axes=[0, 3, 1, 2])
            return attribution
        return result.attribution

    def score(
        self,
        metric: ExplainerMetrics,
        loader,
        sample_size: Optional[int] = 10,
        x_batch: Optional[np.ndarray] | Optional[torch.Tensor] = None,
        y_batch: Optional[np.ndarray] | Optional[torch.Tensor] = None,
        a_batch: Optional[np.ndarray] | Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if x_batch is None:
            # Sample from loader
            x_batch, y_batch, x_background, y_background = self._sample_from_loader(
                loader, sample_size
            )
        else:
            raise Exception("Direct input of x_batch currently not implemented")
        call_kwargs = {
            "model": self.model,
            "x_batch": x_batch,
            "y_batch": y_batch,
            "device": self.device,
            "explain_func": self._explainer_func_callable,
            "explain_func_kwargs": {
                "x_background": x_background,
                "y_background": y_background,
            },
        }
        if a_batch is not None:
            # TODO: Implemented
            raise NotImplementedError
        match metric:
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_SUFFICIENCY:
                return quantus.Sufficiency(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_INFIDELITY:
                return quantus.Infidelity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY:
                return quantus.Selectivity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS:
                return quantus.Sparseness(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_COMPLEXITY_EFFECTIVE:
                return quantus.EffectiveComplexity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY:
                return quantus.MaxSensitivity(**kwargs)(**call_kwargs)
            case _:
                raise MetricNotImplemented

    def _sample_from_loader(self, loader, sample_size):
        assert sample_size <= len(loader) and BACKGROUND_SIZE <= len(loader)
        # TODO: Possible set to fixed set
        sample_list_test_images = random.sample(range(len(loader)), sample_size)
        sample_list_background_images = random.sample(
            range(len(loader)), BACKGROUND_SIZE
        )
        test_images = np.array(
            [pytorch_transforms(loader[i]["img"]) for i in sample_list_test_images]
        )
        test_labels = np.array([loader[i]["label"] for i in sample_list_test_images])
        background_images = np.array(
            [
                pytorch_transforms(loader[i]["img"])
                for i in sample_list_background_images
            ]
        )
        background_labels = np.array(
            [loader[i]["label"] for i in sample_list_background_images]
        )

        return test_images, test_labels, background_images, background_labels
