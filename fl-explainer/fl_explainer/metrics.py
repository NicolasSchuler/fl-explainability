import gzip
import pickle
import random
import time
from logging import DEBUG
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import quantus
import torch
from flwr.common import log

from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.constants import BACKGROUND_SIZE, IROF_SEGMENTS_SIZE
from fl_explainer.exceptions import (
    DirectoryNotFoundError,
    MetricNotImplemented,
    NotSupported,
)
from fl_explainer.explainer import Explainer
from fl_explainer.irof.scoring_metric import Measures
from fl_explainer.task import cifar10_classes, pytorch_transforms
from fl_explainer.utils import cleanup


class Metric:
    def __init__(self, model: torch.nn.Module, device: torch.device, explainer: Explainer):
        self.model = model.to(device)
        self.device = device
        self.explainer = explainer
        self.history = []

    def _explainer_func_captum(self, inputs, target, **kwargs):
        cleanup()
        if isinstance(inputs, torch.Tensor):
            attribution = self._explainer_func_callable(self.model, inputs, target, **kwargs)
            return torch.from_numpy(attribution)
        elif isinstance(inputs, Tuple):
            res = ()
            for i in inputs:
                log(DEBUG, f"[EXP]{i.shape}")
                log(DEBUG, f"[EXP]{target.shape}")
                attribution = self._explainer_func_callable(self.model, i, target, **kwargs)
                log(DEBUG, f"[EXP]{attribution.shape}")
                res = res + (torch.from_numpy(attribution),)
            return res
        else:
            raise ValueError("Inputs type not expected")

    def _explainer_func_callable(self, model: torch.nn.Module, inputs, targets, **kwargs):
        # TODO: Only AttributionExplanation are supported for now.
        cleanup()
        log(DEBUG, f"[Metric] Input Type: {type(inputs)}")
        log(DEBUG, f"[Metric] Input Shape: {inputs.shape}")
        log(DEBUG, f"[Metric] Target Shape: {targets.shape}")
        inputs_ = None
        targets_ = None
        if isinstance(inputs, torch.Tensor):
            inputs_ = inputs.float().requires_grad_(True)
        elif isinstance(inputs, np.ndarray):
            inputs_ = torch.from_numpy(inputs).requires_grad_(True)
        else:
            raise ValueError("Inputs not tensor nor numpy array")
        if isinstance(targets, torch.Tensor):
            targets_ = targets.long()
        elif isinstance(targets, np.ndarray):
            targets_ = torch.from_numpy(targets).long()
        else:
            raise ValueError("Targets not tensor nor numpy array")
        result = self.explainer.explain_with_input(
            model,
            self.device,
            inputs_,
            targets_,
            torch.from_numpy(kwargs["x_background"]),
            torch.from_numpy(kwargs["y_background"]),
        )

        attribution = result.attribution  # pyright: ignore
        log(DEBUG, f"[Metric] Attribution Shape: {attribution.shape}")
        if result.attribution.ndim == 5:  # pyright: ignore
            # SHAP Library case -> Gives per class attribution samples x class x channel x width x height
            predictions_index = result.attribution_predictions.argmax(axis=1)  # pyright: ignore
            attribution = np.sum(  # Quantus requires only one dimension for attribution
                np.transpose(
                    np.array(
                        [
                            result.attribution[i][predictions_index[i]]  # pyright: ignore
                            for i in range(len(result.attribution))  # pyright: ignore
                        ]
                    ),
                    axes=[0, 3, 1, 2],
                ),
                axis=1,
                keepdims=True,
            )
        elif result.attribution.ndim == 3:  # pyright: ignore
            # Pytorch gradcam gives only single value back  and squeezes -> samples x width x height
            attribution = np.expand_dims(attribution, axis=1)
        elif result.attribution.ndim == 4:  # pyright: ignore
            # swap color channel and Quantus requires only one dimension for attribution
            attribution = np.sum(np.transpose(attribution, axes=[0, 3, 1, 2]), axis=1, keepdims=True)
        else:
            raise Exception("Attribution dimension unknown")
        log(DEBUG, f"[Metric] Output Shape Attribution: {attribution.shape}")
        return attribution

    def score(
        self,
        metric: ExplainerMetrics,
        loader,
        sample_size: int = 10,
        x_batch: Optional[np.ndarray] | Optional[torch.Tensor] = None,
        y_batch: Optional[np.ndarray] | Optional[torch.Tensor] = None,
        a_batch: Optional[np.ndarray] | Optional[torch.Tensor] = None,
        one_per_class: bool = False,
        **kwargs,
    ):
        if x_batch is None:
            # Sample from loader
            x_batch, y_batch, x_background, y_background = self._sample_from_loader(loader, sample_size, one_per_class)
        else:
            raise NotImplementedError("Direct input of x_batch currently not implemented")
        call_kwargs = {
            "model": self.model,
            "x_batch": x_batch,
            "y_batch": y_batch,
            "device": self.device,
            "channel_first": True,
            "explain_func": self._explainer_func_callable,
            "explain_func_kwargs": {
                "x_background": x_background,
                "y_background": y_background,
            },
        }
        save_inputs = False
        if a_batch is not None:
            # TODO: Implement.
            raise NotImplementedError
        result = None
        start = time.perf_counter()
        match metric:
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_SUFFICIENCY:
                result = quantus.Sufficiency(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_INFIDELITY:
                result = quantus.Infidelity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY:
                result = quantus.Selectivity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS:
                result = quantus.Sparseness(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_COMPLEXITY_EFFECTIVE:
                result = quantus.EffectiveComplexity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY:
                result = quantus.MaxSensitivity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY:
                result = quantus.AvgSensitivity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_AXIOMATIC_NON_SENSITIVITY:
                result = quantus.NonSensitivity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_CONSISTENCY:
                result = quantus.Consistency(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION:
                result = quantus.RegionPerturbation(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE:
                result = quantus.LocalLipschitzEstimate(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_CONTINUITY:
                result = quantus.Continuity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION:
                result = quantus.FaithfulnessCorrelation(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_IROF:
                result = quantus.IROF(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD:
                result = quantus.ROAD(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY:
                result = quantus.Monotonicity(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_MONOTONICITY_CORRELATION:
                result = quantus.MonotonicityCorrelation(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT:
                result = quantus.MPRT(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_RANDOMISATION_RANDOM_LOGIT:
                result = quantus.RandomLogit(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_AXIOMATIC_COMPLETENESS:
                result = quantus.Completeness(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_RANDOMISATION_SMOOTH_MPRT:
                result = quantus.SmoothMPRT(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_RANDOMISATION_EFFICIENT_MPRT:
                result = quantus.EfficientMPRT(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_AXIOMATIC_INPUT_INVARIANCE:
                raise MetricNotImplemented
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_SENSITIVITY_N:
                result = quantus.SensitivityN(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE:
                result = quantus.FaithfulnessEstimate(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING:
                save_inputs = True
                result = quantus.PixelFlipping(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_LOCALISATION_RELEVANCE_MASS_ACCURACY:
                result = quantus.RelevanceMassAccuracy(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_LOCALISATION_RELEVANCE_RANK_ACCURACY:
                result = quantus.RelevanceRankAccuracy(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_OUTPUT_STABILITY:
                result = quantus.RelativeOutputStability(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_INPUT_STABILITY:
                result = quantus.RelativeInputStability(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_LOCALISATION_POINTING_GAME:
                result = quantus.PointingGame(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_LOCALISATION_TOP_K_INTERSECTION:
                result = quantus.TopKIntersection(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_LOCALISATION_FOCUS:
                result = quantus.Focus(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_LOCALISATION_AUC:
                result = quantus.AUC(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_LOCALISATION_ATTRIBUTION:
                result = quantus.AttributionLocalisation(**kwargs)(**call_kwargs)
            case ExplainerMetrics.QUANTUS_ROBUSTNESS_RELATIVE_REPRESENTATION_STABILITY:
                result = quantus.RelativeRepresentationStability(**kwargs)(**call_kwargs)
            case ExplainerMetrics.PYTORCH_GRADCAM_ROAD_MOST_RELEVANT_FIRST:
                if self.explainer._get_explainer_method() not in ExplainerMethods.get_gradcam_methods():
                    raise NotSupported
                from pytorch_grad_cam.metrics.road import ROADMostRelevantFirst

                cam_metric = ROADMostRelevantFirst(percentile=75)
                inputs, attribution, targets = self.explainer._get_explainer_func()(
                    self.model,
                    None,
                    self.device,
                    torch.from_numpy(x_batch).requires_grad_(True),
                    torch.from_numpy(y_batch),
                    torch.from_numpy(x_background),
                    torch.from_numpy(y_background),
                    return_raw=True,
                )
                result = cam_metric(
                    inputs.detach(),
                    attribution,
                    targets,
                    self.model,
                    return_visualization=False,
                )
            case ExplainerMetrics.PYTORCH_GRADCAM_ROAD_LEAST_RELEVANT_FIRST:
                if self.explainer._get_explainer_method() not in ExplainerMethods.get_gradcam_methods():
                    raise NotSupported
                from pytorch_grad_cam.metrics.road import ROADLeastRelevantFirst

                cam_metric = ROADLeastRelevantFirst(percentile=75)
                inputs, attribution, targets = self.explainer._get_explainer_func()(
                    self.model,
                    None,
                    self.device,
                    torch.from_numpy(x_batch).requires_grad_(True),
                    torch.from_numpy(y_batch),
                    torch.from_numpy(x_background),
                    torch.from_numpy(y_background),
                    return_raw=True,
                )
                result = cam_metric(
                    inputs.detach(),
                    attribution,
                    targets,
                    self.model,
                    return_visualization=False,
                )
            case ExplainerMetrics.CAPTUM_INFIDELITY:
                from captum.metrics import infidelity

                x = torch.from_numpy(x_batch).float().to(self.device).requires_grad_(True)
                y = torch.from_numpy(y_batch).long().to(self.device)
                attribution = self._explainer_func_callable(
                    self.model,
                    x,
                    y,
                    x_background=x_background,
                    y_background=y_background,
                )
                # Add padding to attribution because captum requires attribution and input to be the same shape
                padding = np.zeros((10, 1, 32, 32))
                attribution_ = (
                    torch.from_numpy(np.append(np.append(attribution, padding, axis=1), padding, axis=1))
                    .to(self.device)
                    .float()
                )
                result = (
                    infidelity(
                        forward_func=self.model.to(self.device),
                        inputs=x,
                        attributions=attribution_,
                        target=y,
                        **kwargs,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            case ExplainerMetrics.CAPTUM_SENSITIVITY:
                from captum.metrics import sensitivity_max

                result = (
                    sensitivity_max(
                        explanation_func=self._explainer_func_captum,
                        inputs=torch.from_numpy(x_batch).float().requires_grad_(True),
                        target=torch.from_numpy(y_batch).long(),
                        x_background=x_background,
                        y_background=y_background,
                        **kwargs,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            case ExplainerMetrics.IROF:
                black = torch.zeros(3).to(self.device)
                measure = Measures(
                    self.model,
                    batch_size=len(x_batch),
                    irof_segments=IROF_SEGMENTS_SIZE,
                    normalize=True,
                    baseline_color=black,
                )
                attribution = self._explainer_func_callable(
                    self.model,
                    x_batch,
                    y_batch,
                    x_background=x_background,
                    y_background=y_background,
                )
                x = torch.from_numpy(x_batch).to(self.device).requires_grad_(True)
                y = torch.from_numpy(y_batch).to(self.device)
                a = torch.from_numpy(attribution).to(self.device)
                score, iterations = measure.compute_batch(x, a, y, IAUC=False, DAUC=False)["IROF"]
                iterations_np = torch.stack(iterations).detach().cpu().numpy()
                result = {"score": score.detach().cpu().numpy(), "iterations": iterations_np}
            case ExplainerMetrics.IAUC:
                black = torch.zeros(3).to(self.device)
                measure = Measures(
                    self.model,
                    batch_size=len(x_batch),
                    irof_segments=IROF_SEGMENTS_SIZE,
                    normalize=True,
                    baseline_color=black,
                )
                attribution = self._explainer_func_callable(
                    self.model,
                    x_batch,
                    y_batch,
                    x_background=x_background,
                    y_background=y_background,
                )
                x = torch.from_numpy(x_batch).to(self.device).requires_grad_(True)
                y = torch.from_numpy(y_batch).to(self.device)
                a = torch.from_numpy(attribution).to(self.device)
                score, iterations = measure.compute_batch(x, a, y, IROF=False, DAUC=False)["IAUC"]
                iterations_np = torch.stack(iterations).detach().cpu().numpy()
                result = {"score": score.detach().cpu().numpy(), "iterations": iterations_np}
            case ExplainerMetrics.DAUC:
                black = torch.zeros(3).to(self.device)
                measure = Measures(
                    self.model,
                    batch_size=len(x_batch),
                    irof_segments=IROF_SEGMENTS_SIZE,
                    normalize=True,
                    baseline_color=black,
                )
                attribution = self._explainer_func_callable(
                    self.model,
                    x_batch,
                    y_batch,
                    x_background=x_background,
                    y_background=y_background,
                )
                x = torch.from_numpy(x_batch).to(self.device).requires_grad_(True)
                y = torch.from_numpy(y_batch).to(self.device)
                a = torch.from_numpy(attribution).to(self.device)
                score, iterations = measure.compute_batch(x, a, y, IAUC=False, IROF=False)["DAUC"]
                iterations_np = torch.stack(iterations).detach().cpu().numpy()
                result = {"score": score.detach().cpu().numpy(), "iterations": iterations_np}
            case _:
                raise MetricNotImplemented
        end = time.perf_counter()
        entry = {
            "metric": str(metric),
            "result": result,
            "time": end - start,
        }
        if save_inputs:
            entry["x_batch"] = np.copy(x_batch)
            entry["y_batch"] = np.copy(y_batch)

        self.history.append(entry)
        return result

    def _sample_from_loader(
        self,
        loader,
        sample_size: int = 10,
        one_per_class: Optional[bool] = False,
    ):
        log(DEBUG, "[Metric] Sample from loader")
        assert sample_size <= len(loader) and BACKGROUND_SIZE <= len(loader)
        sample_list_test_images = []
        if one_per_class:
            idxs = {}
            for idx, data in enumerate(loader):
                if len(idxs) == cifar10_classes:
                    # gathered one sample from each class
                    break
                label = data["label"]
                if label not in idxs.keys():
                    idxs[label] = idx
                else:
                    continue
            sample_list_test_images = [idxs[key] for key in sorted(idxs)]
        else:
            sample_list_test_images = random.sample(range(len(loader)), sample_size)
        sample_list_background_images = random.sample(range(len(loader)), BACKGROUND_SIZE)
        test_images = np.array([pytorch_transforms(loader[i]["img"]) for i in sample_list_test_images])
        test_labels = np.array([loader[i]["label"] for i in sample_list_test_images])
        background_images = np.array([pytorch_transforms(loader[i]["img"]) for i in sample_list_background_images])
        background_labels = np.array([loader[i]["label"] for i in sample_list_background_images])

        return test_images, test_labels, background_images, background_labels

    def save(self, metric, filepath: Path, compressed: bool = False):
        log(DEBUG, f"[Metric] Save Metric: {filepath}")
        if not filepath.parent.exists():
            raise DirectoryNotFoundError
        store_method = open
        if compressed:
            store_method = gzip.open
            filepath = filepath.parent / (filepath.name + ".pickle.gz")
        else:
            filepath = filepath.parent / (filepath.name + ".pickle")

        with store_method(filepath, "wb") as outp:
            pickle.dump(metric, outp, pickle.HIGHEST_PROTOCOL)

        log(DEBUG, "[Metric] Save Metric: Completed")

    def save_last(self, filepath: Path, compressed: bool = False):
        assert len(self.history) >= 1
        self.save(self.history[-1], filepath, compressed)

    def save_history(self, filepath: Path, compressed: bool = False):
        log(DEBUG, f"[Metric] Save History: {filepath}")
        if not filepath.parent.exists():
            raise DirectoryNotFoundError

        store_method = open
        if compressed:
            store_method = gzip.open
            filepath = filepath.parent / (filepath.name + "pickle.gz")
        else:
            filepath = filepath.parent / (filepath.name + ".pickle")

        with store_method(filepath, "wb") as outp:
            pickle.dump(self.history, outp, pickle.HIGHEST_PROTOCOL)
        log(DEBUG, "[Metric] Save History: Completed")
