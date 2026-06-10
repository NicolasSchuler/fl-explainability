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
from captum.robust import FGSM, PGD, AttackComparator
from flwr.common import log

from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.constants import BACKGROUND_SIZE, IROF_SEGMENTS_SIZE
from fl_explainer.exceptions import (
    DirectoryNotFoundError,
    MetricNotImplemented,
    NotSupported,
)
from fl_explainer.metrics.irof.scoring_metric import Measures
from fl_explainer.task import cifar10_classes, pytorch_transforms
from fl_explainer.utils import cleanup
from fl_explainer.xai.explainer import Explainer
from fl_explainer.xai.explanation import AttributionExplanation


class Metric:
    def __init__(self, model: torch.nn.Module, device: torch.device, explainer: Explainer):
        self.model = model.to(device)
        self.device = device
        self.explainer = explainer
        self.history = []

    def _explainer_func_captum(self, inputs, target, **kwargs):
        if isinstance(inputs, torch.Tensor):
            attribution = self._explainer_func_callable(self.model, inputs, target, **kwargs)
            return torch.from_numpy(attribution)
        elif isinstance(inputs, Tuple):
            res = ()
            for i in inputs:
                attribution = self._explainer_func_callable(self.model, i, target, **kwargs)
                res = res + (torch.from_numpy(attribution),)
            return res
        else:
            raise ValueError("Inputs type not expected")

    def _explainer_func_callable(self, model: torch.nn.Module, inputs, targets, **kwargs):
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
        assert isinstance(result, AttributionExplanation)

        attribution = result.attribution  # pyright: ignore
        log(DEBUG, f"[Metric] Attribution Shape: {attribution.shape}")
        if result.attribution.ndim == 5:  # pyright: ignore
            # SHAP Library case -> Gives per class attribution samples x class x channel x width x height
            predictions_index = result.attribution_predictions.argmax(axis=1)  # pyright: ignore
            log(DEBUG, f"[Metric] Predictions Index: {predictions_index}")
            log(DEBUG, f"[Metric] Attribution Shape: {result.attribution.shape}")
            number_samples = len(inputs)
            # ->number_samples X Input shape (w,h,c)

            attribution = np.array([result.attribution[i][predictions_index[i]] for i in range(number_samples)])
            log(DEBUG, f"[Metric] After Selection: {attribution.shape}")
            # ->number_samples X input shape (w, h, 1)
            attribution = np.sum(attribution, axis=3, keepdims=True)
            log(DEBUG, f"[Metric] After summation: {attribution.shape}")
            # ->number_samples X shape (1, w, h)
            attribution = np.transpose(attribution, axes=(0, 3, 1, 2))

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
        batch_size: int = 128,
        **kwargs,
    ):
        if x_batch is None:
            # Sample from loader
            x_batch, y_batch, x_background, y_background = self._sample_from_loader(loader, sample_size, one_per_class)
        else:
            # assert x_batch is not None
            # assert y_batch is not None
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
            "batch_size": batch_size,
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
                        inputs=torch.from_numpy(x_batch).float(),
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
                black = torch.zeros(3, device=self.device)
                measure = Measures(
                    self.model,
                    batch_size=len(x_batch),
                    irof_segments=IROF_SEGMENTS_SIZE,
                    normalize=True,
                    baseline_color=black,
                    clip01=True,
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
                score, iterations = measure.compute_batch(x, a, y, IAUC=False, DAUC=False)["IROF"]  # type:ignore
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
                    clip01=True,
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
                score, iterations = measure.compute_batch(x, a, y, IROF=False, DAUC=False)["IAUC"]  # type:ignore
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
                    clip01=True,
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
                score, iterations = measure.compute_batch(x, a, y, IAUC=False, IROF=False)["DAUC"]  # type:ignore
                iterations_np = torch.stack(iterations).detach().cpu().numpy()
                result = {"score": score.detach().cpu().numpy(), "iterations": iterations_np}
            case ExplainerMetrics.CAPTUM_ATTACK_COMPARATOR:
                import torchvision.transforms as transforms

                pgd = PGD(self.model, torch.nn.CrossEntropyLoss(reduction="none"), lower_bound=-1, upper_bound=1)
                fgsm = FGSM(self.model, lower_bound=-1, upper_bound=1)

                def attack_metric(model_out, target):
                    log(DEBUG, f"Model out: {model_out}")
                    if isinstance(target, int):
                        target = torch.tensor([target]).long().to(self.device)
                    reshaped_target = target.reshape(len(target), 1)
                    logit = torch.gather(model_out, 1, reshaped_target).detach()
                    _, pred = torch.max(model_out, dim=1)
                    acc = (pred == target).float()
                    softmax_score = torch.gather(
                        torch.nn.functional.softmax(model_out, dim=0), 1, reshaped_target
                    ).detach()
                    # Use a plain tuple instead of a namedtuple. Captum's AttackComparator
                    # summary for namedtuple metrics stores a dynamically-created ModelResults
                    # type which is not pickleable across process boundaries.
                    return (acc, logit, softmax_score)

                normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                comparator = AttackComparator(forward_func=self.model, metric=attack_metric, preproc_fn=normalize)
                comparator.add_attack(transforms.RandomRotation(degrees=30), "Random Rotation", num_attempts=100)
                comparator.add_attack(transforms.GaussianBlur(kernel_size=3), "Gaussian Blur", num_attempts=100)
                comparator.add_attack(
                    fgsm,
                    "FGSM",
                    attack_kwargs={"epsilon": 0.15},
                    apply_before_preproc=False,
                    additional_attack_arg_names=["target"],
                    num_attempts=100,
                )
                comparator.add_attack(
                    pgd,
                    "PGD",
                    num_attempts=100,
                    apply_before_preproc=False,
                    attack_kwargs={"radius": 0.13, "step_size": 0.02, "step_num": 10},
                    additional_attack_arg_names=["target"],
                )
                comparator.evaluate(
                    torch.from_numpy(x_batch).to(self.device),
                    target=torch.from_numpy(y_batch).long().to(self.device),
                    perturbations_per_eval=10,
                )
                result = comparator.summary()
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

    def __del__(self):
        del self.history
        del self.model
        del self.explainer
        cleanup()

    def _sample_from_loader(
        self,
        loader,
        sample_size: int = 10,
        one_per_class: Optional[bool] = False,
    ):
        log(DEBUG, "[Metric] Sample from loader")
        len_loader = sum(1 for _ in loader)
        assert sample_size <= len_loader and BACKGROUND_SIZE <= len_loader
        sample_list_test_images = []
        if one_per_class:
            idxs = {}
            for idx, data in enumerate(loader):
                if len(idxs) == len(cifar10_classes):
                    # gathered one sample from each class
                    break
                label = data["label"]
                if label not in idxs.keys():
                    idxs[label] = idx
                else:
                    continue
            sample_list_test_images = [idxs[key] for key in sorted(idxs)]
        else:
            sample_list_test_images = sorted(random.sample(range(len_loader), sample_size))

        sample_list_background_images = sorted(random.sample(range(len_loader), BACKGROUND_SIZE))

        test_data = [
            (pytorch_transforms(x["img"]), x["label"]) for idx, x in enumerate(loader) if idx in sample_list_test_images
        ]
        background_data = [
            (pytorch_transforms(x["img"]), x["label"])
            for idx, x in enumerate(loader)
            if idx in sample_list_background_images
        ]

        test_images, test_labels = zip(*test_data)
        background_images, background_labels = zip(*background_data)

        return np.array(test_images), np.array(test_labels), np.array(background_images), np.array(background_labels)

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
