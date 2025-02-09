from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional, Sequence
from captum.robust import FGSM, PGD
from fl_explainer.constants import IROF_SEGMENTS_SIZE, LR
from fl_explainer.metrics.irof.scoring_metric import Measures
from fl_explainer.metrics.metrics import Metric
from fl_explainer.utils import perturb_fn_random_noise
from flwr.common import log
from logging import INFO
from fl_explainer.xai.explainer import Explainer
from fl_explainer.xai.explanation import AttributionExplanation, Explanation
import quantus
from skimage.color import rgb2gray
import torch
import numpy as np
import cvxpy as cp
import torchvision
from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.utils import _perturb_fn_squares
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import (
    AutoAttack,
    AutoConjugateGradient,
    AutoProjectedGradientDescent,
    BasicIterativeMethod,
    CarliniL2Method,
    DeepFool,
    ElasticNet,
    FastGradientMethod,
    MomentumIterativeMethod,
    NewtonFool,
    RescalingAutoConjugateGradient,
    SaliencyMapMethod,
    ShadowAttack,
    SpatialTransformation,
    SquareAttack,
    ZooAttack,
)
from scipy import integrate


class OptimizerStrategy[T, V](ABC):
    @abstractmethod
    def optimize(self, input: T, target: V, **kwargs: dict[str, Any]) -> Explanation:
        pass


class AvgOptimizer(OptimizerStrategy):
    def __init__(self, net, explainers: list[Explainer], device):
        self.explainers = explainers
        self.net = net
        self.device = device

    def optimize(
        self, input: Optional[torch.Tensor] = None, target: Optional[torch.Tensor] = None, **kwargs: dict[str, Any]
    ) -> Explanation:
        explanations = []
        loader = kwargs.pop("loader", None)
        for explainer in self.explainers:
            if loader is None:
                assert input is not None
                assert target is not None
                explanation = explainer.explain(
                    self.net, None, self.device, x_batch=input.to(self.device), y_batch=target.to(self.device)
                )
            else:
                explanation = explainer.explain(self.net, loader, self.device)

            explanations.append(explanation)  # type: ignore
        mean = np.mean(np.stack([e.attribution for e in explanations]), axis=0)
        prediction = np.mean(np.stack([e.attribution_predictions for e in explanations]), axis=0)
        return AttributionExplanation(
            attribution=mean,
            test_images=explanations[0].test_images,
            test_labels=explanations[0].test_labels,
            attribution_predictions=prediction,
        )


class VarOptimizer(OptimizerStrategy):
    def __init__(self, net, explainers: list[Explainer], device):
        self.explainers = explainers
        self.net = net
        self.device = device

    def optimize(
        self, input: Optional[torch.Tensor] = None, target: Optional[torch.Tensor] = None, **kwargs: dict[str, Any]
    ) -> Explanation:
        explanations = []
        epsilon = kwargs.pop("expsilon", 1e-3)
        loader = kwargs.pop("loader", None)
        for explainer in self.explainers:
            if loader is None:
                assert input is not None
                assert target is not None
                explanation = explainer.explain(
                    self.net, None, self.device, x_batch=input.to(self.device), y_batch=target.to(self.device)
                )
            else:
                explanation = explainer.explain(self.net, loader, self.device)
            explanations.append(explanation)  # type: ignore
        std = np.std(np.stack([e.attribution for e in explanations]))
        mean = np.mean(np.stack([e.attribution for e in explanations]), axis=0) / (std + epsilon)  # type: ignore
        prediction = np.mean(np.stack([e.attribution_predictions for e in explanations]), axis=0)
        log(INFO, f"Result: {mean}")
        return AttributionExplanation(
            attribution=mean,
            test_images=explanations[0].test_images,
            test_labels=explanations[0].test_labels,
            attribution_predictions=prediction,
        )


@dataclass
class MetricsOptimizerHistory:
    number_classes: int
    entries: dict
    max_entries: int = 20


class MetricsOptimizer(OptimizerStrategy):
    def __init__(
        self,
        net,
        explainers: Sequence[Explainer],
        metrics: Sequence[ExplainerMetrics],
        metrics_kwargs,
        num_classes: int,
        device,
        epsilon=1e-6,
    ):
        self.net = net
        self.explainers = explainers
        self.metrics = metrics
        self.metrics_kwargs = metrics_kwargs
        self.num_classes = num_classes
        self.device = device
        self.history = MetricsOptimizerHistory(self.num_classes, {})
        self.epsilon = epsilon
        self.num_samples = 10
        self.perturb_radius = 0.1

    def optimize(
        self, input: Optional[torch.Tensor] = None, target: Optional[torch.Tensor] = None, **kwargs: dict[str, Any]
    ) -> Explanation:
        loader = kwargs.pop("loader", None)
        assert loader is not None  # currently not supported without loader
        explanations = []
        test_images = []
        test_labels = []
        for explainer in self.explainers:
            explanation = explainer.explain(self.net, loader, self.device)
            # Undo post-processing
            explanation.test_images = (np.swapaxes(np.swapaxes(explanation.test_images, 2, 1), -1, 1) - 0.5) * 2
            explanation.attribution = np.swapaxes(np.swapaxes(explanation.attribution, 2, 1), -1, 1)
            # Norm attribution
            x = explanation.attribution
            explanation.attribution = (x - x.mean(axis=(0, 1, 2), keepdims=True)) / x.std(axis=(0, 1, 2), keepdims=True)
            test_images.append(explanation.test_images)
            test_labels.append(explanation.test_labels)
            explanations.append(explanation.attribution)  # type: ignore

        nd_attr = np.array(explanations)
        assert all(np.array_equal(test_images[0], t) for t in test_images)
        assert all(np.array_equal(test_labels[0], t) for t in test_labels)
        test_images = test_images[0]
        class_attr = {}
        for i in range(self.num_classes):
            class_attr[i] = nd_attr[:, i :: self.num_classes]  # get class i from each explainer

        weights = {}
        for metric in self.metrics:
            match metric:
                case ExplainerMetrics.CAPTUM_INFIDELITY:
                    weights[ExplainerMetrics.CAPTUM_INFIDELITY] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        gamma_perts = []
                        for i in range(self.num_samples):
                            gamma_perts.append(
                                torchvision.transforms.Normalize(mean=0.5, std=0.5)(
                                    _perturb_fn_squares(torch.from_numpy(np.copy(test_images[c])).to(self.device))
                                )
                            )
                        gamma_perts = torch.stack(gamma_perts)
                        out = self.net(gamma_perts)
                        gamma_preds = torch.argmax(out, 1).detach().cpu().numpy()
                        phi = phi.reshape((len(self.explainers), 1 * 3 * 32 * 32)).T
                        gamma_perts = gamma_perts.reshape((self.num_samples, 3 * 32 * 32)).detach().cpu().numpy()
                        try:
                            weights[ExplainerMetrics.CAPTUM_INFIDELITY][c] = self._csolve_infidelity(
                                gamma_perts, phi, gamma_preds
                            )
                        except cp.error.SolverError:
                            res = []
                            for e in self.explainers:
                                metric_instance = Metric(self.net, self.device, e)
                                metric_result = metric_instance.score(
                                    metric,
                                    loader=loader,
                                    one_per_class=True,
                                    **self.metrics_kwargs[metric],
                                )
                                res.append(metric_result)
                            r = np.array(res)
                            w = np.zeros_like(r)
                            # Just choose best -> minimum
                            w[r.argmin(0), np.arange(len(r[0]))] = 1
                            for c in class_attr.keys():
                                assert w[:, c].shape == (len(self.explainers),)
                                weights[ExplainerMetrics.CAPTUM_INFIDELITY][c] = w[:, c]

                case ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD] = {}
                    for c in class_attr.keys():
                        # https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/faithfulness/road.py
                        phi_all = np.copy(class_attr[c])
                        phis = []
                        g1s = []
                        g2s = []
                        for i in range(len(self.explainers)):
                            phi = phi_all[i]
                            gamma_perts = []

                            # Flatten the attributions.
                            batch_size = phi.shape[0]
                            a_batch = phi.reshape(batch_size, -1)
                            a_size = len(phi.flatten())

                            # Get indices of sorted attributions (descending).
                            ordered_indices = np.argsort(-a_batch, axis=1)
                            perts = []
                            for p in list(range(1, 100, 1)):
                                top_k_indices = ordered_indices[:, : int(a_size * p / 100)]

                                x_perturbed = []
                                for x_element, top_k_index in zip(
                                    np.expand_dims(np.copy(test_images[c]), axis=0), top_k_indices
                                ):
                                    x_perturbed_element = quantus.baseline_replacement_by_indices(  # type: ignore
                                        arr=x_element,
                                        indices=top_k_index,
                                        perturb_baseline=0,
                                        indexed_axes=np.arange(0, 3).tolist(),
                                    )
                                    x_perturbed.append(x_perturbed_element - test_images[c])
                                perts.append(np.stack(x_perturbed, axis=0))
                            p = np.concatenate(perts, axis=0)
                            g1 = (p - np.expand_dims(np.copy(test_images[c]), axis=0)).reshape((99, 3 * 32 * 32))
                            g2 = (
                                (torch.argmax(self.net(torch.from_numpy(p).to(self.device)), 1) == c)
                                .detach()
                                .cpu()
                                .numpy()
                            )
                            phis.append(phi)
                            g1s.append(g1)
                            g2s.append(g2)
                        phi = np.stack(phis, axis=0).reshape(len(self.explainers), 3 * 32 * 32).T
                        g1 = np.stack(g1s, axis=0)
                        g2 = np.stack(g2s, axis=0)
                        try:
                            weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD][c] = self._csolve_infidelity(
                                g1, phi, g2
                            )
                        except cp.error.SolverError:
                            w = np.zeros((len(self.explainers),))
                            w[np.argmax(np.sum(g2, axis=1))] = 1
                            weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD][c] = w

                case ExplainerMetrics.CAPTUM_ATTACK_COMPARATOR:
                    weights[ExplainerMetrics.CAPTUM_ATTACK_COMPARATOR] = {}
                    criterion = torch.nn.CrossEntropyLoss().to(self.device)
                    optimizer = torch.optim.Adam(self.net.parameters(), lr=LR)
                    classifier = PyTorchClassifier(
                        model=self.net,
                        loss=criterion,
                        optimizer=optimizer,
                        input_shape=(3, 32, 32),
                        nb_classes=self.num_classes,
                        clip_values=(-1, 1),
                    )
                    for c in class_attr.keys():
                        # number_attacks = 4
                        phi = np.copy(class_attr[c])
                        gamma_perts = []
                        classes = list(range(0, self.num_classes))
                        classes.remove(c)
                        # PGD-Attack
                        pgd = PGD(self.net, torch.nn.CrossEntropyLoss(reduction="none"), lower_bound=-1, upper_bound=1)
                        # FGSM-Attack
                        fgsm = FGSM(self.net, lower_bound=-1, upper_bound=1)
                        pert_pgd = pgd.perturb(
                            torch.from_numpy(np.copy(test_images[c])).unsqueeze(0).to(self.device),
                            target=torch.tensor([c]).long().to(self.device),
                            step_num=10,
                            radius=0.13,
                            step_size=0.02,
                        ).squeeze(0)
                        pert_fgsm = fgsm.perturb(
                            torch.from_numpy(np.copy(test_images[c])).unsqueeze(0).to(self.device),
                            target=torch.tensor([c]).long().to(self.device),
                            epsilon=0.15,
                        ).squeeze(0)
                        # Rotation
                        rot = torchvision.transforms.RandomRotation(degrees=20)
                        # Gaus-Blur
                        gaus = torchvision.transforms.GaussianBlur(kernel_size=3)
                        pert_rot = (
                            rot(torch.from_numpy(np.copy(test_images[c])).unsqueeze(0)).to(self.device).squeeze(0)
                        )
                        pert_gaus = (
                            gaus(torch.from_numpy(np.copy(test_images[c])).unsqueeze(0)).to(self.device).squeeze(0)
                        )

                        # Auto-Attack
                        auto_attack = AutoAttack(estimator=classifier)
                        pert_auto_attack = (
                            torch.from_numpy(auto_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0)))
                            .squeeze(0)
                            .to(self.device)
                        )

                        # Auto-Conjugated-Gradient-Attack
                        auto_conj_grad_attack = AutoConjugateGradient(estimator=classifier)
                        pert_auto_conj_grad_attack = (
                            torch.from_numpy(
                                auto_conj_grad_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        # Auto-Projected-Gradient-Descent
                        auto_proj_grad_attack = AutoProjectedGradientDescent(estimator=classifier)
                        pert_auto_proj_grad_attack = (
                            torch.from_numpy(
                                auto_proj_grad_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        carlini_attack = CarliniL2Method(classifier=classifier)
                        pert_carlini_attack = (
                            torch.from_numpy(carlini_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0)))
                            .squeeze(0)
                            .to(self.device)
                        )

                        deepfool_attack = DeepFool(classifier=classifier)
                        pert_deepfool_attack = (
                            torch.from_numpy(
                                deepfool_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        fastgradient_attack = FastGradientMethod(estimator=classifier)
                        pert_fastgradient_attack = (
                            torch.from_numpy(
                                fastgradient_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        iterative_method_attack = BasicIterativeMethod(estimator=classifier)
                        pert_iterative_method_attack = (
                            torch.from_numpy(
                                iterative_method_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        momentum_fgsm = MomentumIterativeMethod(estimator=classifier)
                        pert_momentum_fgsm = (
                            torch.from_numpy(momentum_fgsm.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0)))
                            .squeeze(0)
                            .to(self.device)
                        )

                        newtonfool = NewtonFool(classifier=classifier)
                        pert_newtonfool = (
                            torch.from_numpy(newtonfool.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0)))
                            .squeeze(0)
                            .to(self.device)
                        )

                        rescale_agg_attack = RescalingAutoConjugateGradient(estimator=classifier)
                        pert_rescale_agg_attack = (
                            torch.from_numpy(
                                rescale_agg_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        saliency_map_attack = SaliencyMapMethod(classifier=classifier)
                        pert_saliency_map_attack = (
                            torch.from_numpy(
                                saliency_map_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        shadow_attack = ShadowAttack(estimator=classifier)
                        pert_shadow_attack = (
                            torch.from_numpy(shadow_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0)))
                            .squeeze(0)
                            .to(self.device)
                        )

                        spatial_transformation_attack = SpatialTransformation(classifier=classifier)
                        pert_spatial_transformation_attack = (
                            torch.from_numpy(
                                spatial_transformation_attack.generate(
                                    x=np.expand_dims(np.copy(test_images[c]), axis=0)
                                )
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        square_attack = SquareAttack(estimator=classifier)
                        pert_square_attack = (
                            torch.from_numpy(square_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0)))
                            .squeeze(0)
                            .to(self.device)
                        )

                        zoo_attack = ZooAttack(classifier=classifier)
                        pert_zoo_attack = (
                            torch.from_numpy(zoo_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0)))
                            .squeeze(0)
                            .to(self.device)
                        )

                        elasticnet_attack = ElasticNet(classifier=classifier)
                        pert_elasticnet_attack = (
                            torch.from_numpy(
                                elasticnet_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                            )
                            .squeeze(0)
                            .to(self.device)
                        )

                        attacks = [
                            pert_pgd,
                            pert_fgsm,
                            pert_rot,
                            pert_gaus,
                            pert_auto_attack,
                            pert_auto_conj_grad_attack,
                            pert_auto_proj_grad_attack,
                            pert_carlini_attack,
                            pert_deepfool_attack,
                            pert_fastgradient_attack,
                            pert_iterative_method_attack,
                            pert_momentum_fgsm,
                            pert_newtonfool,
                            pert_rescale_agg_attack,
                            pert_saliency_map_attack,
                            pert_shadow_attack,
                            pert_spatial_transformation_attack,
                            pert_square_attack,
                            pert_zoo_attack,
                            pert_elasticnet_attack,
                        ]
                        gamma_perts = torch.stack(attacks).to(self.device)
                        exs = []
                        for explainer in self.explainers:
                            explanation = explainer._explain(  # type: ignore
                                self.net,
                                loader,
                                self.device,
                                gamma_perts,
                                torch.tensor([c]).repeat(len(attacks)).to(self.device),
                                None,
                                None,
                            )
                            # Undo post-processing
                            explanation.attribution = np.swapaxes(np.swapaxes(explanation.attribution, 2, 1), -1, 1)
                            # Norm attribution
                            x = explanation.attribution  # type: ignore
                            exs.append(explanation.attribution)  # type: ignore

                        gamma_preds = np.transpose(np.stack(exs), axes=[1, 2, 3, 4, 0]).reshape((
                            len(attacks),
                            3 * 32 * 32,
                            len(self.explainers),
                        ))
                        phi = np.transpose(phi, axes=[1, 2, 3, 4, 0]).reshape(1, 3 * 32 * 32, len(self.explainers))
                        try:
                            weights[ExplainerMetrics.CAPTUM_ATTACK_COMPARATOR][c] = self._csvolve_sensitivity(
                                phi, gamma_preds
                            )
                        except cp.error.SolverError:
                            gamma_preds = gamma_preds - phi
                            gamma_preds = 1 / np.mean(np.mean(gamma_preds, axis=0), axis=0)
                            w = gamma_preds
                            assert w.shape == (len(self.explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w

                case ExplainerMetrics.CAPTUM_SENSITIVITY:
                    weights[ExplainerMetrics.CAPTUM_SENSITIVITY] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        gamma_perts = []
                        for i in range(self.num_samples):
                            gamma_perts.append(
                                torchvision.transforms.Normalize(mean=0.5, std=0.5)(
                                    perturb_fn_random_noise(
                                        torch.from_numpy(np.copy(test_images[c])).to(self.device),
                                        self.perturb_radius,
                                        self.device,
                                    )[1]
                                )
                            )
                        exs = []
                        for explainer in self.explainers:
                            explanation = explainer._explain(  # type: ignore
                                self.net,
                                loader,
                                self.device,
                                torch.stack(gamma_perts).to(self.device),
                                torch.tensor([c]).repeat(self.num_samples).to(self.device),
                                None,
                                None,
                            )
                            # Undo post-processing
                            explanation.attribution = np.swapaxes(np.swapaxes(explanation.attribution, 2, 1), -1, 1)
                            # Norm attribution
                            x = explanation.attribution  # type: ignore
                            exs.append(explanation.attribution)  # type: ignore

                        gamma_preds = np.transpose(np.stack(exs), axes=[1, 2, 3, 4, 0]).reshape((
                            self.num_samples,
                            3 * 32 * 32,
                            len(self.explainers),
                        ))
                        phi = np.transpose(phi, axes=[1, 2, 3, 4, 0]).reshape(1, 3 * 32 * 32, len(self.explainers))
                        try:
                            weights[ExplainerMetrics.CAPTUM_SENSITIVITY][c] = self._csvolve_sensitivity(
                                phi, gamma_preds
                            )
                        except cp.error.SolverError:
                            # just choose the best -> lower is better

                            gamma_preds = gamma_preds - phi
                            gamma_preds = 1 / np.mean(np.mean(gamma_preds, axis=0), axis=0)
                            w = gamma_preds
                            assert w.shape == (len(self.explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w

                case ExplainerMetrics.IROF | ExplainerMetrics.IAUC | ExplainerMetrics.DAUC:
                    weights[metric] = {}
                    if metric is ExplainerMetrics.IROF:
                        label = "IROF"
                    elif metric is ExplainerMetrics.IAUC:
                        label = "IAUC"
                    else:
                        label = "DAUC"
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        measure = Measures(
                            self.net,
                            batch_size=self.num_samples,
                            irof_segments=IROF_SEGMENTS_SIZE,
                            normalize=True,
                            baseline_color=torch.zeros(3, device=self.device),
                            clip01=True,
                        )
                        x_batch = np.empty((0, 3, 32, 32))
                        y_batch = np.array([])
                        a_batch = np.empty((0, 3, 32, 32))
                        for idx, explainer in enumerate(self.explainers):
                            x = np.expand_dims(np.copy(test_images[c]), axis=0)
                            x_batch = np.concatenate((x_batch, x), axis=0)
                            y = np.array([c])
                            y_batch = np.concatenate((y_batch, y), axis=0)
                            a = phi[idx]  # calculates for each channel if not then needs to be a grey image
                            a_batch = np.concatenate((a_batch, a), axis=0)
                        score, _ = measure.compute_batch(  # type:ignore
                            torch.from_numpy(x_batch).float().to(self.device),
                            torch.from_numpy(a_batch).float().to(self.device),
                            torch.from_numpy(y_batch).long().to(self.device),
                            IAUC=(metric is ExplainerMetrics.IAUC),
                            DAUC=(metric is ExplainerMetrics.DAUC),
                            IROF=(metric is ExplainerMetrics.IROF),
                        )[label]
                        mean = np.mean(score.detach().cpu().numpy(), axis=1)
                        if metric in [ExplainerMetrics.IROF, ExplainerMetrics.IAUC]:
                            weights[metric][c] = mean / np.sum(mean)
                        else:
                            inverse_mean = 1 / mean
                            weights[metric][c] = inverse_mean / np.sum(inverse_mean)
                case ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS:
                    weights[ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS] = {}
                    for c in class_attr.keys():
                        phi = class_attr[c]
                        score = np.array([
                            quantus.Sparseness(**self.metrics_kwargs[metric]).evaluate_batch(
                                x_batch=np.expand_dims(rgb2gray(np.copy(test_images[c]), channel_axis=0), axis=0),
                                y_batch=np.expand_dims(np.array([c]), axis=0),
                                a_batch=np.expand_dims(rgb2gray(np.copy(phi[idx]).squeeze(0), channel_axis=0), axis=0),
                            )
                            for idx, _ in enumerate(self.explainers)
                        ])
                        score = (score - np.min(score)) / (np.max(score) - np.min(score))
                        weights[ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS][c] = score
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])

                        perts = []
                        scores = []
                        for idx, _ in enumerate(self.explainers):
                            score, pert = quantus.Selectivity(**self.metrics_kwargs[metric])(
                                model=self.net,
                                x_batch=np.expand_dims(np.copy(test_images[c]), axis=0),
                                y_batch=np.expand_dims(np.array([c]), axis=0),
                                a_batch=np.expand_dims(rgb2gray(np.copy(phi[idx]).squeeze(0), channel_axis=0), axis=0),
                                channel_first=True,
                                device=self.device,
                                store_perts=True,
                            )
                            score = score.squeeze(0).squeeze(1)
                            scores.append(score)
                            perts.append(pert)
                        gamma_perts = np.stack(perts).squeeze(2)
                        gamma_perts = gamma_perts.reshape(len(self.explainers) * 16, 3 * 32 * 32)
                        gamma_preds = np.stack(scores).reshape(len(self.explainers) * 16)
                        phi = phi.squeeze(1).reshape(len(self.explainers), 3 * 32 * 32).T
                        try:
                            weights[metric][c] = self._csolve_infidelity(gamma_perts, phi, gamma_preds)
                        except cp.error.SolverError:
                            # just choose the best -> lower is better
                            gamma_preds = gamma_preds.reshape((len(self.explainers), 16))
                            w = 1 / np.mean(gamma_preds, axis=1)
                            assert w.shape == (len(self.explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        perts = []
                        scores = []
                        for idx, _ in enumerate(self.explainers):
                            x_batch = np.expand_dims(np.copy(test_images[c]), axis=0)
                            y_batch = np.array([c])
                            a_batch = np.expand_dims(rgb2gray(np.copy(phi[idx]).squeeze(0), channel_axis=0), axis=0)
                            score = quantus.FaithfulnessCorrelation(**self.metrics_kwargs[metric])(
                                model=self.net,
                                x_batch=x_batch,
                                y_batch=y_batch,
                                a_batch=a_batch,
                                channel_first=True,
                                device=self.device,
                                batch_size=1,
                            )
                            scores.append(score)
                        gamma_preds = np.stack(scores).squeeze(1)
                        # just choose the best -> higher is better
                        w = gamma_preds
                        assert w.shape == (len(self.explainers),)
                        w = (w - np.min(w)) / (np.max(w) - np.min(w))
                        weights[metric][c] = w
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        perts = []
                        scores = []
                        for idx, _ in enumerate(self.explainers):
                            x_batch = np.expand_dims(np.copy(test_images[c]), axis=0)
                            y_batch = np.array([c])
                            a_batch = np.expand_dims(rgb2gray(np.copy(phi[idx]).squeeze(0), channel_axis=0), axis=0)
                            score = quantus.FaithfulnessEstimate(**self.metrics_kwargs[metric])(
                                model=self.net,
                                x_batch=x_batch,
                                y_batch=y_batch,
                                a_batch=a_batch,
                                channel_first=True,
                                device=self.device,
                                batch_size=1,
                            )
                            scores.append(score)
                        gamma_preds = np.stack(scores).squeeze(1)
                        # gamma_perts = np.stack(perts)
                        # just choose the best -> higher is better
                        w = gamma_preds
                        assert w.shape == (len(self.explainers),)
                        w = (w - np.min(w)) / (np.max(w) - np.min(w))
                        weights[metric][c] = w
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        perts = []
                        scores = []
                        for idx, _ in enumerate(self.explainers):
                            x_batch = np.expand_dims(np.copy(test_images[c]), axis=0)
                            y_batch = np.array([c])
                            a_batch = np.expand_dims(rgb2gray(np.copy(phi[idx]).squeeze(0), channel_axis=0), axis=0)
                            score, pert = quantus.PixelFlipping(**self.metrics_kwargs[metric])(
                                model=self.net,
                                x_batch=x_batch,
                                y_batch=y_batch,
                                a_batch=a_batch,
                                channel_first=True,
                                device=self.device,
                                store_perts=True,
                                batch_size=1,
                            )
                            scores.append(score)
                            perts.append(pert)
                        gamma_preds = np.stack(scores).squeeze(1).reshape(len(self.explainers) * 1536)
                        gamma_perts = np.stack(perts).squeeze(2).reshape(len(self.explainers) * 1536, 3 * 32 * 32)
                        phi = np.transpose(phi, axes=[2, 3, 4, 1, 0]).reshape(3 * 32 * 32, len(self.explainers))
                        try:
                            weights[metric][c] = self._csolve_infidelity(gamma_perts, phi, gamma_preds)
                        except cp.error.SolverError:
                            # just choose the best -> lower is better
                            gamma_preds = gamma_preds.reshape(len(self.explainers), 1536)
                            w = np.trapezoid(gamma_preds, dx=1)
                            w = 1 / w
                            assert w.shape == (len(self.explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        perts = []
                        scores = []
                        for idx, _ in enumerate(self.explainers):
                            x_batch = np.expand_dims(np.copy(test_images[c]), axis=0)
                            y_batch = np.array([c])
                            a_batch = np.expand_dims(rgb2gray(np.copy(phi[idx]).squeeze(0), channel_axis=0), axis=0)
                            score, pert = quantus.RegionPerturbation(**self.metrics_kwargs[metric])(
                                model=self.net,
                                x_batch=x_batch,
                                y_batch=y_batch,
                                a_batch=a_batch,
                                channel_first=True,
                                device=self.device,
                                store_perts=True,
                                batch_size=1,
                            )
                            scores.append(score)
                            perts.append(pert)

                        gamma_preds = np.stack(scores).squeeze(1).reshape(len(self.explainers) * 9)
                        gamma_perts = np.stack(perts).squeeze(2).reshape(len(self.explainers) * 9, 3 * 32 * 32)
                        phi = np.transpose(phi, axes=[2, 3, 4, 1, 0]).reshape(3 * 32 * 32, len(self.explainers))
                        try:
                            weights[metric][c] = self._csolve_infidelity(gamma_perts, phi, gamma_preds)
                        except cp.error.SolverError:
                            # just choose the best -> lower is better
                            gamma_preds = gamma_preds.reshape(len(self.explainers), 9)
                            w = np.trapezoid(gamma_preds, dx=1)
                            w = 1 / w
                            assert w.shape == (len(self.explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w
                case ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE:
                    weights[ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE] = {}
                    res = []
                    for e in self.explainers:
                        metric_instance = Metric(self.net, self.device, e)
                        metric_result = metric_instance.score(
                            metric,
                            loader=loader,
                            one_per_class=True,
                            **self.metrics_kwargs[metric],
                        )
                        res.append(metric_result)
                    r = np.array(res)
                    w = np.zeros_like(r)
                    # Just choose best -> minimum
                    w[r.argmin(0), np.arange(len(r[0]))] = 1
                    for c in class_attr.keys():
                        weights[ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE][c] = w[:, c]
                case ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY:
                    raise ValueError("Not Implemented")
                case ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT:
                    weights[ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT] = {}
                    res = []
                    for e in self.explainers:
                        metric_instance = Metric(self.net, self.device, e)
                        metric_result = metric_instance.score(
                            metric,
                            loader=loader,
                            one_per_class=True,
                            **self.metrics_kwargs[metric],
                        )
                        layers = list(metric_result.keys())

                        scores = {k: [] for k in layers}
                        for layer in layers:
                            scores[layer].append(metric_result[layer])
                        yy = [np.mean(v) for _k, v in scores.items()]
                        aoc = integrate.trapezoid(yy)
                        res.append(aoc)
                    r = np.array(res)
                    w = np.zeros((len(self.explainers), 10))
                    w[r.argmin(),] = 1
                    for c in class_attr.keys():
                        weights[ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT][c] = w[:, c]

                case _:
                    raise ValueError("Not Supported")
        # Ceil and Floor Weights
        ceil_limit = 0.01
        floor_limit = 0.01

        for k in weights.keys():
            for c in weights[k].keys():
                x = weights[k][c]
                x = self._ceil_and_floor(x, floor_limit, ceil_limit)

        # XAI-Methods Cost
        method_costs = {
            ExplainerMethods.CAPTUM_SALIENCY: 0.9861,
            ExplainerMethods.CAPTUM_DEEPLIFT: 0.9009,
            ExplainerMethods.CAPTUM_INPUT_X_GRADIENT: 0.9001,
            ExplainerMethods.CAPTUM_INTEGRATED_GRADIENTS: 0.950,
            ExplainerMethods.CAPTUM_GUIDED_BACKPROP: 0.8997,
            ExplainerMethods.CAPTUM_GUIDED_GRADCAM: 0.8962,
            ExplainerMethods.CAPTUM_DECONVOLUTION: 1.5841,
            ExplainerMethods.CAPTUM_DEEPLIFT_SHAP: 1.1770,
            ExplainerMethods.CAPTUM_GRADIENT_SHAP: 1.1284,
            ExplainerMethods.PYTORCH_GRAD_CAM: 1.2470,
            ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS: 1.2991,
            ExplainerMethods.PYTORCH_GRAD_CAM_SCORE: 1.4890,
            ExplainerMethods.PYTORCH_GRAD_CAM_HIRES: 1.3572,
        }

        # Method preferences
        w_eq = 1 / len(self.metrics)
        method_preferences = {}
        for metric in self.metrics:
            method_preferences[metric] = w_eq
        # Sum of preferences must equal 1
        assert sum(method_preferences.values()) == 1

        # Formulate Optimization Problem
        lambda_pref = cp.Parameter(value=1.0)
        lambda_cost = cp.Parameter(value=1.0)
        for c in class_attr.keys():
            w = cp.Variable(len(self.explainers))
            pref = np.array([method_preferences[m] for m in self.metrics])
            costs = np.array([method_costs[e.method] for e in self.explainers])
            X = np.zeros((len(self.explainers), len(self.metrics)))
            for e_idx, _ in enumerate(self.explainers):
                for m_idx, metric in enumerate(self.metrics):
                    X[e_idx][m_idx] = weights[metric][c][e_idx]
            A = lambda_pref * (X @ pref).T @ w
            C = lambda_cost * np.multiply(X, costs[:, np.newaxis]).T @ w

            constraints = [
                w >= 0,
                w <= 1,
                cp.sum(w) == 1,
            ]
            # obj = cp.Minimize(cp.norm(C - A, "fro"))
            # obj = cp.Minimize(cp.sum(C-A))
            obj = cp.Minimize(cp.log_sum_exp(C - A))
            prob = cp.Problem(obj, constraints)
            prob.solve()
            # print(w.value)
            w_ = self._ceil_and_floor(w.value, floor_limit, ceil_limit)
            print(w_)

    def _ceil_and_floor(self, x, floor_limit, ceil_limit):
        x[np.ceil(x) - x <= ceil_limit] = np.ceil(x[np.ceil(x) - x <= ceil_limit])
        x[x - np.floor(x) <= floor_limit] = np.floor(x[x - np.floor(x) <= floor_limit])
        return x

    def _csolve_infidelity(self, gamma_perts, phi, gamma_preds):
        var_w = cp.Variable((len(self.explainers)))
        constraints = [var_w >= 0, cp.abs(cp.sum(var_w) - 1) <= self.epsilon]
        prob = cp.Problem(
            cp.Minimize(cp.quad_over_lin(cp.norm(((gamma_perts @ phi) @ var_w) - gamma_preds, "fro"), 2)),
            constraints=constraints,
        )
        prob.solve()
        return var_w.value

    def _csvolve_sensitivity(self, explanations, gamma_preds):
        # https://github.com/thomdeck/aggopt/blob/main/src/agg_explainers.py
        Gamma = explanations - gamma_preds
        Gamma = Gamma.transpose(0, 2, 1) @ Gamma
        Gamma = Gamma.mean(axis=0)

        var_w = cp.Variable(len(self.explainers))
        constraints = [cp.abs(cp.sum(var_w) - 1) <= self.epsilon, var_w >= 0]
        prob = cp.Problem(cp.Minimize((1 / 2) * cp.quad_form(var_w, Gamma)), constraints=constraints)
        prob.solve()

        weights = np.maximum(var_w.value, 0)
        return weights
