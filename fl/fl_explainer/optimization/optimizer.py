# from abc import ABC, abstractmethod
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Sequence
from captum.robust import FGSM, PGD
from fl_explainer.constants import IROF_SEGMENTS_SIZE, LR, SEED
from fl_explainer.metrics.irof.scoring_metric import Measures
from fl_explainer.metrics.metrics import Metric
from fl_explainer.utils import ceil_and_floor, cleanup, perturb_fn_random_noise
from fl_explainer.xai.explainer import Explainer
from fl_explainer.xai.explanation import Explanation
import quantus
from skimage.color import rgb2gray
import torch
import numpy as np
import cvxpy as cp
import torchvision
from fl_explainer.common import ExplainerMethods, ExplainerMetrics
from fl_explainer.utils import _perturb_fn_squares, normalize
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
import csv
from scipy.special import logsumexp
from fl_explainer.xai.methods import _generate_background_images


class OptimizerStrategy[T, V](ABC):
    @abstractmethod
    def optimize(self, input: T, target: V, **kwargs: dict[str, Any]) -> Explanation:
        pass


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
        epsilon=1e-5,
        floor_limit=0.01,
        ceil_limit=0.01,
        lambda_cost=1.0,
        lambda_pref=1.0,
    ):
        self.net = net
        self.explainers = explainers
        self.metrics = metrics
        self.metrics_kwargs = metrics_kwargs
        self.num_classes = num_classes
        self.device = device
        self.history = MetricsOptimizerHistory(self.num_classes, {})
        self.epsilon = epsilon
        self.num_samples = 250
        self.perturb_radius = 0.1
        self.floor_limit = floor_limit
        self.ceil_limit = ceil_limit
        self.lambda_cost = lambda_cost
        self.lambda_pref = lambda_pref
        self.stored_weights = None

    def optimize(
        self, input: Optional[torch.Tensor] = None, target: Optional[torch.Tensor] = None, **kwargs: dict[str, Any]
    ) -> Explanation:
        loader = kwargs.pop("loader", None)
        server_round = kwargs.pop("server_round", None)
        assert loader is not None  # currently not supported without loader
        explanations = []
        test_images = []
        test_labels = []
        for explainer in self.explainers:
            explanation = explainer.explain(self.net, loader, self.device)
            # Undo post-processing
            explanation.test_images = (np.swapaxes(np.swapaxes(explanation.test_images, 2, 1), -1, 1) - 0.5) * 2
            explanation.attribution = np.swapaxes(np.swapaxes(explanation.attribution, 2, 1), -1, 1)
            test_images.append(explanation.test_images)
            test_labels.append(explanation.test_labels)
            explanations.append(explanation.attribution)  # type: ignore

        nd_attr = np.array(explanations)
        # normalize attribution
        nd_attr = normalize(nd_attr)
        assert all(np.array_equal(test_images[0], t) for t in test_images)
        assert all(np.array_equal(test_labels[0], t) for t in test_labels)
        test_images = test_images[0]
        class_attr = {}
        for i in range(self.num_classes):
            class_attr[i] = nd_attr[:, i :: self.num_classes]  # get class i from each explainer

        cleanup()
        with open(f"measurements_{server_round}.csv", mode="w") as csv_file:
            fieldnames = ["method", "metric", "class", "result"]
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            # if self.stored_weights is None:
            weights = self._calc_individual_weights(class_attr, test_images, loader, self.explainers, writer)
            # self.stored_weights = weights
            # else:
            # need to do in order to compare against
            # self._calc_individual_weights(class_attr, test_images, loader, self.explainers, writer)
            # set to old weights
            # weights = self.stored_weights

        # Ceil and Floor
        # for k in weights.keys():
        #     for c in weights[k].keys():
        #         x = weights[k][c]
        #         x = ceil_and_floor(x, self.floor_limit, self.ceil_limit)

        # XAI-Methods Cost
        method_costs = OrderedDict([
            # First Revision
            #
            # (ExplainerMethods.CAPTUM_SALIENCY, 0.9861),
            # (ExplainerMethods.CAPTUM_DEEPLIFT, 0.9009),
            # (ExplainerMethods.CAPTUM_INPUT_X_GRADIENT, 0.9001),
            # (ExplainerMethods.CAPTUM_INTEGRATED_GRADIENTS, 0.950),
            # (ExplainerMethods.CAPTUM_GUIDED_BACKPROP, 0.8997),
            # (ExplainerMethods.CAPTUM_GUIDED_GRADCAM, 0.8962),
            # (ExplainerMethods.CAPTUM_DECONVOLUTION, 1.5841),
            # (ExplainerMethods.CAPTUM_DEEPLIFT_SHAP, 1.1770),
            # (ExplainerMethods.CAPTUM_GRADIENT_SHAP, 1.1284),
            # (ExplainerMethods.PYTORCH_GRAD_CAM, 1.2470),
            # (ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS, 1.2991),
            # (ExplainerMethods.PYTORCH_GRAD_CAM_SCORE, 1.4890),
            # (ExplainerMethods.PYTORCH_GRAD_CAM_HIRES, 1.3572),
            # (ExplainerMethods.PYTORCH_SHAPLEY_CAM, 1.4),
            #
            # Second Revision with Rashomon Effect Data (Median)
            #
            (ExplainerMethods.CAPTUM_SALIENCY, 0.8949395094987267),
            (ExplainerMethods.CAPTUM_DEEPLIFT, 0.90459281099902),
            (ExplainerMethods.CAPTUM_INPUT_X_GRADIENT, 0.8927023210126208),
            (ExplainerMethods.CAPTUM_INTEGRATED_GRADIENTS, 0.9373682830009784),
            (ExplainerMethods.CAPTUM_GUIDED_BACKPROP, 0.8931418835018121),
            (ExplainerMethods.CAPTUM_GUIDED_GRADCAM, 0.9063176044983265),
            (ExplainerMethods.CAPTUM_DECONVOLUTION, 0.8938226494992705),
            (ExplainerMethods.CAPTUM_DEEPLIFT_SHAP, 1.1021048370002973),
            (ExplainerMethods.CAPTUM_GRADIENT_SHAP, 0.9155999534996226),
            (ExplainerMethods.PYTORCH_GRAD_CAM, 0.919008445003783),
            (ExplainerMethods.PYTORCH_GRAD_CAM_KPCA, 0.8951184165052837),
            (ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS, 0.9133607674975792),
            (ExplainerMethods.PYTORCH_GRAD_CAM_SCORE, 1.0834061309979006),
            (ExplainerMethods.PYTORCH_GRAD_CAM_HIRES, 0.945382307501859),
            (ExplainerMethods.PYTORCH_GRAD_CAM_ABLATION, 1.0291864680075378),
            (ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN, 0.9009472350007854),
            (ExplainerMethods.PYTORCH_GRAD_CAM_X, 0.9128241454982344),
            (ExplainerMethods.PYTORCH_GRAD_CAM_EIGEN_GRAD, 0.9144853515026625),
            (ExplainerMethods.PYTORCH_SHAPLEY_CAM, 1.4465310089981358),
            (ExplainerMethods.PYTHON_LIME, 13.05382997100969),
        ])
        # normalize costs
        m = np.linalg.norm(np.array(np.array(list(method_costs.values()))))
        for k in method_costs.keys():
            method_costs[k] = method_costs[k] / m

        # Method preferences
        w_eq = 1 / len(self.metrics)
        method_preferences = {}
        for metric in self.metrics:
            method_preferences[metric] = w_eq
        # Sum of preferences must equal 1
        assert sum(method_preferences.values()) == 1

        result_weights = self.calc_aggregate_weights(
            "pymoo", method_preferences, method_costs, weights, class_attr, server_round
        )
        self.test_improvement(result_weights, loader, server_round)

    def calc_aggregate_weights(self, method, method_preferences, method_costs, weights, class_attr, server_round):
        match method:
            case "cvxpy":
                return _cvxpy_aggregate_weights(
                    self.explainers,
                    self.metrics,
                    self.lambda_pref,
                    self.lambda_cost,
                    method_preferences,
                    method_costs,
                    weights,
                    class_attr,
                    self.floor_limit,
                    self.ceil_limit,
                    server_round=server_round,
                )
            case "de" | "ga":
                return _skopt_aggregate_weights(
                    method,
                    self.explainers,
                    self.metrics,
                    method_preferences,
                    method_costs,
                    weights,
                    class_attr,
                    use_logsum=True,
                )
            case "pymoo":
                return _pymoo_aggregate_weights(
                    "nsga2",
                    self.explainers,
                    self.metrics,
                    method_preferences,
                    method_costs,
                    weights,
                    class_attr,
                    "pseudo",
                    use_logsum=True,
                    server_round=server_round,
                    # over_all_classes=True,
                    # use_ceiled_costs=True,  # TODO: remove
                )
            case "avg":
                return {i: np.array([1 / len(self.explainers)] * len(self.explainers)) for i in class_attr.keys()}
            case _:
                raise ValueError("Method not implemented!")

    def test_improvement(self, weights, loader, server_round):
        explainer = Explainer.create_explainer(
            ExplainerMethods.CUSTOM_AGGREGATE, {"weights": weights, "explainers": self.explainers}
        )
        explainers = [explainer]
        explanations = []
        test_images = []
        test_labels = []
        for explainer in explainers:
            explanation = explainer.explain(self.net, loader, self.device)
            # Undo post-processing
            explanation.test_images = (np.swapaxes(np.swapaxes(explanation.test_images, 2, 1), -1, 1) - 0.5) * 2
            explanation.attribution = np.swapaxes(np.swapaxes(explanation.attribution, 2, 1), -1, 1)
            test_images.append(explanation.test_images)
            test_labels.append(explanation.test_labels)
            explanations.append(explanation.attribution)  # type: ignore

        nd_attr = np.array(explanations)
        nd_attr = normalize(nd_attr)
        assert all(np.array_equal(test_images[0], t) for t in test_images)
        assert all(np.array_equal(test_labels[0], t) for t in test_labels)
        test_images = test_images[0]
        class_attr = {}
        for i in range(self.num_classes):
            class_attr[i] = nd_attr[:, i :: self.num_classes]  # get class i from each explainer

        with open(f"measurements_{server_round}.csv", mode="a") as csv_file:
            fieldnames = ["method", "metric", "class", "result"]
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            self._calc_individual_weights(class_attr, test_images, loader, explainers, writer)

    def _calc_individual_weights(self, class_attr, test_images, loader, explainers, csv_writer):
        weights = {}
        for metric in self.metrics:
            match metric:
                case ExplainerMetrics.CAPTUM_INFIDELITY:
                    later = []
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
                        phi = phi.reshape((len(explainers), 1 * 3 * 32 * 32)).T
                        gamma_perts = gamma_perts.reshape((self.num_samples, 3 * 32 * 32)).detach().cpu().numpy()
                        # TODO: Fix double evaluation
                        for e in explainers:
                            metric_instance = Metric(self.net, self.device, e)
                            metric_result = metric_instance.score(
                                metric,
                                loader=loader,
                                one_per_class=True,
                                **self.metrics_kwargs[metric],
                            )
                            print(f"Method: {e} | Metric: {metric} | Class {c}: {np.mean(np.array(metric_result))}")
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": c,
                                "result": np.mean(np.array(metric_result)),
                            })
                        try:
                            weights[ExplainerMetrics.CAPTUM_INFIDELITY][c] = (
                                np.array([1.0])
                                if len(explainers) == 1
                                else self._csolve_infidelity(gamma_perts, phi, gamma_preds)
                            )
                        except cp.error.SolverError:
                            later.append(c)
                    if len(later) > 0:
                        res = []
                        for e in explainers:
                            metric_instance = Metric(self.net, self.device, e)
                            metric_result = metric_instance.score(
                                metric,
                                loader=loader,
                                one_per_class=True,
                                **self.metrics_kwargs[metric],
                            )
                            res.append(metric_result)
                        r = np.array(res)
                        w = np.zeros((len(explainers), 10))
                        # Just choose best -> minimum
                        w[r.argmin(0), np.arange(10)] = 1.0
                        for c in later:
                            assert w[:, c].shape == (len(explainers),)
                            weights[ExplainerMetrics.CAPTUM_INFIDELITY][c] = w[:, c]

                case ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD] = {}
                    for c in class_attr.keys():
                        # https://github.com/understandable-machine-intelligence-lab/Quantus/blob/main/quantus/metrics/faithfulness/road.py
                        phi_all = np.copy(class_attr[c])
                        phis = []
                        g1s = []
                        g2s = []
                        for i in range(len(explainers)):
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
                            print(f"Method: {explainers[i]} | Metric: {metric} | Class {c}: {np.sum(g2)}")
                            csv_writer.writerow({
                                "method": explainers[i],
                                "metric": metric,
                                "class": c,
                                "result": np.sum(g2),
                            })

                            phis.append(phi)
                            g1s.append(g1)
                            g2s.append(g2)
                        phi = np.stack(phis, axis=0).reshape(len(explainers), 3 * 32 * 32).T
                        g1 = np.stack(g1s, axis=0)
                        g2 = np.stack(g2s, axis=0)
                        try:
                            weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_ROAD][c] = (
                                np.array([1.0]) if len(explainers) == 1 else self._csolve_infidelity(g1, phi, g2)
                            )
                        except cp.error.SolverError:
                            w = np.zeros((len(explainers),))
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
                        pert_rot = rot(torch.from_numpy(np.copy(test_images[c])).unsqueeze(0)).squeeze(0)
                        pert_gaus = gaus(torch.from_numpy(np.copy(test_images[c])).unsqueeze(0)).squeeze(0)

                        # Auto-Attack
                        auto_attack = AutoAttack(estimator=classifier)
                        pert_auto_attack = torch.from_numpy(
                            auto_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        # Auto-Conjugated-Gradient-Attack
                        auto_conj_grad_attack = AutoConjugateGradient(estimator=classifier)
                        pert_auto_conj_grad_attack = torch.from_numpy(
                            auto_conj_grad_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        cleanup()
                        # Auto-Projected-Gradient-Descent
                        auto_proj_grad_attack = AutoProjectedGradientDescent(estimator=classifier)
                        pert_auto_proj_grad_attack = torch.from_numpy(
                            auto_proj_grad_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        carlini_attack = CarliniL2Method(classifier=classifier)
                        pert_carlini_attack = torch.from_numpy(
                            carlini_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        cleanup()
                        deepfool_attack = DeepFool(classifier=classifier)
                        pert_deepfool_attack = torch.from_numpy(
                            deepfool_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        fastgradient_attack = FastGradientMethod(estimator=classifier)
                        pert_fastgradient_attack = torch.from_numpy(
                            fastgradient_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        cleanup()
                        iterative_method_attack = BasicIterativeMethod(estimator=classifier)
                        pert_iterative_method_attack = torch.from_numpy(
                            iterative_method_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        momentum_fgsm = MomentumIterativeMethod(estimator=classifier)
                        pert_momentum_fgsm = torch.from_numpy(
                            momentum_fgsm.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        cleanup()
                        newtonfool = NewtonFool(classifier=classifier)
                        pert_newtonfool = torch.from_numpy(
                            newtonfool.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        rescale_agg_attack = RescalingAutoConjugateGradient(estimator=classifier)
                        pert_rescale_agg_attack = torch.from_numpy(
                            rescale_agg_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        cleanup()
                        saliency_map_attack = SaliencyMapMethod(classifier=classifier)
                        pert_saliency_map_attack = torch.from_numpy(
                            saliency_map_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        shadow_attack = ShadowAttack(estimator=classifier)
                        pert_shadow_attack = torch.from_numpy(
                            shadow_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        cleanup()
                        spatial_transformation_attack = SpatialTransformation(classifier=classifier)
                        pert_spatial_transformation_attack = torch.from_numpy(
                            spatial_transformation_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        square_attack = SquareAttack(estimator=classifier)
                        pert_square_attack = torch.from_numpy(
                            square_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        cleanup()
                        zoo_attack = ZooAttack(classifier=classifier)
                        pert_zoo_attack = torch.from_numpy(
                            zoo_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

                        elasticnet_attack = ElasticNet(classifier=classifier)
                        pert_elasticnet_attack = torch.from_numpy(
                            elasticnet_attack.generate(x=np.expand_dims(np.copy(test_images[c]), axis=0))
                        ).squeeze(0)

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
                        for idx, _ in enumerate(attacks):
                            attacks[idx] = attacks[idx].to(self.device)
                        gamma_perts = torch.stack(attacks).to(self.device)
                        exs = []
                        bg_img, bg_label = _generate_background_images(loader, self.device)
                        for explainer in explainers:
                            explanation = explainer.explain_with_input(  # type: ignore
                                self.net,
                                self.device,
                                gamma_perts,
                                torch.tensor([c]).repeat(len(attacks)).to(self.device),
                                bg_img,
                                bg_label,
                            )
                            # Undo post-processing
                            explanation.attribution = np.swapaxes(np.swapaxes(explanation.attribution, 2, 1), -1, 1)
                            exs.append(explanation.attribution)  # type: ignore
                            cleanup()

                        gamma_preds = normalize(
                            np.transpose(np.stack(exs), axes=[1, 2, 3, 4, 0]).reshape((
                                len(attacks),
                                3 * 32 * 32,
                                len(explainers),
                            ))
                        )
                        phi = np.transpose(phi, axes=[1, 2, 3, 4, 0]).reshape(1 * 3 * 32 * 32, len(explainers))
                        scores = np.mean(
                            np.mean(gamma_preds - phi.reshape(1, 3 * 32 * 32, len(explainers)), axis=0), axis=0
                        )
                        try:
                            weights[ExplainerMetrics.CAPTUM_ATTACK_COMPARATOR][c] = (
                                np.array([1.0]) if len(explainers) == 1 else self._csvolve_sensitivity(phi, gamma_preds)
                            )
                        except cp.error.SolverError:
                            print("Use scoring instead")
                            gamma_preds = gamma_preds - phi.reshape(1, 3 * 32 * 32, len(explainers))
                            gamma_preds = 1 / np.mean(np.mean(gamma_preds, axis=0), axis=0)
                            w = gamma_preds
                            assert w.shape == (len(explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w
                        assert not np.any(np.isnan(weights[ExplainerMetrics.CAPTUM_ATTACK_COMPARATOR][c]))
                        for idx, ex in enumerate(explainers):
                            print(f"Method: {ex} | Metric: {metric} | Class {c}: {scores[idx]}")
                            csv_writer.writerow({
                                "method": ex,
                                "metric": metric,
                                "class": c,
                                "result": scores[idx],
                            })

                        cleanup()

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
                        bg_img, bg_label = _generate_background_images(loader, self.device)
                        for explainer in explainers:
                            explanation = explainer.explain_with_input(  # type: ignore
                                self.net,
                                self.device,
                                torch.stack(gamma_perts).to(self.device),
                                torch.tensor([c]).repeat(self.num_samples).to(self.device),
                                bg_img,
                                bg_label,
                            )
                            # Undo post-processing
                            explanation.attribution = np.swapaxes(np.swapaxes(explanation.attribution, 2, 1), -1, 1)
                            exs.append(explanation.attribution)  # type: ignore

                        gamma_preds = normalize(
                            np.transpose(np.stack(exs), axes=[1, 2, 3, 4, 0]).reshape((
                                self.num_samples,
                                3 * 32 * 32,
                                len(explainers),
                            ))
                        )
                        phi = np.transpose(phi, axes=[1, 2, 3, 4, 0]).reshape(1 * 3 * 32 * 32, len(explainers))
                        scores = np.mean(np.mean(gamma_preds - phi, axis=0), axis=0)
                        for idx, ex in enumerate(explainers):
                            print(f"Method: {ex} | Metric: {metric} | Class {c}: {scores[idx]}")
                            csv_writer.writerow({
                                "method": ex,
                                "metric": metric,
                                "class": c,
                                "result": scores[idx],
                            })

                        try:
                            weights[ExplainerMetrics.CAPTUM_SENSITIVITY][c] = (
                                [1] if len(explainers) == 1 else self._csvolve_sensitivity(phi, gamma_preds)
                            )
                        except cp.error.SolverError:
                            # just choose the best -> lower is better
                            gamma_preds = gamma_preds - phi
                            gamma_preds = 1 / np.mean(np.mean(gamma_preds, axis=0), axis=0)
                            w = gamma_preds
                            assert w.shape == (len(explainers),)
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
                        for idx, explainer in enumerate(explainers):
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
                        for idx, e in enumerate(explainers):
                            print(
                                f"Method: {e} | Metric: {metric} | Class {c}: {np.mean(score[idx].detach().cpu().numpy())}"
                            )
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": c,
                                "result": np.mean(score[idx].detach().cpu().numpy()),
                            })

                        mean = np.mean(score.detach().cpu().numpy(), axis=1)
                        if metric in [ExplainerMetrics.IROF, ExplainerMetrics.IAUC]:
                            weights[metric][c] = np.array([1.0]) if len(explainers) == 1 else mean / np.sum(mean)
                        else:
                            inverse_mean = 1 / mean
                            weights[metric][c] = (
                                np.array([1.0]) if len(explainers) == 1 else inverse_mean / np.sum(inverse_mean)
                            )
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
                            for idx, _ in enumerate(explainers)
                        ])
                        res = zip(explainers, score)
                        for e in res:
                            print(f"Method: {e[0]} | Metric: {metric} | Class {c}: {e[1][0]}")
                            csv_writer.writerow({
                                "method": e[0],
                                "metric": metric,
                                "class": c,
                                "result": e[1][0],
                            })

                        score = (score - np.min(score)) / (np.max(score) - np.min(score))
                        weights[ExplainerMetrics.QUANTUS_COMPLEXITY_SPARSENESS][c] = (
                            np.array([1.0]) if len(explainers) == 1 else score
                        )
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_SELECTIVITY] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])

                        perts = []
                        scores = []
                        for idx, e in enumerate(explainers):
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
                            print(f"Method: {e} | Metric: {metric} | Class {c}: {float(np.mean(score))}")
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": c,
                                "result": float(np.mean(score)),
                            })

                            scores.append(score)
                            perts.append(pert)
                        gamma_perts = np.stack(perts).squeeze(2)
                        gamma_perts = gamma_perts.reshape(len(explainers) * 16, 3 * 32 * 32)
                        gamma_preds = np.stack(scores).reshape(len(explainers) * 16)
                        phi = phi.squeeze(1).reshape(len(explainers), 3 * 32 * 32).T
                        try:
                            weights[metric][c] = (
                                np.array([1.0])
                                if len(explainers) == 1
                                else self._csolve_infidelity(gamma_perts, phi, gamma_preds)
                            )
                        except cp.error.SolverError:
                            # just choose the best -> lower is better
                            gamma_preds = gamma_preds.reshape((len(explainers), 16))
                            w = 1 / np.mean(gamma_preds, axis=1)
                            assert w.shape == (len(explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_CORRELATION] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        perts = []
                        scores = []
                        for idx, e in enumerate(explainers):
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
                            print(f"Method: {e} | Metric: {metric} | Class {c}: {score[0]}")
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": c,
                                "result": score[0],
                            })

                            scores.append(score)
                        gamma_preds = np.stack(scores).squeeze(1)
                        # just choose the best -> higher is better
                        w = gamma_preds
                        assert w.shape == (len(explainers),)
                        weights[metric][c] = (
                            np.array([1.0]) if len(explainers) == 1 else (w - np.min(w)) / (np.max(w) - np.min(w))
                        )
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_ESTIMATE] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        perts = []
                        scores = []
                        for idx, e in enumerate(explainers):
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
                            print(f"Method: {e} | Metric: {metric} | Class {c}: {score[0]}")
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": c,
                                "result": score[0],
                            })

                            scores.append(score)
                        gamma_preds = np.stack(scores).squeeze(1)
                        # just choose the best -> higher is better
                        w = gamma_preds
                        assert w.shape == (len(explainers),)
                        w = (w - np.min(w)) / (np.max(w) - np.min(w))
                        weights[metric][c] = np.array([1.0]) if len(explainers) == 1 else w
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_PIXEL_FLIPPING] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        perts = []
                        scores = []
                        for idx, e in enumerate(explainers):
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
                            print(
                                f"Method: {e} | Metric: {metric} | Class {c}: {np.trapezoid(np.array(score).squeeze(0), dx=1)}"
                            )
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": c,
                                "result": np.trapezoid(np.array(score).squeeze(0), dx=1),
                            })

                            scores.append(score)
                            perts.append(pert)
                        gamma_preds = np.stack(scores).squeeze(1).reshape(len(explainers) * 1536)
                        gamma_perts = np.stack(perts).squeeze(2).reshape(len(explainers) * 1536, 3 * 32 * 32)
                        phi = np.transpose(phi, axes=[2, 3, 4, 1, 0]).reshape(3 * 32 * 32, len(explainers))
                        try:
                            weights[metric][c] = (
                                np.array([1.0])
                                if len(explainers) == 1
                                else self._csolve_infidelity(gamma_perts, phi, gamma_preds)
                            )
                        except cp.error.SolverError:
                            # just choose the best -> lower is better
                            gamma_preds = gamma_preds.reshape(len(explainers), 1536)
                            w = np.trapezoid(gamma_preds, dx=1)
                            w = 1 / w
                            assert w.shape == (len(explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w
                case ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION:
                    weights[ExplainerMetrics.QUANTUS_FAITHFULNESS_REGION_PERTURBATION] = {}
                    for c in class_attr.keys():
                        phi = np.copy(class_attr[c])
                        perts = []
                        scores = []
                        for idx, e in enumerate(explainers):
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
                            print(
                                f"Method: {e} | Metric: {metric} | Class {c}: {np.trapezoid(np.array(score).squeeze(0), dx=1)}"
                            )
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": c,
                                "result": np.trapezoid(np.array(score).squeeze(0), dx=1),
                            })

                            scores.append(score)
                            perts.append(pert)

                        gamma_preds = np.stack(scores).squeeze(1).reshape(len(explainers) * 9)
                        gamma_perts = np.stack(perts).squeeze(2).reshape(len(explainers) * 9, 3 * 32 * 32)
                        phi = np.transpose(phi, axes=[2, 3, 4, 1, 0]).reshape(3 * 32 * 32, len(explainers))
                        try:
                            weights[metric][c] = (
                                np.array([1.0])
                                if len(explainers) == 1
                                else self._csolve_infidelity(gamma_perts, phi, gamma_preds)
                            )
                        except cp.error.SolverError:
                            # just choose the best -> lower is better
                            gamma_preds = gamma_preds.reshape(len(explainers), 9)
                            w = np.trapezoid(gamma_preds, dx=1)
                            w = 1 / w
                            assert w.shape == (len(explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w
                case ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE:
                    weights[ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE] = {}
                    res = []
                    for e in explainers:
                        metric_instance = Metric(self.net, self.device, e)
                        metric_result = metric_instance.score(
                            metric,
                            loader=loader,
                            one_per_class=True,
                            **self.metrics_kwargs[metric],
                        )
                        for i in range(len(metric_result)):
                            print(f"Method: {e} | Metric: {metric} | Class {i}: {metric_result[i]}")
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": i,
                                "result": metric_result[i],
                            })

                        res.append(metric_result)
                        cleanup()
                    r = np.array(res)
                    w = np.zeros_like(r)
                    # Just choose best -> minimum
                    w[r.argmin(0), np.arange(len(r[0]))] = 1
                    for c in class_attr.keys():
                        weights[ExplainerMetrics.QUANTUS_ROBUSTNESS_LOCAL_LIPSCHITZ_ESTIMATE][c] = (
                            np.array([1.0]) if len(explainers) == 1 else w[:, c]
                        )
                case (
                    ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY
                    | ExplainerMetrics.QUANTUS_ROBUSTNESS_MAX_SENSITIVITY
                ):
                    # FIX: isnan attribution somewhere here!
                    weights[metric] = {}
                    mode = "avg" if metric == ExplainerMetrics.QUANTUS_ROBUSTNESS_AVG_SENSITIVITY else "max"
                    for c in class_attr.keys():
                        kw = self.metrics_kwargs[metric]
                        phi = np.copy(class_attr[c])
                        x_batch = np.expand_dims(test_images[c], axis=0)
                        a_batch = phi
                        y_batch = np.array([c])
                        batch_size = x_batch.shape[0]
                        a_batch = a_batch.reshape(batch_size, -1)
                        exs_perturbed = []
                        for step_id in range(kw["nr_samples"]):
                            # Perturb input.

                            print(x_batch.reshape(batch_size, -1).shape)
                            x_perturbed = kw["perturb_func"](
                                arr=x_batch.reshape(batch_size, -1),
                                indices=np.tile(np.arange(0, x_batch[0].size), (batch_size, 1)),
                                indexed_axes=[1],
                            )
                            x_perturbed = x_perturbed.reshape(*x_batch.shape)

                            # Generate explanation based on perturbed input x.
                            bg_img, bg_label = _generate_background_images(loader, self.device)
                            perts = []
                            for e in explainers:
                                a_perturbed = e.explain_with_input(
                                    self.net,
                                    self.device,
                                    torch.from_numpy(x_perturbed).to(self.device),
                                    torch.from_numpy(y_batch).to(self.device),
                                    bg_img,
                                    bg_label,
                                ).attribution
                                a_perturbed = a_perturbed.reshape(batch_size, -1)
                                perts.append(a_perturbed)
                            exs_perturbed.append(np.stack(perts, axis=0))
                        phi = np.transpose(phi, axes=[1, 2, 3, 4, 0]).reshape(1 * 3 * 32 * 32, len(explainers))
                        gamma_preds = np.transpose(
                            np.stack(exs_perturbed, axis=0).reshape(kw["nr_samples"], len(explainers), 3 * 32 * 32),
                            axes=[0, 2, 1],
                        )
                        try:
                            weights[metric][c] = self._csolve_avg_max_sensitivity(phi, gamma_preds, mode=mode)
                        except cp.error.SolverError:
                            # just choose the best -> lower is better
                            gamma_preds = gamma_preds - phi
                            reduce_func = np.mean if mode == "avg" else np.max
                            gamma_preds = 1 / reduce_func(reduce_func(gamma_preds, axis=0), axis=0)
                            w = gamma_preds
                            assert w.shape == (len(explainers),)
                            w = (w - np.min(w)) / (np.max(w) - np.min(w))
                            weights[metric][c] = w

                case ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT:
                    weights[ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT] = {}
                    res = []
                    for e in explainers:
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
                        for c in class_attr.keys():
                            print(f"Method: {e} | Metric: {metric} | Class {c}: {aoc}")
                            csv_writer.writerow({
                                "method": e,
                                "metric": metric,
                                "class": c,
                                "result": aoc,
                            })

                    r = np.array(res)
                    w = np.zeros((len(explainers), 10))
                    w[r.argmin(),] = 1
                    for c in class_attr.keys():
                        weights[ExplainerMetrics.QUANTUS_RANDOMISATION_MPRT][c] = (
                            np.array([1.0]) if len(explainers) == 1 else w[:, c]
                        )

                case _:
                    raise ValueError("Not Supported")
            cleanup()
        return weights

    def _csolve_avg_max_sensitivity(self, explanations, gamma_preds, mode="avg"):
        reduce_func = cp.mean if mode == "avg" else cp.max
        Gamma = explanations - gamma_preds
        Gamma = Gamma.transpose(0, 2, 1) @ Gamma
        Gamma = Gamma.mean(axis=0)

        var_w = cp.Variable(explanations.shape[-1])
        constraints = [cp.abs(cp.sum(var_w) - 1) <= self.epsilon, var_w >= 0]
        prob = cp.Problem(
            cp.Minimize((1 / 2) * cp.quad_form(var_w, Gamma) + reduce_func(Gamma)), constraints=constraints
        )
        prob.solve()

        weights = np.maximum(var_w.value, 0)
        return weights

    def _csolve_infidelity(self, gamma_perts, phi, gamma_preds):
        var_w = cp.Variable(phi.shape[-1])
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

        var_w = cp.Variable(explanations.shape[-1])
        constraints = [cp.abs(cp.sum(var_w) - 1) <= self.epsilon, var_w >= 0]
        prob = cp.Problem(cp.Minimize((1 / 2) * cp.quad_form(var_w, Gamma)), constraints=constraints)
        prob.solve()

        weights = np.maximum(var_w.value, 0)
        return weights


@staticmethod
def _cvxpy_aggregate_weights(
    explainers,
    metrics,
    lambda_pref,
    lambda_cost,
    pref,
    costs,
    weights,
    class_attr,
    floor_limit,
    ceil_limit,
    use_logsum=True,
    server_round=None,
):
    lambda_pref = cp.Parameter(value=lambda_pref)
    lambda_cost = cp.Parameter(value=lambda_cost)
    p = np.array([pref[m] for m in metrics])
    # TODO: Use cost
    c = np.array([costs[e.method] for e in explainers])
    reduce_func = cp.log_sum_exp if use_logsum else cp.sum

    result_weights = {}
    for cl in class_attr.keys():
        w = cp.Variable(len(explainers))
        X = np.zeros((len(explainers), len(metrics)))
        for e_idx, _ in enumerate(explainers):
            for m_idx, metric in enumerate(metrics):
                X[e_idx][m_idx] = weights[metric][cl][e_idx]
        A = (X @ np.diag(p)).T @ w
        # C = (X.T @ np.diag(c)) @ w
        constraints = [
            w >= 0,
            w <= 1,
            cp.sum(w) == 1,
        ]
        # obj = cp.Minimize(cp.sum(-A))
        obj = cp.Minimize(reduce_func(-A))
        prob = cp.Problem(obj, constraints)
        prob.solve()
        w_ = ceil_and_floor(w.value, floor_limit, ceil_limit)
        result_weights[cl] = w_
        print(f"AGGREGATE WEIGHTS (Class {cl}): {w_}")
    return result_weights


@staticmethod
def _skopt_aggregate_weights(
    alg, explainers, metrics, pref, costs, weights, class_attr, floor_limit=None, ceil_limit=None, use_logsum=False
):
    from sko.DE import DE
    from sko.GA import GA

    result_weights = {}
    match alg:
        case "de":
            alg = DE
        case "ga":
            alg = GA
        case _:
            raise ValueError("Algorithm not known")
    reduce_func = logsumexp if use_logsum else np.sum
    p = np.array([pref[m] for m in metrics]).flatten()
    c = np.array([costs[e.method] for e in explainers]).flatten()
    for cl in class_attr.keys():
        X = np.zeros((len(explainers), len(metrics)))
        for e_idx, _ in enumerate(explainers):
            for m_idx, metric in enumerate(metrics):
                X[e_idx][m_idx] = weights[metric][cl][e_idx]

        idx_c = len(explainers)
        idx_p = len(explainers) + 1

        def obj_func(w):
            return reduce_func(
                w[idx_c] * ((X.T @ np.diag(c)) @ w[:idx_c]) - w[idx_p] * ((X @ np.diag(p)).T @ w[:idx_c])
            )

        constraint_eq = [lambda x: 1 - np.sum(x[:idx_c]), lambda x: 1 - np.sum(x[idx_c:])]

        n_dim = 2 + len(explainers)

        de = alg(
            func=obj_func,
            n_dim=n_dim,
            size_pop=100,
            max_iter=1000,
            lb=[0] * n_dim,
            ub=[1.0] * n_dim,
            constraint_eq=constraint_eq,
        )

        best_x, _best_y = de.run()
        if floor_limit is not None and ceil_limit is not None:
            result_weights[cl] = ceil_and_floor(best_x[:idx_c], floor_limit, ceil_limit)
        elif floor_limit is not None or ceil_limit is not None:
            raise ValueError("floor and ceil must be both not None, if set")
        else:
            result_weights[cl] = best_x[:idx_c]
        print(f"AGGREGATE WEIGHTS (Class {cl}): {result_weights[cl]}")
        print(f"TRADEOFF WEIGHTS: {best_x[idx_c:]}")
    return result_weights


@staticmethod
def _pymoo_aggregate_weights(
    alg,
    explainers,
    metrics,
    pref,
    costs,
    weights,
    class_attr,
    decomposition,
    tradeoff_factors=None,
    constrain_as_obj=False,
    floor_limit=None,
    ceil_limit=None,
    use_logsum=False,
    over_all_classes=False,
    server_round=None,
    use_ceiled_costs=False,
    n_gen=1000,
):
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.sms import SMSEMOA
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.termination import get_termination
    from pymoo.optimize import minimize
    from pymoo.constraints.as_obj import ConstraintsAsObjective
    from pymoo.mcdm.pseudo_weights import PseudoWeights
    from pymoo.mcdm.high_tradeoff import HighTradeoffPoints
    from pymoo.decomposition.aasf import AASF
    from pymoo.decomposition.pbi import PBI
    from pymoo.decomposition.tchebicheff import Tchebicheff
    from pymoo.decomposition.weighted_sum import WeightedSum

    # TODO: Add more objectives e.g., minimize sparseness, optimize for all metrics e.g., metric preference as added variable or cost as added variable
    match alg:
        case "nsga2":
            alg = NSGA2(
                pop_size=100,
                n_offsprings=20,
                sampling=FloatRandomSampling(),
                crossover=SBX(prob=0.9, eta=15),
                mutation=PM(eta=20),
                eliminate_duplicates=True,
            )
        case "smsemoa":
            alg = SMSEMOA()
        case _:
            raise ValueError("Algorithm method not supported")

    if tradeoff_factors is None:
        if constrain_as_obj:
            tradeoff_factors = np.array([1 / 3] * 3)
        else:
            tradeoff_factors = np.array([0.5, 0.5])
    reduce_func = logsumexp if use_logsum else np.sum

    p = np.array([pref[m] for m in metrics]).flatten()
    c = np.array([costs[e.method] for e in explainers]).flatten()
    a_s = []
    xn_s = []
    fn_s = []
    nf_s = []
    assert p.ndim == 1
    assert c.ndim == 1
    termination = get_termination("n_gen", n_gen)
    result_weights = {}
    for cl in class_attr.keys():
        if over_all_classes:
            # Class x Explainer x Metrics
            A = np.zeros((len(class_attr.keys()), len(explainers), len(metrics)))
            for n in class_attr.keys():
                for i, _ in enumerate(explainers):
                    for j, metric in enumerate(metrics):
                        A[n][i][j] = weights[metric][n][i]
        else:
            # Explainers x Metrics
            A = np.zeros((len(explainers), len(metrics)))
            for e_idx, _ in enumerate(explainers):
                for m_idx, metric in enumerate(metrics):
                    A[e_idx][m_idx] = weights[metric][cl][e_idx]
        a_s.append(A)

        class WeightAggregationProblem(ElementwiseProblem):
            def __init__(self):
                super().__init__(
                    n_var=len(explainers),
                    n_obj=2,
                    n_ieq_constr=2 + 2 * len(explainers),
                    xl=np.array([0.0] * len(explainers)),
                    xu=np.array([1.0] * len(explainers)),
                )

            def _evaluate(self, x, out, *args, **kwargs):
                if use_ceiled_costs:
                    x_ = np.ceil(x)
                else:
                    x_ = x

                if over_all_classes:
                    f1 = reduce_func((np.transpose(A, axes=[0, 2, 1]) @ np.diag(c)) @ x_)
                    f2 = reduce_func(-np.transpose((A @ np.diag(p)), axes=[0, 2, 1]) @ x)
                else:
                    f1 = reduce_func((A.T @ np.diag(c)) @ x_)
                    f2 = reduce_func(-(A @ np.diag(p)).T @ x)

                constr = []
                # sum(x) <= 1.1
                constr.append(np.sum(x) - 1.1)
                # sum(x) >= 0.95
                constr.append(0.95 - np.sum(x))

                for i in range(len(explainers)):
                    # x <= 1
                    constr.append(x[i] - 1)
                    # x >= 0
                    constr.append(-x[i])

                out["F"] = [f1, f2]
                out["G"] = constr

        if constrain_as_obj:
            problem = ConstraintsAsObjective(WeightAggregationProblem())
        else:
            problem = WeightAggregationProblem()
        res = minimize(problem, alg, termination, seed=SEED, save_history=True)

        X = res.X
        F = res.F

        # Remove Values that are not in constraints
        mask_lower = np.sum(X, axis=1) >= 0.95
        mask_upper = np.sum(X, axis=1) <= 1.1
        mask_combined = mask_lower & mask_upper

        XN = X[mask_combined]
        FN = F[mask_combined]

        approx_ideal = FN.min(axis=0)
        approx_nadir = FN.max(axis=0)
        nF = (FN - approx_ideal) / (approx_nadir - approx_ideal)

        xn_s.append(XN)
        fn_s.append(FN)
        nf_s.append(nF)

        match decomposition:
            case "pseudo":
                index_w = PseudoWeights(tradeoff_factors).do(nF)
            case "aasf":
                decomp = AASF(beta=5)
                index_w = decomp.do(nF, 1 / tradeoff_factors).argmin()
            case "pbi":
                dm = PBI(eps=0.0, theta=0.5)
                index_w = dm(FN, weights=tradeoff_factors)
            case "tchebicheff":
                dm = Tchebicheff()
                index_w = dm(FN, weights=tradeoff_factors)
            case "tradeoff":
                dm = HighTradeoffPoints()
                index_w = dm(FN)
            case "weighted_sum":
                dm = WeightedSum()
                index_w = dm(FN, weights=tradeoff_factors)
        if floor_limit is not None and ceil_limit is not None:
            result_weights[cl] = ceil_and_floor(XN[index_w], floor_limit, ceil_limit)
        elif floor_limit is not None or ceil_limit is not None:
            raise ValueError("floor and ceil must be both not None, if set")
        else:
            result_weights[cl] = XN[index_w]
        print(f"AGGREGATE WEIGHTS (Class {cl}): {result_weights[cl]}")
        if over_all_classes:
            for n in class_attr.keys():
                result_weights[n] = result_weights[cl]
            break

    rw = np.zeros((len(class_attr.keys()), len(explainers)))
    for n in class_attr.keys():
        rw[n] = result_weights[n]

    np.savez(
        f"./matrices_{server_round}.npz",
        p=p,
        c=c,
        a_s=np.array(a_s),
        w=rw,
        xn_s=np.array(xn_s),
        fn_s=np.array(fn_s),
        nf_s=np.array(nf_s),
    )
    return result_weights
