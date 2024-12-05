import random
import warnings

import numpy as np
import shap
import torch
from captum.attr import (
    LRP,
    Deconvolution,
    DeepLift,
    DeepLiftShap,
    GradientShap,
    GuidedBackprop,
    GuidedGradCam,
    InputXGradient,
    IntegratedGradients,
    Saliency,
)
from pytorch_grad_cam import (
    KPCA_CAM,
    AblationCAM,
    EigenCAM,
    EigenGradCAM,
    FullGrad,
    GradCAM,
    GradCAMElementWise,
    GradCAMPlusPlus,
    HiResCAM,
    LayerCAM,
    ScoreCAM,
    XGradCAM,
)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from fl_explainer.constants import BACKGROUND_SIZE
from fl_explainer.explanation import AttributionExplanation
from fl_explainer.task import cifar10_classes, pytorch_transforms
from fl_explainer.utils import timeit


def _generate_test_images(loader) -> torch.Tensor:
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
    return torch.as_tensor(
        np.array([pytorch_transforms(loader[idxs[key]]["img"]) for key in sorted(idxs)])
    ).requires_grad_()


def _generate_background_images(loader) -> torch.Tensor:
    return torch.from_numpy(
        np.array(
            [
                pytorch_transforms(loader[i]["img"])
                for i in random.sample(range(len(loader)), BACKGROUND_SIZE)
            ]
        )
    )


# SHAP Library
def calc_shap_deepexplainer(net, loader, device):
    warnings.warn("deprecated", DeprecationWarning)
    exit()


@timeit
def calc_shap_gradient_exaplainer(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    net.zero_grad()
    if loader is None:
        assert all(
            v is not None
            for v in [x_batch, y_batch, background_images, background_labels]
        )
        test_images = x_batch.to(device)
        background_images = background_images.to(device)
    else:
        test_images = _generate_test_images(loader).to(device)
        background_images = _generate_background_images(loader).to(device)
    e = shap.GradientExplainer(net, background_images, batch_size=50)
    shap_values = e.shap_values(test_images)
    predictions = net(test_images).detach().cpu().numpy()
    attribution = np.transpose(shap_values, (4, 0, 2, 3, 1))
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2
    )
    del e
    return AttributionExplanation(
        attribution, (test_images_formatted * 0.5 + 0.5), predictions
    )


# CAPTUM Library
def calc_captum_integrated_gradients(net, loader, device) -> AttributionExplanation:
    return _calc_captum_no_baseline(net, loader, device, IntegratedGradients)


@timeit
def calc_captum_saliency(net, loader, device) -> AttributionExplanation:
    net.zero_grad()
    saliency = Saliency(net)
    test_images = _generate_test_images(loader).to(device)

    targets = torch.LongTensor(range(len(cifar10_classes))).to(device)
    # Baselines is black image see original paper
    attribution = (
        (saliency.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution, (test_images_formatted * 0.5 + 0.5), predictions
    )


def calc_captum_deeplift(net, loader, device) -> AttributionExplanation:
    return _calc_captum_no_baseline(net, loader, device, DeepLift)


@timeit
def _calc_captum_no_baseline(net, loader, device, method) -> AttributionExplanation:
    net.zero_grad()
    deeplift_shap = method(net)
    test_images = _generate_test_images(loader).to(device)
    targets = torch.LongTensor(range(len(cifar10_classes))).to(device)
    # Baselines is black image see original paper
    attribution = (
        (deeplift_shap.attribute(inputs=test_images, target=targets))
        .detach()
        .cpu()
        .numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution, (test_images_formatted * 0.5 + 0.5), predictions
    )


def calc_captum_deeplift_shap(net, loader, device) -> AttributionExplanation:
    return _calc_captum(net, loader, device, DeepLiftShap)


@timeit
def _calc_captum(net, loader, device, method) -> AttributionExplanation:
    net.zero_grad()
    deeplift_shap = method(net)
    test_images = _generate_test_images(loader).to(device)
    background_images = _generate_background_images(loader).to(device)
    targets = torch.LongTensor(range(len(cifar10_classes))).to(device)
    # Baselines is black image see original paper
    attribution = (
        (
            deeplift_shap.attribute(
                inputs=test_images, target=targets, baselines=background_images
            )
        )
        .detach()
        .cpu()
        .numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution, (test_images_formatted * 0.5 + 0.5), predictions
    )


def calc_captum_gradient_shap(net, loader, device) -> AttributionExplanation:
    return _calc_captum(net, loader, device, GradientShap)


def calc_captum_input_x_gradient(net, loader, device) -> AttributionExplanation:
    return _calc_captum_no_baseline(net, loader, device, InputXGradient)


def calc_captum_guided_backprop(net, loader, device) -> AttributionExplanation:
    return _calc_captum_no_baseline(net, loader, device, GuidedBackprop)


@timeit
def calc_captum_guided_gradcam(net, loader, device) -> AttributionExplanation:
    net.zero_grad()
    cap = GuidedGradCam(net, layer=net.features[0][0])
    test_images = _generate_test_images(loader).to(device)
    targets = torch.LongTensor(range(len(cifar10_classes))).to(device)
    # Baselines is black image see original paper
    attribution = (
        (cap.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution, (test_images_formatted * 0.5 + 0.5), predictions
    )


def calc_captum_deconvolution(net, loader, device) -> AttributionExplanation:
    return _calc_captum_no_baseline(net, loader, device, Deconvolution)


def calc_captum_lrp(net, loader, device) -> AttributionExplanation:
    return _calc_captum_no_baseline(net, loader, device, LRP)


def calc_pytorch_gradcam(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, GradCAM)


def calc_pytorch_hirescam(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, HiResCAM)


def calc_pytorch_gradcam_elementwise(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, GradCAMElementWise)


def calc_pytorch_gradcam_plusplus(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, GradCAMPlusPlus)


def calc_pytorch_gradcam_x(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, XGradCAM)


def calc_pytorch_gradcam_ablation(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, AblationCAM)


def calc_pytorch_gradcam_score(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, ScoreCAM)


def calc_pytorch_gradcam_eigen(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, EigenCAM)


def calc_pytorch_gradcam_eigen_grad(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, EigenGradCAM)


def calc_pytorch_gradcam_layer(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, LayerCAM)


@timeit
def calc_pytorch_gradcam_full(net, loader, device) -> AttributionExplanation:
    net.zero_grad()
    test_images = _generate_test_images(loader).to(device)
    predictions = None

    with FullGrad(model=net, target_layers=[]) as cam:
        targets = [ClassifierOutputTarget(i) for i in range(len(cifar10_classes))]
        attribution = cam(
            test_images, targets=targets, aug_smooth=True, eigen_smooth=True
        )
        predictions = cam.outputs

    test_images_formatted = np.swapaxes(np.swapaxes(test_images, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution,
        (test_images_formatted.detach().cpu() * 0.5 + 0.5),  # pyright: ignore
        predictions.detach().cpu().numpy(),
    )


@timeit
def calc_pytorch_gradcam_deep(net, loader, device):
    warnings.warn("deprecated", DeprecationWarning)
    exit()


@timeit
def calc_pytorch_gradcam_kpca(net, loader, device) -> AttributionExplanation:
    return _calc_pytorch_gradcam(net, loader, device, KPCA_CAM)


@timeit
def _calc_pytorch_gradcam(net, loader, device, method) -> AttributionExplanation:
    net.zero_grad()
    target_layers = [net.features[0][0]]
    test_images = _generate_test_images(loader).to(device)
    predictions = None

    with method(model=net, target_layers=target_layers) as cam:
        targets = [ClassifierOutputTarget(i) for i in range(len(cifar10_classes))]
        attribution = cam(
            test_images, targets=targets, aug_smooth=True, eigen_smooth=True
        )
        predictions = cam.outputs

    test_images_formatted = np.swapaxes(np.swapaxes(test_images, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution,
        (test_images_formatted.detach().cpu() * 0.5 + 0.5),  # pyright: ignore
        predictions.detach().cpu().numpy(),
    )
