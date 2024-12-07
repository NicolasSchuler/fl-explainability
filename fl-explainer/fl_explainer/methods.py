import random
import warnings
from typing import Any, Tuple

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


def _generate_test_images(loader) -> Tuple[torch.Tensor, torch.Tensor]:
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
    return (
        torch.as_tensor(
            np.array(
                [pytorch_transforms(loader[idxs[key]]["img"]) for key in sorted(idxs)]
            )
        ).requires_grad_(),
        torch.from_numpy(np.array(sorted(idxs))),
    )


def _generate_background_images(loader) -> Tuple[torch.Tensor, torch.Tensor]:
    sample_list = random.sample(range(len(loader)), BACKGROUND_SIZE)
    return (
        torch.from_numpy(
            np.array([pytorch_transforms(loader[i]["img"]) for i in sample_list])
        ),
        torch.from_numpy(np.array([loader[i]["label"] for i in sample_list])),
    )


def _reconcile_test_images(loader, x_batch=None, y_batch=None):
    if loader is None:
        assert all(v is not None for v in [x_batch, y_batch])
        return (x_batch.requires_grad_(), y_batch)
    else:
        return _generate_test_images(loader)


def _reconcile_background_images(
    loader, background_images=None, background_labels=None
):
    if loader is None:
        assert all(v is not None for v in [background_images, background_labels])
        return (background_images, background_labels)
    else:
        return _generate_background_images(loader)


# SHAP Library
def calc_shap_deepexplainer(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
):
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
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch)
    background_images, background_labels = _reconcile_background_images(
        loader, background_images, background_labels
    )
    test_images = test_images.to(device)
    background_images = background_images.to(device)
    e = shap.GradientExplainer(net, background_images, batch_size=50)
    shap_values = e.shap_values(test_images)
    predictions = net(test_images).detach().cpu().numpy()
    attribution = np.transpose(shap_values, (4, 0, 2, 3, 1))
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2
    )
    del e
    return AttributionExplanation(
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
    )


# CAPTUM Library
def calc_captum_integrated_gradients(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    return _calc_captum_no_baseline(
        net,
        loader,
        device,
        IntegratedGradients,
        x_batch,
        y_batch,
    )


def calc_captum_saliency(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
):
    return _calc_captum_no_baseline(
        net,
        loader,
        device,
        Saliency,
        x_batch,
        y_batch,
    )


def calc_captum_deeplift(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    return _calc_captum_no_baseline(
        net,
        loader,
        device,
        DeepLift,
        x_batch,
        y_batch,
    )


@timeit
def _calc_captum_no_baseline(
    net,
    loader,
    device,
    method,
    x_batch=None,
    y_batch=None,
) -> AttributionExplanation:
    net.zero_grad()
    cap = method(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch)
    test_images = test_images.to(device)
    targets = test_labels.to(device)
    attribution = (
        (cap.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
    )


def calc_captum_deeplift_shap(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    return _calc_captum(
        net,
        loader,
        device,
        DeepLiftShap,
        x_batch,
        y_batch,
        background_images,
        background_labels,
    )


@timeit
def _calc_captum(
    net,
    loader,
    device,
    method,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    net.zero_grad()
    deeplift_shap = method(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch)
    test_images = test_images.to(device)
    background_images, background_labels = _reconcile_background_images(
        loader, background_images, background_labels
    )
    background_images = background_images.to(device)
    targets = test_labels.to(device)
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
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
    )


def calc_captum_gradient_shap(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    return _calc_captum(
        net,
        loader,
        device,
        GradientShap,
        x_batch,
        y_batch,
        background_images,
        background_labels,
    )


def calc_captum_input_x_gradient(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    return _calc_captum_no_baseline(
        net,
        loader,
        device,
        InputXGradient,
        x_batch,
        y_batch,
    )


def calc_captum_guided_backprop(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    return _calc_captum_no_baseline(
        net,
        loader,
        device,
        GuidedBackprop,
        x_batch,
        y_batch,
    )


@timeit
def calc_captum_guided_gradcam(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    net.zero_grad()
    cap = GuidedGradCam(net, layer=net.features[0][0])
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch)
    test_images = test_images.to(device)
    targets = test_labels.to(device)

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
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
    )


def calc_captum_deconvolution(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    return _calc_captum_no_baseline(
        net,
        loader,
        device,
        Deconvolution,
        x_batch,
        y_batch,
    )


def calc_captum_lrp(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    return _calc_captum_no_baseline(net, loader, device, LRP, x_batch, y_batch)


def calc_pytorch_gradcam(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        GradCAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_hirescam(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        HiResCAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_gradcam_elementwise(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        GradCAMElementWise,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_gradcam_plusplus(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        GradCAMPlusPlus,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_gradcam_x(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        XGradCAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_gradcam_ablation(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        AblationCAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_gradcam_score(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        ScoreCAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_gradcam_eigen(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        EigenCAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_gradcam_eigen_grad(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        EigenGradCAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


def calc_pytorch_gradcam_layer(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        LayerCAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw,
    )


@timeit
def calc_pytorch_gradcam_full(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation | Any:
    net.zero_grad()
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch)
    test_images = test_images.to(device)
    predictions = None

    with FullGrad(model=net, target_layers=[]) as cam:
        targets = [
            ClassifierOutputTarget(test_labels[i]) for i in range(len(test_labels))
        ]
        attribution = cam(
            test_images, targets=targets, aug_smooth=True, eigen_smooth=True
        )
        predictions = cam.outputs
        if return_raw:
            return test_images, attribution, targets

    test_images_formatted = np.swapaxes(np.swapaxes(test_images, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution,
        (test_images_formatted.detach().cpu() * 0.5 + 0.5),  # pyright: ignore
        test_labels.detach().cpu().numpy(),
        predictions.detach().cpu().numpy(),
    )


@timeit
def calc_pytorch_gradcam_deep(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
):
    warnings.warn("deprecated", DeprecationWarning)
    exit()


@timeit
def calc_pytorch_gradcam_kpca(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net,
        loader,
        device,
        KPCA_CAM,
        x_batch,
        y_batch,
        background_images,
        background_labels,
        return_raw=False,
    )


@timeit
def _calc_pytorch_gradcam(
    net,
    loader,
    device,
    method,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation | Any:
    net.zero_grad()
    target_layers = [net.features[0][0]]
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch)
    test_images = test_images.to(device)
    predictions = None

    with method(model=net, target_layers=target_layers) as cam:
        targets = [
            ClassifierOutputTarget(test_labels[i]) for i in range(len(test_labels))
        ]
        attribution = cam(
            test_images, targets=targets, aug_smooth=True, eigen_smooth=True
        )
        predictions = cam.outputs

        if return_raw:
            return test_images, attribution, targets

    test_images_formatted = np.swapaxes(np.swapaxes(test_images, 1, -1), 1, 2)

    return AttributionExplanation(
        attribution,
        (test_images_formatted.detach().cpu() * 0.5 + 0.5),  # pyright: ignore
        test_labels.detach().cpu().numpy(),
        predictions.detach().cpu().numpy(),
    )
