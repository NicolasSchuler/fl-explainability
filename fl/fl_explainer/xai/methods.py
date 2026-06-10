import random
from logging import DEBUG, WARNING
from typing import Any, Optional, Tuple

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
from flwr.common import log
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
    ShapleyCAM,
    XGradCAM,
)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from fl_explainer.constants import BACKGROUND_SIZE, LIME_NUM_SAMPLES
from fl_explainer.task import cifar10_classes, pytorch_transforms, zero_grad
from fl_explainer.utils import timeit, normalize
from fl_explainer.xai.explanation import AttributionExplanation

INTERNAL_BATCH_SIZE = 10
_RELU_WARNING_CACHE: set[tuple[int, str]] = set()
_DEEPLIFT_WARNING_CACHE: set[tuple[int, str]] = set()
_POTENTIALLY_UNSUPPORTED_DEEPLIFT_ACTS = (torch.nn.SiLU, torch.nn.GELU, torch.nn.Mish, torch.nn.Hardswish)


def _warn_relu_dependent_method(net: torch.nn.Module, method_name: str) -> None:
    key = (id(net), method_name)
    if key in _RELU_WARNING_CACHE:
        return
    if any(isinstance(module, torch.nn.ReLU) for module in net.modules()):
        return

    act_names = sorted({
        type(module).__name__ for module in net.modules() if isinstance(module, _POTENTIALLY_UNSUPPORTED_DEEPLIFT_ACTS)
    })
    act_suffix = f" Found activations: {', '.join(act_names)}." if act_names else ""
    log(
        WARNING,
        f"[XAI] {method_name} relies on ReLU modules for backward-hook behavior, but model has no nn.ReLU modules."
        f" Output may degenerate to plain gradients.{act_suffix}",
    )
    _RELU_WARNING_CACHE.add(key)


def _warn_deeplift_activation_support(net: torch.nn.Module, method_name: str) -> None:
    key = (id(net), method_name)
    if key in _DEEPLIFT_WARNING_CACHE:
        return
    unsupported = sorted({
        type(module).__name__ for module in net.modules() if isinstance(module, _POTENTIALLY_UNSUPPORTED_DEEPLIFT_ACTS)
    })
    if not unsupported:
        return

    log(
        WARNING,
        f"[XAI] {method_name} may be approximate for this model. Captum DeepLift supports only a limited set of"
        f" non-linearities; detected: {', '.join(unsupported)}.",
    )
    _DEEPLIFT_WARNING_CACHE.add(key)


def _generate_test_images(loader, device) -> Tuple[torch.Tensor, torch.Tensor]:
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

    return (
        torch.from_numpy(np.array([pytorch_transforms(loader[idxs[key]]["img"]) for key in sorted(idxs)]))
        .to(device)
        .requires_grad_(True),
        torch.from_numpy(np.array(sorted(idxs))).to(device),
    )


def _generate_background_images(loader, device) -> Tuple[torch.Tensor, torch.Tensor]:
    sample_list = random.sample(range(len(loader)), BACKGROUND_SIZE)

    return (
        torch.from_numpy(np.array([pytorch_transforms(loader[i]["img"]) for i in sample_list])).to(device),
        torch.from_numpy(np.array([loader[i]["label"] for i in sample_list])).to(device),
    )


def _reconcile_test_images(
    loader, x_batch: Optional[torch.Tensor] = None, y_batch: Optional[torch.Tensor] = None, device="cpu"
):
    if loader is None or (x_batch is not None and y_batch is not None):
        assert x_batch is not None and y_batch is not None
        assert isinstance(x_batch, torch.Tensor) and isinstance(y_batch, torch.Tensor)
        return (x_batch.to(device).requires_grad_(), y_batch.to(device))
    else:
        return _generate_test_images(loader, device)


def _reconcile_background_images(loader, background_images=None, background_labels=None, device="cpu"):
    if loader is None:
        assert background_images is not None and background_labels is not None
        assert isinstance(background_images, torch.Tensor) and isinstance(background_labels, torch.Tensor)
        return (background_images.to(device), background_labels.to(device))
    else:
        return _generate_background_images(loader, device)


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
    zero_grad(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    background_images, background_labels = _reconcile_background_images(
        loader, background_images, background_labels, device
    )

    test_images_vb = torch.split(test_images, INTERNAL_BATCH_SIZE, dim=0)
    test_labels_vb = torch.split(test_labels, INTERNAL_BATCH_SIZE, dim=0)
    att = []
    preds = []
    img_formatted = []

    for img, target in zip(test_images_vb, test_labels_vb):
        with torch.enable_grad():
            e = shap.DeepExplainer(net, background_images)
            # num_samples X input_shape X num_model_outputs
            shap_values = e.shap_values(img)
        predictions = net(img).detach().cpu().numpy()
        log(DEBUG, f"SHAP-VALUES: {shap_values.shape}")  # type: ignore
        # num_samples X num_model_outputs X Input shape (w,h,c)
        attribution = np.transpose(shap_values, axes=(0, 4, 2, 3, 1))
        test_images_formatted = np.swapaxes(np.swapaxes(img.detach().cpu().numpy(), 1, -1), 1, 2)
        del e
        att.append(attribution)
        preds.append(predictions)
        img_formatted.append(test_images_formatted)
    attribution = np.concatenate(att)
    preds = np.concatenate(preds)
    imgs = np.concatenate(img_formatted)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (imgs * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        preds,
    )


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
    zero_grad(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    background_images, background_labels = _reconcile_background_images(
        loader, background_images, background_labels, device
    )

    test_images_vb = torch.split(test_images, INTERNAL_BATCH_SIZE, dim=0)
    test_labels_vb = torch.split(test_labels, INTERNAL_BATCH_SIZE, dim=0)

    att = []
    preds = []
    img_formatted = []

    for img, target in zip(test_images_vb, test_labels_vb):
        with torch.enable_grad():
            e = shap.GradientExplainer(net, background_images, batch_size=50)
            # num_samples X input_shape X num_model_outputs
            shap_values = e.shap_values(img)
        predictions = net(img).detach().cpu().numpy()
        log(DEBUG, f"SHAP-VALUES: {shap_values.shape}")  # type: ignore
        # num_samples X num_model_outputs X Input shape (w,h,c)
        attribution = np.transpose(shap_values, axes=(0, 4, 2, 3, 1))
        test_images_formatted = np.swapaxes(np.swapaxes(img.detach().cpu().numpy(), 1, -1), 1, 2)
        del e
        att.append(attribution)
        preds.append(predictions)
        img_formatted.append(test_images_formatted)

    attribution = np.concatenate(att)
    preds = np.concatenate(preds)
    imgs = np.concatenate(img_formatted)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (imgs * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        preds,
    )


# CAPTUM Library
@timeit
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


@timeit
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


@timeit
def calc_captum_deeplift(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    _warn_deeplift_activation_support(net, "DeepLift")
    return _calc_captum_no_baseline(
        net,
        loader,
        device,
        DeepLift,
        x_batch,
        y_batch,
    )


def _calc_captum_no_baseline(
    net,
    loader,
    device,
    method,
    x_batch=None,
    y_batch=None,
) -> AttributionExplanation:
    zero_grad(net)
    cap = method(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    # Virtual Batching
    test_images_vb = torch.split(test_images, INTERNAL_BATCH_SIZE, dim=0)
    test_labels_vb = torch.split(test_labels, INTERNAL_BATCH_SIZE, dim=0)
    att = []
    preds = []
    img_formatted = []

    for img, target in zip(test_images_vb, test_labels_vb):
        img = img.detach().clone()
        target = target.detach().clone()
        attribution = cap.attribute(inputs=img, target=target).detach().cpu().numpy()
        predictions = net(img).detach().cpu().numpy()
        test_images_formatted = np.swapaxes(np.swapaxes(img.detach().cpu().numpy(), 1, -1), 1, 2)
        attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)
        att.append(attribution)
        preds.append(predictions)
        img_formatted.append(test_images_formatted)

    attribution = np.concatenate(att)
    preds = np.concatenate(preds)
    imgs = np.concatenate(img_formatted)
    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (imgs * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        preds,
    )


@timeit
def calc_captum_deeplift_shap(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    _warn_deeplift_activation_support(net, "DeepLiftShap")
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
    zero_grad(net)
    m = method(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    background_images, background_labels = _reconcile_background_images(
        loader, background_images, background_labels, device
    )
    test_images_vb = torch.split(test_images, INTERNAL_BATCH_SIZE, dim=0)
    test_labels_vb = torch.split(test_labels, INTERNAL_BATCH_SIZE, dim=0)
    att = []
    preds = []
    img_formatted = []

    for img, target in zip(test_images_vb, test_labels_vb):
        img = img.detach().clone()
        target = target.detach().clone()

        attribution = (m.attribute(inputs=img, target=target, baselines=img * 0)).detach().cpu().numpy()
        predictions = net(img).detach().cpu().numpy()
        test_images_formatted = np.swapaxes(np.swapaxes(img.detach().cpu().numpy(), 1, -1), 1, 2)
        attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)
        att.append(attribution)
        preds.append(predictions)
        img_formatted.append(test_images_formatted)

    attribution = np.concatenate(att)
    preds = np.concatenate(preds)
    imgs = np.concatenate(img_formatted)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (imgs * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        preds,
    )


@timeit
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


@timeit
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


@timeit
def calc_captum_guided_backprop(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    _warn_relu_dependent_method(net, "GuidedBackprop")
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
    _warn_relu_dependent_method(net, "GuidedGradCam")
    zero_grad(net)
    cap = GuidedGradCam(net, layer=net.features[0][0])
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    test_images_vb = torch.split(test_images, INTERNAL_BATCH_SIZE, dim=0)
    test_labels_vb = torch.split(test_labels, INTERNAL_BATCH_SIZE, dim=0)
    att = []
    preds = []
    img_formatted = []
    # Baselines is black image see original paper
    for img, target in zip(test_images_vb, test_labels_vb):
        img = img.detach().clone()
        target = target.detach().clone()

        attribution = (cap.attribute(inputs=img, target=target)).detach().cpu().numpy()
        predictions = net(img).detach().cpu().numpy()
        test_images_formatted = np.swapaxes(np.swapaxes(img.detach().cpu().numpy(), 1, -1), 1, 2)
        attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)
        att.append(attribution)
        preds.append(predictions)
        img_formatted.append(test_images_formatted)

    attribution = np.concatenate(att)
    preds = np.concatenate(preds)
    imgs = np.concatenate(img_formatted)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (imgs * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        preds,
    )


@timeit
def calc_captum_deconvolution(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
) -> AttributionExplanation:
    _warn_relu_dependent_method(net, "Deconvolution")
    return _calc_captum_no_baseline(
        net,
        loader,
        device,
        Deconvolution,
        x_batch,
        y_batch,
    )


@timeit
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


@timeit
def calc_pytorch_gradcam(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net, loader, device, GradCAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
    )


@timeit
def calc_pytorch_shapleycam(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net, loader, device, ShapleyCAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
    )


@timeit
def calc_pytorch_hirescam(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net, loader, device, HiResCAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
    )


@timeit
def calc_pytorch_gradcam_elementwise(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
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
        return_rgb,
    )


@timeit
def calc_pytorch_gradcam_plusplus(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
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
        return_rgb,
    )


@timeit
def calc_pytorch_gradcam_x(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net, loader, device, XGradCAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
    )


@timeit
def calc_pytorch_gradcam_ablation(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net, loader, device, AblationCAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
    )


@timeit
def calc_pytorch_gradcam_score(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net, loader, device, ScoreCAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
    )


@timeit
def calc_pytorch_gradcam_eigen(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net, loader, device, EigenCAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
    )


@timeit
def calc_pytorch_gradcam_eigen_grad(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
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
        return_rgb,
    )


@timeit
def calc_pytorch_gradcam_layer(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
    return_rgb=False,
) -> AttributionExplanation:
    return _calc_pytorch_gradcam(
        net, loader, device, LayerCAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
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
    return_rgb=False,
) -> AttributionExplanation | Any:
    zero_grad(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    predictions = None

    test_images_vb = torch.split(test_images, INTERNAL_BATCH_SIZE, dim=0)
    test_labels_vb = torch.split(test_labels, INTERNAL_BATCH_SIZE, dim=0)

    att = []
    preds = []
    img_formatted = []

    for img, target in zip(test_images_vb, test_labels_vb):
        with torch.enable_grad():
            with FullGrad(model=net, target_layers=[]) as cam:
                targets = [ClassifierOutputTarget(target[i]) for i in range(len(target))]
                attribution = cam(img, targets=targets)  # type:ignore
                predictions = cam.outputs.detach().cpu().numpy()
                att.append(attribution)
                preds.append(predictions)

        test_images_formatted = np.swapaxes(np.swapaxes(img.detach().cpu().numpy(), 1, -1), 1, 2)
        img_formatted.append(test_images_formatted)

    attribution = np.concatenate(att)
    if return_raw:
        return test_images, attribution, test_labels
    preds = np.concatenate(preds)
    imgs = np.concatenate(img_formatted)
    if return_rgb:
        attribution = np.repeat(np.expand_dims(attribution, axis=1), 3, 1)
        attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (imgs * 0.5 + 0.5),  # pyright: ignore
        test_labels.detach().cpu().numpy(),
        preds,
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
    raise NotImplementedError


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
    return_rgb=False,
) -> AttributionExplanation:
    """Generates Explanation with GradCam_KPCA

    Args:
        net (torch.Module): Pytorch model that is going to be explained
        loader (Dataset): Dataset that will be loaded data from except if `x_batch` and `y_batch` is provided, than this will be used
        device (torch.device): Device to be used for running the PyTorch model `net`
        x_batch (numpy.ndarray): If `x_batch` and `y_batch` is provided these will be used
        y_batch (numpy.ndarray): If `x_batch` and `y_batch` is provided these will be used
        background_images (numpy.ndarray): Background images that may be used by the specific explainer
        background_labels (numpy.ndarray): Labels of the Background images
        return_raw (bool): If explanation shall be provided in an unprocessed manner directly from the Library, otherwise the explanation is formatted in a standardized manner.

    Returns:
        AttributionExplanation: Generated Explanation with this method
    """
    return _calc_pytorch_gradcam(
        net, loader, device, KPCA_CAM, x_batch, y_batch, background_images, background_labels, return_raw, return_rgb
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
    return_rgb=False,
) -> AttributionExplanation | Any:
    zero_grad(net)
    target_layers = [net.features[0][0]]
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    predictions = None

    test_images_vb = torch.split(test_images, INTERNAL_BATCH_SIZE, dim=0)
    test_labels_vb = torch.split(test_labels, INTERNAL_BATCH_SIZE, dim=0)

    att = []
    preds = []
    img_formatted = []

    for img, target in zip(test_images_vb, test_labels_vb):
        with torch.enable_grad():
            with method(model=net, target_layers=target_layers) as cam:
                targets = [ClassifierOutputTarget(int(target[i])) for i in range(len(target))]
                attribution = cam(img, targets=targets, eigen_smooth=True)
                predictions = cam.outputs.detach().cpu().numpy()
                att.append(attribution)
                preds.append(predictions)
        test_images_formatted = np.swapaxes(np.swapaxes(img.detach().cpu().numpy(), 1, -1), 1, 2)
        img_formatted.append(test_images_formatted)

    attribution = np.concatenate(att)
    if return_raw:
        return test_images, attribution, test_labels  # targets

    preds = np.concatenate(preds)
    imgs = np.concatenate(img_formatted)

    if return_rgb:
        attribution = np.repeat(np.expand_dims(attribution, axis=1), 3, 1)
        attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (imgs * 0.5 + 0.5),  # pyright: ignore
        test_labels.detach().cpu().numpy(),
        preds,
    )


@timeit
def calc_python_lime(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    return_raw=False,
) -> AttributionExplanation | Any:
    import torch.nn.functional as F
    from lime import lime_image

    zero_grad(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    explainer = lime_image.LimeImageExplainer()
    test_images_np = np.swapaxes(np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2)
    # Convert from normalized [-1, 1] to image space [0, 1] for LIME.
    test_images_np = np.clip(test_images_np * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)

    def batch_predict(images):
        net.to(device)
        net.eval()
        img_batch = np.asarray(images, dtype=np.float32)
        # LIME image space [0, 1] -> model input space [-1, 1] with CHW layout.
        batch = torch.from_numpy(np.transpose(img_batch, (0, 3, 1, 2)))
        batch = ((batch - 0.5) / 0.5).to(device)
        with torch.no_grad():
            logits = net(batch)
            probs = F.softmax(logits, dim=1)
        return probs.detach().cpu().numpy()

    att = []
    predictions = []
    for i in range(len(test_images_np)):
        x = test_images_np[i]
        label = int(test_labels[i].detach().cpu())
        explanation = explainer.explain_instance(
            x, batch_predict, top_labels=len(cifar10_classes.keys()), hide_color=0, num_samples=LIME_NUM_SAMPLES
        )
        # Build a dense attribution map from superpixel weights.
        attribution = np.zeros_like(explanation.segments, dtype=np.float32)
        for segment_id, weight in explanation.local_exp[label]:
            attribution[explanation.segments == segment_id] = weight
        att.append(np.repeat(attribution[..., None], 3, axis=2))
        with torch.no_grad():
            predictions.append(net(test_images[i].unsqueeze(0).to(device)).detach().cpu().numpy())

    attribution = np.array(att, dtype=np.float32)
    preds = np.concatenate(predictions, axis=0)
    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        test_images_np,
        test_labels.detach().cpu().numpy(),
        preds,
    )


@timeit
def custom_explainer(
    net,
    loader,
    device,
    x_batch=None,
    y_batch=None,
    background_images=None,
    background_labels=None,
    weights=None,
    explainers=None,
):
    assert weights is not None
    assert explainers is not None
    assert all([len(weights[k]) == len(explainers) for k in weights.keys()])
    assert all([not np.any(np.isnan(weights[k])) for k in weights.keys()])

    explanations = []
    test_images = []
    test_labels = []
    predictions = []
    skipped = 0
    for idx, e in enumerate(explainers):
        if all([weights[k][idx] == 0.0 for k in weights.keys()]):
            skipped += 1
            # Explainer does not contribute to the explanation -> skip
            continue
        if loader is None:
            explanation = e.explain_with_input(
                net, device, x_batch, y_batch, background_images, background_labels, timeit=False
            )
        else:
            explanation = e.explain(net, loader, device)
        # Undo post-processing
        explanation.test_images = (np.swapaxes(np.swapaxes(explanation.test_images, 2, 1), -1, 1) - 0.5) * 2
        explanation.attribution = np.swapaxes(np.swapaxes(explanation.attribution, 2, 1), -1, 1)
        explanation.attribution = normalize(explanation.attribution)
        for idx_l, i in enumerate(explanation.test_labels):
            explanation.attribution[idx_l] = weights[i][idx] * explanation.attribution[idx_l]
        test_images.append(explanation.test_images)
        test_labels.append(explanation.test_labels)
        explanations.append(explanation.attribution)  # type
        predictions.append(explanation.attribution_predictions)

    assert all(np.array_equal(test_images[0], t) for t in test_images)
    assert all(np.array_equal(test_labels[0], t) for t in test_labels)
    assert len(explanations) == len(explainers) - skipped
    assert len(explanations[0]) == len(test_images[0])

    attribution = np.array(explanations).sum(axis=0)
    test_images_formatted = np.swapaxes(np.swapaxes(test_images[0], 1, -1), 1, 2)
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)
    prediction = np.mean(np.array(predictions), axis=0)

    assert not np.any(np.isnan(attribution))
    return AttributionExplanation(attribution, test_images_formatted, test_labels[0], prediction)
