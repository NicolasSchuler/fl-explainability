import random
from logging import DEBUG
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
    XGradCAM,
)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from fl_explainer.constants import BACKGROUND_SIZE, LIME_NUM_SAMPLES
from fl_explainer.task import cifar10_classes, pytorch_transforms, zero_grad
from fl_explainer.utils import timeit
from fl_explainer.xai.explanation import AttributionExplanation


def _generate_test_images(loader, device) -> Tuple[torch.Tensor, torch.Tensor]:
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
    with torch.enable_grad():
        e = shap.DeepExplainer(net, background_images)
        # num_samples X input_shape X num_model_outputs
        shap_values = e.shap_values(test_images)
    predictions = net(test_images).detach().cpu().numpy()
    log(DEBUG, f"SHAP-VALUES: {shap_values.shape}")  # type: ignore
    # num_samples X num_model_outputs X Input shape (w,h,c)
    attribution = np.transpose(shap_values, axes=(0, 4, 2, 3, 1))
    test_images_formatted = np.swapaxes(np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2)
    del e
    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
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
    with torch.enable_grad():
        e = shap.GradientExplainer(net, background_images, batch_size=50)
        # num_samples X input_shape X num_model_outputs
        shap_values = e.shap_values(test_images)
    predictions = net(test_images).detach().cpu().numpy()
    log(DEBUG, f"SHAP-VALUES: {shap_values.shape}")  # type: ignore
    # num_samples X num_model_outputs X Input shape (w,h,c)
    attribution = np.transpose(shap_values, axes=(0, 4, 2, 3, 1))
    test_images_formatted = np.swapaxes(np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2)
    del e
    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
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
    targets = test_labels
    attribution = (cap.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2)
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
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
    deeplift_shap = method(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    background_images, background_labels = _reconcile_background_images(
        loader, background_images, background_labels, device
    )
    targets = test_labels
    attribution = (
        (deeplift_shap.attribute(inputs=test_images, target=targets, baselines=background_images))
        .detach()
        .cpu()
        .numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2)
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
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
    zero_grad(net)
    cap = GuidedGradCam(net, layer=net.features[0][0])
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    targets = test_labels

    # Baselines is black image see original paper
    attribution = (cap.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2)
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (test_images_formatted * 0.5 + 0.5),
        test_labels.detach().cpu().numpy(),
        predictions,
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
    zero_grad(net)
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    predictions = None

    with torch.enable_grad():
        with FullGrad(model=net, target_layers=[]) as cam:
            targets = [ClassifierOutputTarget(test_labels[i]) for i in range(len(test_labels))]
            attribution = cam(test_images, targets=targets)  # type:ignore
            predictions = cam.outputs
    if return_raw:
        return test_images, attribution, targets

    test_images_formatted = np.swapaxes(np.swapaxes(test_images, 1, -1), 1, 2)

    assert not np.isnan(attribution).any()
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
    zero_grad(net)
    target_layers = [net.features[0][0]]
    test_images, test_labels = _reconcile_test_images(loader, x_batch, y_batch, device)
    predictions = None

    with torch.enable_grad():
        with method(model=net, target_layers=target_layers) as cam:
            targets = [ClassifierOutputTarget(int(test_labels[i])) for i in range(len(test_labels))]
            attribution = cam(test_images, targets=targets, eigen_smooth=True)
            predictions = cam.outputs

    if return_raw:
        return test_images, attribution, targets

    test_images_formatted = np.swapaxes(np.swapaxes(test_images, 1, -1), 1, 2)

    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        (test_images_formatted.detach().cpu() * 0.5 + 0.5),  # pyright: ignore
        test_labels.detach().cpu().numpy(),
        predictions.detach().cpu().numpy(),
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

    def batch_predict(images):
        net.to(device)
        net.eval()
        batch = torch.stack(tuple(pytorch_transforms(i) for i in images), dim=0)
        batch = batch.to(device)
        logits = net(batch)
        probs = F.softmax(logits, dim=1)
        return probs.detach().cpu().numpy()

    att = []
    predictions = []
    for i in range(len(test_images)):
        x = np.moveaxis(test_images[i].detach().cpu().numpy(), 0, -1)
        label = int(test_labels[i].detach().cpu())
        explanation = explainer.explain_instance(
            x, batch_predict, top_labels=len(cifar10_classes.keys()), hide_color=0, num_samples=LIME_NUM_SAMPLES
        )
        temp, _mask = explanation.get_image_and_mask(label, positive_only=False, num_features=5, hide_rest=True)
        att.append(torch.from_numpy(temp))
        predictions.append(net(test_images[i].unsqueeze(0).to(device)))

    attribution = torch.stack(att).detach().cpu().numpy()
    assert not np.isnan(attribution).any()
    return AttributionExplanation(
        attribution,
        test_images.detach().cpu().numpy(),
        test_labels.detach().cpu().numpy(),
        np.squeeze(torch.stack(predictions).detach().cpu().numpy(), 1),
    )
