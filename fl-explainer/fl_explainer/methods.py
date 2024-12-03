import random

import numpy as np
import shap
import torch
from captum.attr import DeepLiftShap, Saliency

from fl_explainer.constants import BACKGROUND_SIZE
from fl_explainer.explanation import AttributionExplanation
from fl_explainer.task import cifar10_classes, pytorch_transforms


def calc_shap_deepexplainer(net, loader, device):
    pass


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


def calc_shap_gradient_exaplainer(net, loader, device):
    net.zero_grad()
    test_images = _generate_test_images(loader).to(device)
    e = shap.GradientExplainer(
        net, _generate_background_images(loader).to(device), batch_size=50
    )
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


def calc_captum_integrated_gradients(net, loader, device):
    pass


def calc_captum_saliency(net, loader, device):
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


def calc_captum_deeplift(net, loader, device):
    pass


def calc_captum_deeplift_shap(net, loader, device):
    net.zero_grad()
    deeplift_shap = DeepLiftShap(net)
    test_images = _generate_test_images(loader).to(device)
    background_images = _generate_test_images(loader).to(device)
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


def calc_captum_gradient_shap(net, loader, device):
    pass


def calc_captum_input_x_gradient(net, loader, device):
    pass


def calc_captum_guided_backprop(net, loader, device):
    pass


def calc_captum_guided_gradcam(net, loader, device):
    pass


def calc_captum_deconvolution(net, loader, device):
    pass


def calc_captum_lime(net, loader, device):
    pass


def calc_pytorch_gradcam(net, loader, device):
    pass
