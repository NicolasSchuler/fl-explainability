from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import torch.nn as nn
from captum._utils.models.linear_model import SkLearnLinearRegression
from captum.attr import (
    Deconvolution,
    DeepLift,
    DeepLiftShap,
    GradientShap,
    GuidedBackprop,
    GuidedGradCam,
    InputXGradient,
    IntegratedGradients,
    Lime,
    Saliency,
)
from captum.attr._core.lime import get_exp_kernel_similarity_function
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets.visualization import plot_label_distributions
from torch.profiler import ProfilerActivity
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from fl_explainer.common import BACKGROUND_SIZE, RESULT_PATH, SEED, timeit, Explanation


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_last = nn.Conv2d(24, 16, 5)
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 24, 5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            self.conv_last,
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layer = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = self.fc_layer(x)
        return x


fds = None  # Cache FederatedDataset
activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA, ProfilerActivity.XPU]
cifar10_classes = {
    0: "airplane",
    1: "automobile",
    2: "bird",
    3: "cat",
    4: "deer",
    5: "dog",
    6: "frog",
    7: "horse",
    8: "ship",
    9: "truck",
}


def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
    return batch


pytorch_transforms = Compose([ToTensor(), Normalize(mean=0.5, std=0.5)])


def load_data(partition_id: int, num_partitions: int, batch_size: int):
    """Load partition CIFAR10 data."""
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )
        figure, axis, df = plot_label_distributions(
            fds.partitioners["train"],
            label_name="label",
            plot_type="bar",
            partition_id_axis="x",
            legend=True,
            size_unit="absolute",
            verbose_labels=True,
            title="Per Partition Labels Distribution",
        )
        figure.savefig(RESULT_PATH + "train-distribution.png")
        plt.close(figure)
    partition = fds.load_partition(partition_id)
    # Divide data on each node: 80% train, 20% test
    partition_train_test = partition.train_test_split(test_size=0.2, seed=SEED)

    partition_train_test = partition_train_test.with_transform(apply_transforms)
    trainloader = DataLoader(
        partition_train_test["train"],  # pyright: ignore[reportArgumentType]
        batch_size=batch_size,
        shuffle=True,
    )
    testloader = DataLoader(
        partition_train_test["test"],  # pyright: ignore[reportArgumentType]
        batch_size=batch_size,
        num_workers=4,
    )
    return trainloader, testloader


def load_validation_data(num_partitions):
    global fds
    if fds is None:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )
    return fds.load_split("test")


def train(net, trainloader, epochs, device):
    ("""Train the model on the training set.""",)
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    net.train()
    running_loss = 0.0
    # with profile(activities=activities, record_shapes=True) as prof:
    #    with record_function("model_training"):
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"]
            labels = batch["label"]
            optimizer.zero_grad()
            loss = criterion(net(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

    avg_trainloss = running_loss / len(trainloader)
    # print(prof.key_averages().table(sort_by="self_cpu_memory_usage", row_limit=10))
    # prof.export_chrome_trace(f"trace-{datetime.datetime.now()}.json")
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy


def get_weights(net):
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_weights(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


@timeit
def calc_shap_deepexplainer_attribution(net, valloader, device):
    net.eval()
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    )
    background_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[i]["img"]) for i in range(BACKGROUND_SIZE)]
        )
    ).to(device)

    e = shap.DeepExplainer(net, background_images)
    shap_values = e.shap_values(test_images)
    predictions = net(test_images.to(device)).detach().cpu().numpy()
    attribution = np.transpose(shap_values, (4, 0, 2, 3, 1))
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    del e
    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_integrated_gradients(net, valloader, device):
    ig = IntegratedGradients(net)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (
        (ig.attribute(inputs=test_images, target=targets, baselines=test_images * 0))
        .cpu()
        .numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_saliency(net, valloader, device):
    saliency = Saliency(net)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (saliency.attribute(inputs=test_images, target=targets)).cpu().numpy()
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_deeplift(net, valloader, device):
    deeplift = DeepLift(net)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (
        (
            # TODO: baselines correct?
            deeplift.attribute(
                inputs=test_images, target=targets, baselines=test_images * 0
            )
        )
        .detach()
        .cpu()
        .numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_deeplift_shap(net, valloader, device):
    deeplift_shap = DeepLiftShap(net)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (
        (
            # TODO: baselines correct? additionally set n_samples?
            deeplift_shap.attribute(
                inputs=test_images, target=targets, baselines=test_images * 0
            )
        )
        .detach()
        .cpu()
        .numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_gradient_shap(net, valloader, device):
    gradient_shap = GradientShap(net)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (
        (
            # TODO: baselines correct?
            gradient_shap.attribute(
                inputs=test_images, target=targets, baselines=test_images * 0
            )
        )
        .detach()
        .cpu()
        .numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_input_x_gradient(net, valloader, device):
    ixg = InputXGradient(net)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (
        (ixg.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_guided_backprop(net, valloader, device):
    gbp = GuidedBackprop(net)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (
        (gbp.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_guided_gradcam(net, valloader, device):
    gcam = GuidedGradCam(net, net.conv_last)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (
        (gcam.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_deconvolution(net, valloader, device):
    dcov = Deconvolution(net)
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    attribution = (
        (dcov.attribute(inputs=test_images, target=targets)).detach().cpu().numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )
    attribution = np.swapaxes(np.swapaxes(attribution, 1, -1), 1, 2)

    return Explanation(attribution, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_captum_lime(net, valloader, device):
    # TODO: Meaningful implementation
    lime = Lime(
        net,
        interpretable_model=SkLearnLinearRegression(),
        similarity_func=get_exp_kernel_similarity_function("euclidean", kernel_width=5),
    )
    idxs = {}

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = torch.LongTensor(sorted(idxs)).to(device)
    # Baselines is black image see original paper
    model_params = (
        (
            lime.attribute(
                inputs=test_images,
                target=targets,
                n_samples=50,
                perturbations_per_eval=16,
            )
        )
        .detach()
        .cpu()
        .numpy()
    )
    predictions = net(test_images).detach().cpu().numpy()
    test_images_formatted = np.swapaxes(
        np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2
    )

    return Explanation(model_params, (test_images_formatted * 0.5 + 0.5), predictions)


@timeit
def calc_pytorch_gradcam(net, valloader, device):
    target_layers = [net.conv_last]
    idxs = {}
    predictions = None

    for idx, data in enumerate(valloader):
        if len(idxs) == cifar10_classes:
            # gathered one sample from each class
            break
        label = data["label"]
        if label not in idxs.keys():
            idxs[label] = idx
        else:
            continue
    test_images = torch.as_tensor(
        np.array(
            [pytorch_transforms(valloader[idxs[key]]["img"]) for key in sorted(idxs)]
        )
    ).to(device)

    targets = [ClassifierOutputTarget(key) for key in sorted(idxs)]
    with GradCAM(model=net, target_layers=target_layers) as cam:
        attribution = cam(
            test_images, targets=targets, aug_smooth=True, eigen_smooth=True
        )
        predictions = cam.outputs

    test_images_formatted = np.swapaxes(np.swapaxes(test_images, 1, -1), 1, 2)

    return Explanation(
        attribution,
        (test_images_formatted.cpu() * 0.5 + 0.5),
        predictions.detach().cpu().numpy(),
    )


def test_validation_prediction(net, valloader, device):
    net.eval()
    with torch.no_grad():
        loader = valloader.with_transform(apply_transforms)
        dataloader = DataLoader(loader, batch_size=32, shuffle=False, num_workers=4)
        results = []
        for batch in dataloader:
            outputs = net(batch["img"].to(device))
            results.extend(outputs.cpu().numpy())
        labels = np.array(valloader["label"])
        result = np.array(results)
        return labels, result
