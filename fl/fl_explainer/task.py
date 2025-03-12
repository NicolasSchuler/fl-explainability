import numpy as np
from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from flwr.common import NDArray, NDArrays, Parameters
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import (
    DirichletPartitioner,
    ExponentialPartitioner,
    IidPartitioner,
    InnerDirichletPartitioner,
    LinearPartitioner,
    NaturalIdPartitioner,
    PathologicalPartitioner,
    ShardPartitioner,
    SquarePartitioner,
)
from flwr_datasets.visualization import plot_label_distributions
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

from fl_explainer.constants import (
    LR,
    SEED,
    TEST_SIZE,
)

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


def transform_map(data):
    data["img"] = pytorch_transforms(data["img"])
    return data


def load_fds(num_partitions: int, partitioner_str="IID", alpha=0.1):
    """Load fds for CIFAR10 data."""
    match partitioner_str:
        case "IID":
            partitioner = IidPartitioner(num_partitions=num_partitions)
        case "Dirichlet":
            partitioner = DirichletPartitioner(num_partitions=num_partitions, alpha=alpha, partition_by="label")
        case "Natural":
            partitioner = NaturalIdPartitioner(partition_by="label")
        case "Exponential":
            partitioner = ExponentialPartitioner(num_partitions)
        case "Square":
            partitioner = SquarePartitioner(num_partitions)
        case "Shard":
            partitioner = ShardPartitioner(num_partitions, partition_by="label", shard_size=64)
        case "Linear":
            partitioner = LinearPartitioner(num_partitions)
        case "Pathological":
            partitioner = PathologicalPartitioner(
                num_partitions=num_partitions,
                partition_by="label",
                num_classes_per_partition=1,
                class_assignment_mode="first-deterministic",
            )
        case "InnerDirichlet":
            partitioner = InnerDirichletPartitioner(partition_sizes=[6000] * 10, partition_by="label", alpha=alpha)
        case _:
            raise ValueError("Partioner could not be selected!")
    fds = FederatedDataset(dataset="uoft-cs/cifar10", partitioners={"train": partitioner}, shuffle=False)
    return fds


def load_data(partition_id: int, batch_size: int, fds, exp_path: Path):
    dist_path = exp_path / "distribution.csv"
    figure_path = exp_path / "train-distribution.png"

    if not dist_path.exists() or not figure_path.exists():
        figure, _axis, df = plot_label_distributions(
            fds.partitioners["train"],
            label_name="label",
            plot_type="bar",
            partition_id_axis="x",
            legend=True,
            size_unit="absolute",
            verbose_labels=True,
            title="Per Partition Labels Distribution",
        )
        df.to_csv(dist_path)
        figure.savefig(figure_path)
        plt.close(figure)
    partition = fds.load_partition(partition_id)
    partition_train_test = partition.train_test_split(test_size=TEST_SIZE, seed=SEED)

    partition_train_test = partition_train_test.with_transform(apply_transforms)
    trainloader = DataLoader(
        partition_train_test["train"],  # pyright: ignore[reportArgumentType]
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=2,
    )
    testloader = DataLoader(
        partition_train_test["test"],  # pyright: ignore[reportArgumentType]
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=2,
    )
    return trainloader, testloader


def load_validation_data(fds: FederatedDataset):
    return fds.load_split("test")


def train(net, trainloader, epochs: int, device, weight_decay=0, client_id=None):
    ("""Train the model on the training set.""",)
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=weight_decay)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    scaler = torch.GradScaler(enabled=True)
    net.train()
    running_loss = 0.0
    skip_lr_sched = False
    for _ in range(epochs):
        for batch in trainloader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=str(device), enabled=True):
                if client_id and client_id in [5]:
                    # Shift labels
                    # labels = (batch["label"] + 1) % 10
                    # Random labels
                    # labels = torch.randint(0, 10, batch["label"].shape)
                    pass
                else:
                    labels = batch["label"]
                loss = criterion(net(batch["img"].to(device)), labels.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scale = scaler.get_scale()
            scaler.update()
            skip_lr_sched = scale > scaler.get_scale()
            running_loss += loss.item()
        if not skip_lr_sched:
            exp_lr_scheduler.step()
    avg_trainloss = running_loss / len(trainloader.dataset)
    del scaler, optimizer, exp_lr_scheduler, criterion
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    net.eval()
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
    loss = loss / len(testloader.dataset)
    del criterion
    return loss, accuracy


@torch.no_grad()
def get_weights(net) -> list[NDArray]:
    net.eval()
    state = net.state_dict()
    return [state[k].detach().cpu().numpy() for k in sorted(state)]


@torch.no_grad()
def set_weights(net, parameters: NDArrays):
    net.eval()
    sorted_keys = sorted(net.state_dict().keys())
    dic = OrderedDict.fromkeys(sorted_keys)
    for k, p in zip(dic.keys(), parameters):
        dic[k] = torch.from_numpy(p)
    net.load_state_dict(dic, strict=True)


def check_shared_memory(ins):
    return ins.parameters.tensor_type == "padded.numpy.ndarray"


def remove_padding_shm(ins) -> Parameters:
    ins.parameters.tensors = list(map(lambda e: e[:-1], ins.parameters.tensors))
    ins.parameters.tensor_type = "numpy.ndarray"
    return ins.parameters


def test_validation_prediction(net, valloader, device, batch_size=32):
    net.eval()
    with torch.no_grad():
        loader = valloader.with_transform(apply_transforms)
        dataloader = DataLoader(loader, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=2)
        preds = torch.empty(0, len(cifar10_classes), dtype=torch.float, device=device)
        labels = torch.empty(0, dtype=torch.long, device=device)
        for batch in dataloader:
            outputs = net(batch["img"].to(device))
            preds = torch.cat((preds, outputs), dim=0)
            labels = torch.cat((labels, batch["label"].to(device)), 0)
        return labels.detach().cpu().numpy(), preds.detach().cpu().numpy()


@staticmethod
def zero_grad(net: torch.nn.Module):
    for param in net.parameters():
        param.grad = None
