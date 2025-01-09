from collections import OrderedDict

import matplotlib.pyplot as plt
import torch
from flwr.common import Parameters
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import SquarePartitioner
from flwr_datasets.visualization import plot_label_distributions
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

from fl_explainer.constants import (
    LR,
    RESULT_PATH,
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


def load_fds(num_partitions: int):
    """Load fds for CIFAR10 data."""
    # partitioner = NaturalIdPartitioner(partition_by="label")
    # partitioner = ExponentialPartitioner(num_partitions)
    partitioner = SquarePartitioner(num_partitions)
    # partitioner = ShardPartitioner(num_partitions, partition_by="label", shuffle=False, shard_size=32)
    # partitioner = LinearPartitioner(num_partitions)
    # partitioner = PathologicalPartitioner(
    #     num_partitions=num_partitions,
    #     partition_by="label",
    #     num_classes_per_partition=1,
    #     class_assignment_mode="first-deterministic",
    #     shuffle=False,
    # )
    # partitioner = IidPartitioner(
    #     num_partitions=num_partitions
    # )
    # partitioner = DirichletPartitioner(num_partitions=num_partitions, alpha=0.1, partition_by="label")
    fds = FederatedDataset(dataset="uoft-cs/cifar10", partitioners={"train": partitioner})
    return fds


def load_data(partition_id: int, batch_size: int, fds):
    dist_path = RESULT_PATH / "distribution.csv"
    figure_path = RESULT_PATH / "train-distribution.png"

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


def train(net, trainloader, epochs: int, device):
    ("""Train the model on the training set.""",)
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    scaler = torch.GradScaler(enabled=True)
    net.train()
    running_loss = 0.0
    skip_lr_sched = False
    for _ in range(epochs):
        for batch in trainloader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=str(device), enabled=True):
                loss = criterion(net(batch["img"].to(device)), batch["label"].to(device))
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


def get_weights(net):
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_weights(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.from_numpy(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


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
