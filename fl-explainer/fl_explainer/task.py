from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import torch
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets.visualization import plot_label_distributions
from torch.optim import lr_scheduler
from torch.profiler import ProfilerActivity
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

from fl_explainer.constants import (
    LR,
    RESULT_PATH,
    SEED,
    TEST_SIZE,
)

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
        df.to_csv(RESULT_PATH / "distribution.csv")
        figure.savefig(RESULT_PATH / "train-distribution.png")
        plt.close(figure)
    partition = fds.load_partition(partition_id)
    # Divide data on each node: 80% train, 20% test
    partition_train_test = partition.train_test_split(test_size=TEST_SIZE, seed=SEED)

    partition_train_test = partition_train_test.with_transform(apply_transforms)
    trainloader = DataLoader(
        partition_train_test["train"],  # pyright: ignore[reportArgumentType]
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
    )
    testloader = DataLoader(
        partition_train_test["test"],  # pyright: ignore[reportArgumentType]
        batch_size=batch_size,
        num_workers=4,
    )
    return trainloader, testloader


def load_validation_data(num_partitions: int):
    global fds
    if fds is None:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )
    return fds.load_split("test")


def train(net, trainloader, epochs: int, device):
    ("""Train the model on the training set.""",)
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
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
        exp_lr_scheduler.step()

    avg_trainloss = running_loss / len(trainloader)
    # print(prof.key_averages().table(sort_by="self_cpu_memory_usage", row_limit=10))
    # prof.export_chrome_trace(f"trace-{datetime.datetime.now()}.json")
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
    loss = loss / len(testloader)
    return loss, accuracy


def get_weights(net):
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_weights(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def module2traced(module, inputs):
    handles, modules = [], []

    def trace(module, inputs, outputs):
        modules.append(module)

    def traverse(module):
        for m in module.children():
            traverse(m)  # recursion is love
        is_leaf = len(list(module.children())) == 0
        if is_leaf:
            handles.append(module.register_forward_hook(trace))

    traverse(module)

    _ = module(inputs)

    [h.remove() for h in handles]

    return modules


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
