"""fl-evaluation: A Flower / PyTorch app."""

from collections import OrderedDict

import torch
import torch.nn as nn
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets.visualization import plot_label_distributions
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor, Grayscale
import numpy as np
import shap
import pickle
import os
from flwr.common.logger import log
from logging import INFO
import matplotlib.pyplot as plt


# Use also VGG16, AlexNet, ResNet18, MobileNetV2
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 6, 5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(p=0.05),
            nn.Conv2d(6, 18, 5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layers = nn.Sequential(
            nn.Dropout(p=0.1),
            nn.Linear(18 * 5 * 5, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(-1, 18 * 5 * 5)
        x = self.fc_layers(x)
        return x


fds = None  # Cache FederatedDataset
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
pytorch_transforms = Compose(
    [ToTensor(), Normalize(mean=0.5, std=0.5)]
)
cifar10_classes = {
    0: "airplane",
    1: "automobile",
    2:"bird",
    3:"cat",
    4:"deer",
    5:"dog",
    6:"frog",
    7:"horse",
    8:"ship",
    9:"truck",
}


def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
    return batch


def load_data(
    partition_id: int, num_partitions: int, batch_size: int = 32, test_size: float = 0.2
):
    """Load partition CIFAR10 data."""
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        load_data_fds(num_partitions)
    partition = fds.load_partition(partition_id)
    # Divide data on each node: 80% train, 20% test
    partition_train_test = partition.train_test_split(test_size=test_size, seed=42)

    partition_train_test = partition_train_test.with_transform(apply_transforms)
    trainloader = DataLoader(
        partition_train_test["train"], batch_size=batch_size, shuffle=True
    )
    testloader = DataLoader(partition_train_test["test"], batch_size=batch_size)
    return trainloader, testloader

def load_data_fds(num_partitions):
    global fds
    log(INFO, "Load data file descriptor")
    partitioner = IidPartitioner(num_partitions=num_partitions)
    fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
            shuffle=False
        )
    train_partitioner = fds.partitioners["train"]
    
    fig, axis, df = plot_label_distributions(
        train_partitioner,
        label_name="label",
        plot_type="bar",
        size_unit="absolute",
        partition_id_axis="x",
        legend=True,
        verbose_labels=True,
        title="Per Partition Labels Distribution",
    )
    with open(os.getcwd() + "/results/experiment-1/distribution.dump", "wb") as f:
        pickle.dump(df, f)
    fig.savefig(os.getcwd() + "/results/experiment-1/distribution.png")
    plt.close(fig)

def load_data_global(num_partitions: int, batch_size: int = 32):
    global fds
    if fds is None:
        load_data_fds(num_partitions)
    dataset = fds.load_split("test").with_transform(apply_transforms)
    return DataLoader(
        dataset, batch_size=len(dataset), batch_sampler=None, shuffle=False
    )


def train(net, trainloader, epochs):
    log(INFO, "Started training")
    """Train the model on the training set."""
    net.to(DEVICE)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(DEVICE)
    optimizer = torch.optim.Adam(net.parameters(),lr=.08)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"]
            labels = batch["label"]
            optimizer.zero_grad()
            loss = criterion(net(images.to(DEVICE)), labels.to(DEVICE))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

    avg_trainloss = running_loss / len(trainloader)
    return avg_trainloss


def test(net, testloader):
    log(INFO, "Started testing")
    """Validate the model on the test set."""
    net.to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy


def test_validation_accuracy(net, testloader):
    net.eval()
    result = []
    result_probabilities = None
    with torch.no_grad():
        for data in testloader:
            images, labels = data["img"].to(DEVICE), data["label"].to(DEVICE)
            outputs = net(images)
            predictions = torch.max(outputs.data, 1).indices
            result.extend(zip(labels.cpu(), predictions.cpu()))
            if result_probabilities is None:
                result_probabilities = outputs.data.cpu().numpy()
            else:
                result_probabilities.stack(outputs.data.cpu().numpy())
    return np.array(result), result_probabilities


def get_weights(net):
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_weights(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def calc_attribution(net, dataloader):
    log(INFO, "Start Attribution calculation")
    net.eval()
    batch = next(iter(dataloader))
    images, labels = batch["img"], batch["label"]
    images, labels = images.to(DEVICE), labels.to(DEVICE)
    idxs = []

    for i, name in cifar10_classes.items():
        idx_list = (labels == i).nonzero(as_tuple=False)
        idxs.append(idx_list[0].item())

    test_images = torch.stack([images[i] for i in idxs])

    predictions = net(test_images).detach().cpu().numpy()

    e = shap.DeepExplainer(net, images)
    shap_values = e.shap_values(test_images)

    # Working RGB
    #attribution = [np.swapaxes(np.swapaxes(s, 1, -1), 1, 2) for s in shap_values]
    #test_images= np.swapaxes(np.swapaxes(test_images.detach().cpu().numpy(), 1, -1), 1, 2)

    attribution = np.transpose(shap_values, (4, 0, 2, 3, 1))
    test_images = np.swapaxes(np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2)

    # Single channel
    #attribution = np.transpose(shap_values, (4, 0, 2, 3, 1))
    #test_images = np.swapaxes(np.swapaxes(test_images.cpu().numpy(), 1, -1), 1, 2)
    del e
    log(INFO, "Finished Attribution calculation")
    return attribution, test_images, predictions
