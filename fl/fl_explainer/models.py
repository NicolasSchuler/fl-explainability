from functools import lru_cache
from logging import DEBUG

import torch
from flwr.common import log
from torch import nn
from torchvision.models import efficientnet_v2_s

from fl_explainer.task import cifar10_classes


@lru_cache(1)
def get_model() -> torch.nn.Module:
    log(DEBUG, "[Model] Get Model")
    model = efficientnet_v2_s(weights="IMAGENET1K_V1", progress=False)
    n_features = model.features[-1].out_channels
    last_seq = nn.Sequential(nn.Dropout(p=0.2, inplace=False), nn.Linear(n_features, len(cifar10_classes)))
    model.classifier = last_seq
    return torch.jit.script(model)
