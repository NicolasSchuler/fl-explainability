from typing import List, Optional

import numpy as np
from flwr.client import Client, NumPyClient
from flwr.common import Context, EvaluateRes, FitRes, GetParametersRes
from flwr_datasets import FederatedDataset

from fl_explainer.common import ClientMethods
from fl_explainer.models import get_model


class DummyClient(NumPyClient):
    def __init__(self, net):
        self.net = net

    def get_parameters(self, config):
        return get_parameters(self.net)

    def fit(self, parameters, config):
        return parameters, 0, {}

    def evaluate(self, parameters, config):
        return 0.0, 0, {}


@staticmethod
def get_parameters(net) -> List[np.ndarray]:
    return [val.detach().cpu().numpy() for _, val in net.state_dict().items()]


@staticmethod
def client_fn(
    context: Context, *args, method: Optional[ClientMethods] = None, fds: Optional[FederatedDataset] = None, **kwargs
) -> tuple[FitRes | EvaluateRes | GetParametersRes, Context] | Client:
    client = DummyClient(get_model()).to_client()
    if method is None:
        # Using as Actor -> flwr compatible
        return client
    else:
        # Using as Task
        res = None

        match method:
            case ClientMethods.FIT:
                res = client.fit(*args)
            case ClientMethods.EVALUATE:
                res = client.evaluate(*args)
            case _:
                raise NotImplementedError

        client = None
        return res, context
