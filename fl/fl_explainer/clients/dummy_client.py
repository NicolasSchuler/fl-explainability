import copy
from typing import List

import numpy as np
from flwr.client import NumPyClient
from flwr.common import Context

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
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


@staticmethod
def dummy_client_fn(context: Context):
    return DummyClient(get_model()).to_client()


def client_fn_wrapper(context: Context, method: ClientMethods, fds, *args):
    client = DummyClient(get_model()).to_client()
    res = None

    match method:
        case ClientMethods.FIT:
            res = copy.deepcopy(client.fit(*args))
        case ClientMethods.EVALUATE:
            res = client.evaluate(*args)
        case _:
            raise NotImplementedError

    # client = None
    return res
