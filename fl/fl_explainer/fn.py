from typing import cast

from flwr.client import Client, ClientApp
from flwr.common import Context

from fl_explainer.clients.explainer_client import client_fn
from fl_explainer.strategies.explainer_optimize import explainer_server_fn

server_fn = explainer_server_fn

client_fn = client_fn


def client_fn_wrapper(context: Context) -> Client:
    return cast(Client, client_fn(context))


# Create ClientApp
client_app = ClientApp(client_fn=client_fn_wrapper)
