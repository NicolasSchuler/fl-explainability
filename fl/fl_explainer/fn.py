from flwr.client import ClientApp

from fl_explainer.clients.dummy_client import client_fn
from fl_explainer.strategies.central import central_server_fn

server_fn = central_server_fn

client_fn = client_fn


def client_fn_wrapper(context):
    return client_fn(context)


# Create ClientApp
client_app = ClientApp(client_fn=client_fn_wrapper)
