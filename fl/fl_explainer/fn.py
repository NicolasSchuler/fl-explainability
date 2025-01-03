from flwr.client import ClientApp

from fl_explainer.clients.explainer_client import client_fn
from fl_explainer.strategies.explainer import explainer_server_fn

server_fn = explainer_server_fn

client_fn = client_fn


def client_fn_wrapper(context):
    return client_fn(context)


# Create ClientApp
client_app = ClientApp(client_fn=client_fn_wrapper)
