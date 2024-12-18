from flwr.client import ClientApp

from fl_explainer.clients.dummy_client import dummy_client_fn

# Flower ClientApp
app = ClientApp(dummy_client_fn)
