from flwr.client import ClientApp

from fl_explainer.clients.explainer_client import explainer_client_fn

# Flower ClientApp
app = ClientApp(client_fn=explainer_client_fn)
