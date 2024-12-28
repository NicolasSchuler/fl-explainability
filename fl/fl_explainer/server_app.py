from flwr.server import ServerApp

from fl_explainer.strategies.explainer import explainer_server_fn

# Create ServerApp
app = ServerApp(server_fn=explainer_server_fn)
