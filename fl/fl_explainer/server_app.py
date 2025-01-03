# Create ServerApp
from flwr.server import ServerApp

from fl_explainer.strategies.explainer import explainer_server_fn

server_app = ServerApp(server_fn=explainer_server_fn)
