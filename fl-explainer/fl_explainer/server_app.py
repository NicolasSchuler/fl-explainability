from flwr.server import ServerApp

from fl_explainer.strategies.central import central_server_fn

# Create ServerApp
app = ServerApp(server_fn=central_server_fn)
