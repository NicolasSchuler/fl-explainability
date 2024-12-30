from fl_explainer.clients.explainer_client import client_fn_wrapper
from fl_explainer.strategies.explainer import explainer_server_fn

client_fn = client_fn_wrapper
server_fn = explainer_server_fn
