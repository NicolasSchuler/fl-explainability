from flwr.client import NumPyClient, Client
from utils.common import get_parameters,set_parameters
from models.model import train, test, Net, calc_attribution
from dataset import load_datasets
from flwr.common import Context

class FlowerClient(NumPyClient):
    def __init__(self, partition_id, net, trainloader, valloader, device):
        self.partition_id = partition_id
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.device = device

    def get_parameters(self, config):
        print(f"[Client {self.partition_id}] get_parameters")
        return get_parameters(self.net)

    def fit(self, parameters, config):
        print(f"[Client {self.partition_id}] fit, config: {config}")
        set_parameters(self.net, parameters)
        train(self.net, self.trainloader, epochs=1, device=self.device)
        return get_parameters(self.net), len(self.trainloader), {}

    def evaluate(self, parameters, config):
        print(f"[Client {self.partition_id}] evaluate, config: {config}")
        set_parameters(self.net, parameters)
        loss, accuracy = test(self.net, self.valloader, device=self.device)
        #attribution = calc_attribution(self.net, self.trainloader, device=self.device)
        return float(loss), len(self.valloader), {"accuracy": float(accuracy)}

def generate_client_fn(device, num_partitions, batch_size):
    def client_fn(context: Context) -> Client:
        net = Net().to(device)
        cid = context.node_config["partition-id"]
        trainloader, valloader, _ = load_datasets(int(cid), num_partitions, batch_size)
        return FlowerClient(int(cid), net, trainloader, valloader, device).to_client()
    return client_fn