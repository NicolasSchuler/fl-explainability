import yaml
import os
import flwr
import random
import torch
import numpy as np
from datetime import datetime
from fl_evaluation.constants import ErrorCodes

# TODO: Own config not used for now
# Own config values if necessary
config = {}

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)

# Set name for logging
logname = datetime.now().strftime("%d-%m-%Y %H-%M-%S")
flwr.common.configure(identifier="myExperiment", filename=f"logs/log-{logname}.txt")

try:
    with open(os.getcwd() + "/config.yaml", "r") as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(f"Error while reading config.yaml. Could not parse correctly: {exc}")
            exit(ErrorCodes.CONFIG_PARSE_ERROR)

except FileNotFoundError:
    print("Error config.yaml file not found ")
    exit(ErrorCodes.FILE_NOT_FOUND)

