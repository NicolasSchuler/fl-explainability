from os.path import exists, isdir
import random
import torch
import numpy as np
import torch.backends.cudnn as cudnn
from fl_explainer.common import SEED, RESULT_PATH
import flwr
from datetime import datetime
from pathlib import Path

# Seeding RGs
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# Set torch precision
torch.set_float32_matmul_precision("high")

# Optimize Convolution Layers
cudnn.benchmark = True

# Logging to file
log_prefix = datetime.now().strftime("%d-%m-%Y %H-%M-%S")
log_path = Path(RESULT_PATH + "logs")

# Create log folder if none existent
log_path.mkdir(parents=True, exist_ok=True)


# Set log path
flwr.common.configure(
    identifier="FL-Experiment", filename=log_path / f"{log_prefix}.log"
)
