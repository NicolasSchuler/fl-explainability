import logging
import os
import random
import warnings
from datetime import datetime
from pathlib import Path

import flwr
import numpy as np
import torch
import torch.backends.cudnn as cudnn

from fl_explainer.constants import RESULT_PATH, SEED

# Seeding RGs
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# Set torch precision
torch.set_float32_matmul_precision("high")

# Optimize Convolution Layers
cudnn.benchmark = True

# Deactivate debug APIs
torch.autograd.set_detect_anomaly(False)
torch.autograd.profiler.profile(enabled=False)

# Logging to file
log_prefix = datetime.now().strftime("%d-%m-%Y %H-%M-%S")
log_path = Path(RESULT_PATH / "logs")

# Create log folder if none existent
log_path.mkdir(parents=True, exist_ok=True)


# Set log path
flwr.common.configure(identifier="FL-Experiment", filename=str(log_path / f"{log_prefix}.log"))
logger = logging.getLogger("flwr")
logger.setLevel(logging.INFO)
os.environ["RAY_DEDUP_LOGS"] = "1"

# ignore depreaction warning from shap `np.inexact` or `np.floating`
warnings.filterwarnings("ignore", category=DeprecationWarning)
