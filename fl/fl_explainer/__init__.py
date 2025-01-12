import logging
import os
import random
import warnings

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from fl_explainer.constants import SEED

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


logger = logging.getLogger("flwr")
logger.setLevel(logging.INFO)
os.environ["RAY_DEDUP_LOGS"] = "1"

# ignore depreaction warning from shap `np.inexact` or `np.floating`
warnings.filterwarnings("ignore", category=DeprecationWarning)
