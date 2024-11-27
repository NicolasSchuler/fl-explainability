import random
import torch
import numpy as np

from fl_explainer.common import SEED

# Seeding RGs
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# Set torch precision
torch.set_float32_matmul_precision("high")
