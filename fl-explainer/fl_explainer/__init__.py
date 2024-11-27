import random
import torch
import numpy as np
import torch.backends.cudnn as cudnn
from fl_explainer.common import SEED

# Seeding RGs
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# Set torch precision
torch.set_float32_matmul_precision("high")
# Optimize Convolution Layers
cudnn.benchmark = True
