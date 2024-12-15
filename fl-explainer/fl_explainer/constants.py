import os
from pathlib import Path

# Constants
SEED = 28467
BACKGROUND_SIZE = 50
EXPERIMENT_NUMBER = 0
RESULT_PATH = Path(os.getcwd() + f"/results/experiment-{EXPERIMENT_NUMBER}/")
LR = 0.001
MOMENTUM = 0.9
TEST_SIZE = 0.2
IROF_SEGMENTS_SIZE = 256
