import os
from pathlib import Path

# Constants
EXPERIMENT_NUMBER = 4.15
RESULT_PATH = Path(os.getcwd() + f"/results/experiment-{EXPERIMENT_NUMBER}/")
SEED = 28467
BACKGROUND_SIZE = 50
LR = 0.001
MOMENTUM = 0.9
TEST_SIZE = 0.2
IROF_SEGMENTS_SIZE = 256
LIME_NUM_SAMPLES = 500
