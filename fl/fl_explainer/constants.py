# Constants
import os
from pathlib import Path
import secrets

BASE_PATH = Path(os.getcwd()) / "results"
SEED = secrets.SystemRandom().randint(0, 2**32 - 1)
BACKGROUND_SIZE = 50
LR = 0.001
MOMENTUM = 0.9
TEST_SIZE = 0.2
IROF_SEGMENTS_SIZE = 256
LIME_NUM_SAMPLES = 1000
