# Constants
import os
from pathlib import Path
import secrets

BASE_PATH = Path(os.getcwd()) / "results"
_seed_env = os.environ.get("FL_SEED")
SEED = int(_seed_env) if _seed_env is not None else secrets.SystemRandom().randint(0, 2**32 - 1)
BACKGROUND_SIZE = 50
LR = 0.001
MOMENTUM = 0.9
TEST_SIZE = 0.2
IROF_SEGMENTS_SIZE = 256
LIME_NUM_SAMPLES = 1000
