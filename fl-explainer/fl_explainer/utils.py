import gc
import time
from logging import INFO
from pathlib import Path

import torch
from flwr.common import log


# Wrapper functions
def timeit(func):
    """Measures function execution time and logs as INFO."""

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        elapsed = end - start
        log(INFO, f"Time taken: {elapsed:.6f} seconds")
        return result

    return wrapper


@staticmethod
def cleanup():
    """Calls garbage collector and frees cuda cache"""
    gc.collect()
    torch.cuda.empty_cache()


@staticmethod
def save_model(net, filepath: Path):
    torch.save(net.state_dict(), filepath)
