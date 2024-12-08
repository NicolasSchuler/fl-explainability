import gc
import time
from logging import INFO
from pathlib import Path

import numpy as np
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


@staticmethod
def perturb_fn_random_noise(inputs, device):
    noise = torch.tensor(np.random.normal(0, 0.003, inputs.shape)).float().to(device)
    return noise, inputs - noise


@staticmethod
def module2traced(module, inputs):
    handles, modules = [], []

    def trace(module, inputs, outputs):
        modules.append(module)

    def traverse(module):
        for m in module.children():
            traverse(m)  # recursion is love
        is_leaf = len(list(module.children())) == 0
        if is_leaf:
            handles.append(module.register_forward_hook(trace))

    traverse(module)

    _ = module(inputs)

    [h.remove() for h in handles]

    return modules
