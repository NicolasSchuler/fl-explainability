import gc
import random
import time
from logging import DEBUG
from pathlib import Path

import numpy as np
import torch
from captum.metrics import infidelity_perturb_func_decorator
from flwr.common import log

from fl_explainer.exceptions import NotSupported


# Wrapper functions
def timeit(func):
    """Measures function execution time and logs as INFO."""

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        elapsed = end - start
        log(DEBUG, f"Function: {func.__name__}, time: {elapsed:.6f} seconds")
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
def perturb_fn_random_noise(inputs: torch.Tensor, device):
    log(DEBUG, f"Perturb Inputs: {inputs.shape}")
    noise = torch.tensor(np.random.normal(0, 0.003, inputs.shape)).float().to(device)
    return noise, (inputs - noise)


@staticmethod
@infidelity_perturb_func_decorator(False)
def perturb_fn_custom_filter(inputs: torch.Tensor):
    from torchvision.transforms import v2

    elastic_transformer = v2.ElasticTransform(alpha=33)
    gaus_blur = v2.GaussianBlur(kernel_size=(3, 3), sigma=0.003)
    color_jitter = v2.ColorJitter(brightness=0.6, hue=0.5)
    inputs_c = inputs.clone()

    return color_jitter(gaus_blur(elastic_transformer(inputs_c)))


@staticmethod
@infidelity_perturb_func_decorator(False)
def perturb_fn_squares(inputs: torch.Tensor):
    device = inputs.get_device()
    c, w, h = None, None, None
    if inputs.ndim == 3:
        c, w, h = inputs.shape
    elif inputs.ndim == 4:
        _, c, w, h = inputs.shape
    else:
        raise NotSupported(f"Perturbation Input format {inputs.shape} not supported")
    base = 0
    patch_size = 9
    x = random.randrange(w)
    y = random.randrange(h)

    half = patch_size // 2
    start_x = x - half
    end_x = x + half + 1
    start_y = y - half
    end_y = y + half + 1

    mask = torch.ones(c, w, h).to(device)
    for i in range(start_x, end_x + 1):
        for j in range(start_y, end_y + 1):
            for c in range(c):
                mask[c][i % w][j % h] = base
    return inputs @ mask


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
