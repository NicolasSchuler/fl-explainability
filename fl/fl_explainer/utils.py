import gc
import random
import time
from logging import DEBUG, INFO
from pathlib import Path

import numpy as np
import torch
from captum.metrics import infidelity_perturb_func_decorator
from flwr.common import log

from fl_explainer.exceptions import NotSupported
from safetensors.torch import save_model as sm


# Wrapper functions
def timeit(func):
    """Measures function execution time and logs as DEBUG

    Args:
        func (Callable): Function to wrap

    Returns:
        Wrapped function
    """

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        elapsed = end - start
        log(DEBUG, f"Function: {func.__name__}, time: {elapsed:.6f} seconds")
        return result

    # Ensure Documentation gets forwarded
    wrapper.__doc__ = func.__doc__
    return wrapper


def gpu_stats(device):
    def decorator(func):
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            max_mem_gb = torch.cuda.max_memory_allocated(device) * 1e-9
            torch.cuda.reset_peak_memory_stats(device)
            log(INFO, f"Maximum GPU Memory Usage: {max_mem_gb:.3f}")
            return result

        return wrapper

    return decorator


@staticmethod
def cleanup():
    """Calls garbage collector and frees cuda cache"""
    torch.cuda.empty_cache()
    gc.collect()


@staticmethod
def save_model(net: torch.nn.Module, filepath: Path):
    """Saves PyTorch model `net` to `filepath`"""
    sm(net, filepath)


@staticmethod
def perturb_fn_random_noise(inputs: torch.Tensor, perturb_radius, device: torch.device):
    """Perturbates inputs by adding random noise to it"""
    noise = torch.as_tensor(np.random.normal(0, perturb_radius, inputs.shape), device=device).float()
    return noise, (inputs.to(device) - noise)


@staticmethod
@infidelity_perturb_func_decorator(False)
def perturb_fn_custom_filter(inputs: torch.Tensor):
    """Perturbates `inputs` by doing an elastic transformation, followed by a gau_blur and lastly a color jittering

    Args:
        inputs: Input Tensor to perturbate

    Returns:
        Perturbated `inputs` Tensor
    """
    from torchvision.transforms import v2

    elastic_transformer = v2.ElasticTransform(alpha=33)
    gaus_blur = v2.GaussianBlur(kernel_size=(3, 3), sigma=0.003)
    color_jitter = v2.ColorJitter(brightness=0.6, hue=0.5)
    inputs_c = inputs.clone()

    return color_jitter(gaus_blur(elastic_transformer(inputs_c)))


@staticmethod
@infidelity_perturb_func_decorator(False)
def perturb_fn_squares(inputs: torch.Tensor):
    """Perturbates square patches of `inputs` of size 9 by setting it to 0

    Args:
        inputs: Input Tensor to perturbate

    Returns:
        Perturbated `inputs` Tensor

    Raises:
        NotSupported: If `inputs` Tensor format is not supported format (see code)
    """
    return _perturb_fn_squares(inputs)


def _perturb_fn_squares(inputs: torch.Tensor):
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

    mask = torch.ones(c, w, h, device=device)
    for i in range(start_x, end_x + 1):
        for j in range(start_y, end_y + 1):
            for c in range(c):
                mask[c][i % w][j % h] = base
    return inputs * mask


@staticmethod
def module2traced(module: torch.nn.Module, inputs: torch.Tensor):
    """Traces the function activation of `inputs` through the given PyTorch `module`"""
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


@staticmethod
def ceil_and_floor(x, floor_limit, ceil_limit):
    x[np.ceil(x) - x <= ceil_limit] = np.ceil(x[np.ceil(x) - x <= ceil_limit])
    x[x - np.floor(x) <= floor_limit] = np.floor(x[x - np.floor(x) <= floor_limit])
    return x


@staticmethod
def normalize(x, method="min-max"):
    match method:
        case "min-max":
            return (x - np.min(x)) / (np.max(x) - np.min(x))
        case "std":
            return (x - np.mean(x)) / np.std(x)
        case "none":
            return x
        case _:
            raise ValueError("Not implemented normalize method")
