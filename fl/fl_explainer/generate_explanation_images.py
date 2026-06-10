import json
import math
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import click
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_model
from scipy.ndimage import gaussian_filter

# ART tries to write its config under "~/.art" during import. Point HOME to the current
# workspace to keep imports functional in restricted environments.
os.environ["HOME"] = str(Path.cwd())

from fl_explainer.common import ExplainerMethods
from fl_explainer.constants import BACKGROUND_SIZE, BASE_PATH
from fl_explainer.models import get_model
from fl_explainer.optimization.optimizer import MetricsOptimizer
from fl_explainer.settings import (
    device as default_device,
    explainer_metrics,
    explainer_metrics_kwargs,
)
from fl_explainer.task import cifar10_classes, load_fds, load_validation_data, pytorch_transforms
from fl_explainer.xai.explainer import Explainer
from fl_explainer.xai.explanation import AttributionExplanation
from fl_explainer.xai.methods import _generate_background_images

BASELINE_METHOD_PRESETS: dict[str, list[ExplainerMethods]] = {
    "default": [
        ExplainerMethods.CAPTUM_DEEPLIFT,
        ExplainerMethods.CAPTUM_INTEGRATED_GRADIENTS,
        ExplainerMethods.CAPTUM_SALIENCY,
        ExplainerMethods.PYTORCH_GRAD_CAM,
        ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS,
        ExplainerMethods.PYTORCH_GRAD_CAM_SCORE,
    ],
    "thesis-metrics-legacy": [
        ExplainerMethods.CAPTUM_DECONVOLUTION,
        ExplainerMethods.CAPTUM_DEEPLIFT,
        ExplainerMethods.CAPTUM_DEEPLIFT_SHAP,
        ExplainerMethods.CAPTUM_GRADIENT_SHAP,
        ExplainerMethods.CAPTUM_GUIDED_BACKPROP,
        ExplainerMethods.CAPTUM_GUIDED_GRADCAM,
        ExplainerMethods.CAPTUM_INPUT_X_GRADIENT,
        ExplainerMethods.CAPTUM_INTEGRATED_GRADIENTS,
        ExplainerMethods.CAPTUM_SALIENCY,
        ExplainerMethods.PYTORCH_GRAD_CAM_PLUS_PLUS,
        ExplainerMethods.PYTORCH_GRAD_CAM_SCORE,
    ],
}


class ListDataset:
    def __init__(self, items: list[dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


@dataclass
class OutputEntry:
    method: str
    sample_position: int
    sample_index: int
    label: int
    path: str
    optimized: bool


@dataclass
class OriginalImageEntry:
    sample_position: int
    sample_index: int
    label: int
    path: str


@dataclass
class HeatmapEntry:
    method: str
    sample_position: int
    sample_index: int
    label: int
    path: str
    optimized: bool


@dataclass(frozen=True)
class RenderConfig:
    overlay_alpha: float
    overlay_cmap: str
    overlay_interpolation: str
    heatmap_cmap: str
    heatmap_interpolation: str
    # Percentile-based clipping for outlier suppression (0-100 scale).
    clip_percentile_low: float = 0.0
    clip_percentile_high: float = 100.0
    # Gaussian smoothing sigma applied to the heatmap (0 = disabled).
    smooth_sigma: float = 0.0
    # Power-law exponent to spread mid-range values (1.0 = linear).
    gamma: float = 1.0
    # Output DPI for overlay figures.
    dpi: int = 150
    # Upscale factor for heatmap-only images (1 = native resolution).
    upscale: int = 1


VISUAL_PROFILES: dict[str, RenderConfig] = {
    "default": RenderConfig(
        overlay_alpha=0.45,
        overlay_cmap="jet",
        overlay_interpolation="nearest",
        heatmap_cmap="jet",
        heatmap_interpolation="nearest",
    ),
    "clarity": RenderConfig(
        overlay_alpha=0.55,
        overlay_cmap="inferno",
        overlay_interpolation="bilinear",
        heatmap_cmap="inferno",
        heatmap_interpolation="bilinear",
        clip_percentile_low=1.0,
        clip_percentile_high=99.0,
        smooth_sigma=0.8,
        gamma=0.6,
        dpi=300,
        upscale=8,
    ),
    "thesis": RenderConfig(
        overlay_alpha=0.50,
        overlay_cmap="RdYlBu_r",
        overlay_interpolation="bilinear",
        heatmap_cmap="RdYlBu_r",
        heatmap_interpolation="bilinear",
        clip_percentile_low=2.0,
        clip_percentile_high=98.0,
        smooth_sigma=0.5,
        gamma=0.5,
        dpi=300,
        upscale=8,
    ),
}


def _parse_method(method: str) -> ExplainerMethods:
    method = method.strip()
    if not method:
        raise ValueError("Empty method string provided")
    try:
        return ExplainerMethods[method]
    except KeyError:
        pass
    try:
        return ExplainerMethods(method)
    except ValueError as e:
        valid = ", ".join([m.name for m in ExplainerMethods])
        raise ValueError(f"Method '{method}' not recognized. Valid names: {valid}") from e


def _resolve_checkpoint_path(run_id: str | None, round_id: int | None, checkpoint_path: Path | None) -> Path:
    if checkpoint_path is not None:
        return checkpoint_path

    if run_id is None:
        raise ValueError("Either --checkpoint-path or --run-id must be provided")

    exp_path = BASE_PATH / f"experiment-{run_id}"
    if round_id is None:
        candidates = list(exp_path.glob("global.round.*.model.safetensors"))
        if not candidates:
            raise FileNotFoundError(f"No global model checkpoints found in {exp_path}")
        return max(candidates, key=_resolve_round_from_checkpoint)
    return exp_path / f"global.round.{round_id}.model.safetensors"


def _resolve_round_from_checkpoint(checkpoint_path: Path) -> int:
    tokens = checkpoint_path.name.split(".")
    if len(tokens) >= 4 and tokens[0] == "global" and tokens[1] == "round":
        return int(tokens[2])
    return -1


def _load_allowed_indices(path: Path) -> list[int]:
    with open(path) as fp:
        payload = json.load(fp)

    raw_indices: Any
    if isinstance(payload, list):
        raw_indices = payload
    elif isinstance(payload, dict):
        for key in ("selected_indices", "easy_indices", "indices", "allowed_indices"):
            if key in payload:
                raw_indices = payload[key]
                break
        else:
            raise ValueError(
                f"{path} is a JSON object but no supported index key was found. "
                "Expected one of: selected_indices, easy_indices, indices, allowed_indices."
            )
    else:
        raise ValueError(f"Unsupported JSON payload in {path}: expected list or object.")

    if not isinstance(raw_indices, list):
        raise ValueError(f"Expected a JSON list of indices in {path}.")

    parsed: list[int] = []
    for value in raw_indices:
        if isinstance(value, bool):
            raise ValueError(f"Invalid index value in {path}: {value!r}")
        if isinstance(value, (int, np.integer)):
            idx = int(value)
        elif isinstance(value, str) and value.strip().isdigit():
            idx = int(value.strip())
        else:
            raise ValueError(f"Invalid index value in {path}: {value!r}")
        if idx < 0:
            raise ValueError(f"Invalid negative index in {path}: {idx}")
        parsed.append(idx)

    deduped = sorted(set(parsed))
    if not deduped:
        raise ValueError(f"No indices found in {path}")
    return deduped


def _build_class_to_indices(dataset, allowed_indices: set[int] | None = None) -> dict[int, list[int]]:
    class_to_indices: dict[int, list[int]] = {k: [] for k in sorted(cifar10_classes.keys())}
    dataset_size = len(dataset)

    if allowed_indices is not None:
        invalid = sorted([idx for idx in allowed_indices if idx >= dataset_size])
        if invalid:
            preview = ", ".join(map(str, invalid[:10]))
            suffix = "..." if len(invalid) > 10 else ""
            raise ValueError(
                f"Found {len(invalid)} out-of-range allowed indices for dataset size {dataset_size}: {preview}{suffix}"
            )

    for idx in range(dataset_size):
        if allowed_indices is not None and idx not in allowed_indices:
            continue
        label = int(dataset[idx]["label"])
        if label in class_to_indices:
            class_to_indices[label].append(idx)
    return class_to_indices


def _sample_stratified_indices(
    dataset, n_samples: int, seed: int, allowed_indices: set[int] | None = None
) -> list[int]:
    class_to_indices = _build_class_to_indices(dataset, allowed_indices=allowed_indices)
    rng = random.Random(seed)
    for indices in class_to_indices.values():
        rng.shuffle(indices)

    available_total = sum(len(v) for v in class_to_indices.values())
    if available_total < n_samples:
        raise ValueError(
            f"Could only sample {available_total} items, but {n_samples} requested "
            "(after applying class/allowlist constraints)."
        )

    selected: list[int] = []
    class_order = list(class_to_indices.keys())
    step = 0
    while len(selected) < n_samples:
        cls = class_order[step % len(class_order)]
        if class_to_indices[cls]:
            selected.append(class_to_indices[cls].pop())
        step += 1

    return selected


def _sample_fixed_per_class_indices(
    dataset, n_per_class: int, seed: int, allowed_indices: set[int] | None = None
) -> list[int]:
    class_to_indices = _build_class_to_indices(dataset, allowed_indices=allowed_indices)
    rng = random.Random(seed)
    for indices in class_to_indices.values():
        rng.shuffle(indices)

    selected: list[int] = []
    for cls in sorted(class_to_indices.keys()):
        available = class_to_indices[cls]
        if len(available) < n_per_class:
            raise ValueError(
                f"Class {cls} has only {len(available)} samples after filtering, "
                f"but --images-per-class={n_per_class} was requested"
            )
        selected.extend(available[:n_per_class])

    rng.shuffle(selected)
    return selected


def _prepare_sample_dataset(dataset, sample_indices: list[int]) -> tuple[ListDataset, torch.Tensor, torch.Tensor]:
    items = [dataset[idx] for idx in sample_indices]
    x_batch = torch.stack([pytorch_transforms(item["img"]) for item in items], dim=0)
    y_batch = torch.tensor([int(item["label"]) for item in items], dtype=torch.long)
    return ListDataset(items), x_batch, y_batch


def _method_kwargs(method: ExplainerMethods) -> dict[str, Any]:
    if method in ExplainerMethods.get_gradcam_methods():
        return {"return_rgb": True}
    return {}


def _seed_explanation_generation(seed: int) -> None:
    os.environ["FL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _required_optimizer_sample_count(metrics_kwargs: dict[Any, dict[str, Any]]) -> int:
    # Metric.score defaults to sample_size=10 and enforces BACKGROUND_SIZE <= len(loader).
    required_by_metrics = 10
    for kwargs in metrics_kwargs.values():
        sample_size = kwargs.get("sample_size")
        if isinstance(sample_size, int):
            required_by_metrics = max(required_by_metrics, sample_size)
    return max(len(cifar10_classes), BACKGROUND_SIZE, required_by_metrics)


def _attribution_to_heatmap(attr: np.ndarray, render: RenderConfig | None = None) -> np.ndarray:
    arr = np.asarray(attr)
    if arr.ndim > 3:
        arr = np.squeeze(arr)
    if arr.ndim == 3:
        if arr.shape[-1] in (1, 3):
            arr = np.mean(np.abs(arr), axis=-1)
        elif arr.shape[0] in (1, 3):
            arr = np.mean(np.abs(arr), axis=0)
        else:
            arr = np.mean(np.abs(arr), axis=0)
    elif arr.ndim == 2:
        arr = np.abs(arr)
    else:
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(f"Unsupported attribution shape: {attr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # Percentile clipping to suppress outlier pixels that dominate min-max range.
    if render is not None and (render.clip_percentile_low > 0 or render.clip_percentile_high < 100):
        lo = np.percentile(arr, render.clip_percentile_low)
        hi = np.percentile(arr, render.clip_percentile_high)
        arr = np.clip(arr, lo, hi)

    # Gaussian smoothing to reduce pixel-level noise (especially for gradient methods).
    if render is not None and render.smooth_sigma > 0:
        arr = gaussian_filter(arr, sigma=render.smooth_sigma)

    # Min-max normalize to [0, 1].
    vmin, vmax = arr.min(), arr.max()
    if vmax - vmin == 0:
        return np.zeros_like(arr)
    arr = (arr - vmin) / (vmax - vmin)

    # Gamma correction to spread mid-range values and reduce visual sparsity.
    if render is not None and render.gamma != 1.0:
        arr = np.power(arr, render.gamma)

    return arr


def _to_image_hwc(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        img = x.detach().cpu().numpy()
    else:
        img = np.asarray(x)
    if img.ndim != 3:
        raise ValueError(f"Unsupported image shape: {img.shape}")
    if img.shape[0] in (1, 3):
        img = np.transpose(img, (1, 2, 0))
    img = np.clip(img * 0.5 + 0.5, 0.0, 1.0)
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    return img


def _load_sr_model(device: torch.device):
    """Load the EDSR super-resolution model (x4) for display-only upscaling."""
    from super_image import EdsrModel

    return EdsrModel.from_pretrained("eugenesiow/edsr-base", scale=4).to(device)


def _super_resolve(
    img_hwc: np.ndarray,
    sr_model: torch.nn.Module,
    device: torch.device,
    target_size: int = 256,
) -> np.ndarray:
    """Apply neural super-resolution to a single HWC [0,1] image and resize to *target_size*."""
    from super_image import ImageLoader

    pil_img = Image.fromarray((img_hwc * 255).astype(np.uint8))
    inputs = ImageLoader.load_image(pil_img).to(device)
    with torch.no_grad():
        sr_out = sr_model(inputs)
    sr_arr = np.asarray(ImageLoader._process_image_to_save(sr_out), dtype=np.float64)
    if sr_arr.max() > 1.0:
        sr_arr = sr_arr / 255.0
    sr_pil = Image.fromarray(np.clip(sr_arr * 255, 0, 255).astype(np.uint8))
    if sr_pil.size != (target_size, target_size):
        sr_pil = sr_pil.resize((target_size, target_size), Image.Resampling.LANCZOS)
    return np.asarray(sr_pil).astype(np.float64) / 255.0


def _upscale_heatmap(heatmap: np.ndarray, target_size: int) -> np.ndarray:
    """Upscale a 2D [0,1] heatmap to *target_size* with bilinear interpolation."""
    pil_img = Image.fromarray((heatmap * 255).astype(np.uint8), mode="L")
    pil_img = pil_img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    return np.asarray(pil_img).astype(np.float64) / 255.0


def _save_overlay(
    img: np.ndarray | torch.Tensor,
    attr: np.ndarray,
    out_path: Path,
    render: RenderConfig,
    sr_img: np.ndarray | None = None,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap = _attribution_to_heatmap(attr, render=render)
    if sr_img is not None:
        display_img = sr_img
        heatmap = _upscale_heatmap(heatmap, sr_img.shape[0])
    else:
        display_img = _to_image_hwc(img)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=render.dpi)
    ax.imshow(display_img, interpolation=render.overlay_interpolation)
    ax.imshow(
        heatmap,
        cmap=render.overlay_cmap,
        alpha=render.overlay_alpha,
        interpolation=render.overlay_interpolation,
    )
    ax.axis("off")
    fig.tight_layout(pad=0.0)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)


def _save_original_image(img: np.ndarray | torch.Tensor, out_path: Path, sr_img: np.ndarray | None = None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    display_img = sr_img if sr_img is not None else _to_image_hwc(img)
    plt.imsave(out_path, display_img)


def _save_heatmap_only(attr: np.ndarray, out_path: Path, render: RenderConfig):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap = _attribution_to_heatmap(attr, render=render)
    if render.upscale > 1:
        cmap = plt.get_cmap(render.heatmap_cmap)
        rgba = (cmap(heatmap) * 255).astype(np.uint8)
        pil_img = Image.fromarray(rgba)
        new_size = (pil_img.width * render.upscale, pil_img.height * render.upscale)
        pil_img = pil_img.resize(new_size, Image.Resampling.BILINEAR)
        pil_img.save(out_path)
    else:
        plt.imsave(out_path, heatmap, cmap=render.heatmap_cmap)


def _save_metadata(path: Path, data: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fp:
        json.dump(data, fp, indent=2, sort_keys=True)


@click.command()
@click.option("--run-id", type=str, required=False, help="Experiment run id, used for default checkpoint resolution")
@click.option("--round", "round_id", type=int, required=False, help="Global round to use for checkpoint selection")
@click.option("--checkpoint-path", type=click.Path(path_type=Path, exists=True), required=False)
@click.option(
    "--baseline-method",
    "baseline_methods_raw",
    type=str,
    multiple=True,
    help="Baseline explainer method names/values (repeat option). Defaults to common subset.",
)
@click.option(
    "--baseline-preset",
    type=click.Choice(sorted(BASELINE_METHOD_PRESETS.keys())),
    default="default",
    show_default=True,
    help="Named baseline method configuration used when --baseline-method is not provided.",
)
@click.option("--images-ours", type=int, default=20, show_default=True)
@click.option("--images-baseline-total", type=int, default=20, show_default=True)
@click.option("--images-per-method", type=int, default=None)
@click.option(
    "--images-per-class",
    type=click.IntRange(min=1),
    default=None,
    help="If set, sample exactly this many candidate images per class before output selection.",
)
@click.option("--num-clients", type=int, default=10, show_default=True)
@click.option(
    "--partitioner",
    type=click.Choice(["IID", "Dirichlet", "Natural", "Exponential", "Square", "Shard", "Linear", "Pathological"]),
    default="IID",
    show_default=True,
)
@click.option("--alpha", type=float, default=0.1, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--output-dir", type=click.Path(path_type=Path), required=False)
@click.option(
    "--allowed-indices-json",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=False,
    help="Optional JSON allowlist of CIFAR-10 test indices to sample from.",
)
@click.option(
    "--save-original-images/--no-save-original-images",
    default=True,
    show_default=True,
    help="Save selected original CIFAR-10 images in addition to overlays.",
)
@click.option(
    "--visual-profile",
    type=click.Choice(sorted(VISUAL_PROFILES.keys())),
    default="thesis",
    show_default=True,
    help="Rendering profile for explanation overlays.",
)
@click.option(
    "--save-heatmap-only/--no-save-heatmap-only",
    default=False,
    show_default=True,
    help="Save heatmap-only images for selected outputs.",
)
@click.option(
    "--evaluate-aggregate/--no-evaluate-aggregate",
    default=True,
    show_default=True,
    help="Run or skip post-optimization aggregate explanation evaluation.",
)
@click.option(
    "--super-resolution/--no-super-resolution",
    default=False,
    show_default=True,
    help="Apply EDSR neural super-resolution to base images for display (requires super-image package).",
)
def main(
    run_id: str | None,
    round_id: int | None,
    checkpoint_path: Path | None,
    baseline_methods_raw: tuple[str, ...],
    baseline_preset: str,
    images_ours: int,
    images_baseline_total: int,
    images_per_method: int | None,
    images_per_class: int | None,
    num_clients: int,
    partitioner: str,
    alpha: float,
    seed: int,
    output_dir: Path | None,
    allowed_indices_json: Path | None,
    save_original_images: bool,
    visual_profile: str,
    save_heatmap_only: bool,
    evaluate_aggregate: bool,
    super_resolution: bool,
):
    _seed_explanation_generation(seed)
    rng = random.Random(seed)
    render = VISUAL_PROFILES[visual_profile]

    checkpoint = _resolve_checkpoint_path(run_id, round_id, checkpoint_path)
    used_round = round_id if round_id is not None else _resolve_round_from_checkpoint(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if baseline_methods_raw:
        baseline_methods = [_parse_method(m) for m in baseline_methods_raw]
    else:
        baseline_methods = list(BASELINE_METHOD_PRESETS[baseline_preset])

    min_required_sample_count = max(
        images_ours,
        images_per_method or 0,
        math.ceil(images_baseline_total / max(1, len(baseline_methods))),
    )
    min_required_sample_count = max(min_required_sample_count, 1)
    if images_per_class is not None:
        required_sample_count = images_per_class * len(cifar10_classes)
        if required_sample_count < min_required_sample_count:
            raise ValueError(
                "--images-per-class is too small for requested output counts: "
                f"need at least {min_required_sample_count} sampled images, got {required_sample_count}. "
                "Increase --images-per-class or reduce --images-ours/--images-baseline-total/--images-per-method."
            )
    else:
        required_sample_count = min_required_sample_count

    fds = load_fds(num_clients, partitioner_str=partitioner, alpha=alpha)
    validation_ds = load_validation_data(fds)
    allowed_indices_list: list[int] | None = None
    allowed_indices: set[int] | None = None
    if allowed_indices_json is not None:
        allowed_indices_list = _load_allowed_indices(allowed_indices_json)
        allowed_indices = set(allowed_indices_list)

    optimizer_required_sample_count = _required_optimizer_sample_count(explainer_metrics_kwargs)
    if len(validation_ds) < optimizer_required_sample_count:
        raise ValueError(
            "Validation dataset is too small for optimization metric sampling: "
            f"required at least {optimizer_required_sample_count}, got {len(validation_ds)}."
        )

    if images_per_class is not None:
        sample_indices = _sample_fixed_per_class_indices(
            validation_ds, images_per_class, seed=seed, allowed_indices=allowed_indices
        )
    else:
        sample_indices = _sample_stratified_indices(
            validation_ds, required_sample_count, seed=seed, allowed_indices=allowed_indices
        )
    _, x_batch_cpu, y_batch_cpu = _prepare_sample_dataset(validation_ds, sample_indices)
    opt_sample_indices = _sample_stratified_indices(validation_ds, optimizer_required_sample_count, seed=seed + 1)
    opt_sampled_ds, _, _ = _prepare_sample_dataset(validation_ds, opt_sample_indices)

    device = default_device
    net = get_model()
    load_model(net, checkpoint)
    net.to(device)
    net.eval()

    x_batch = x_batch_cpu.to(device)
    y_batch = y_batch_cpu.to(device)
    bg_img, bg_label = _generate_background_images(validation_ds, device)

    # Pre-compute super-resolved images for display (keyed by position in the batch).
    sr_images: dict[int, np.ndarray] = {}
    if super_resolution:
        click.echo("Loading EDSR super-resolution model...")
        sr_model = _load_sr_model(device)
        n_sr = len(sample_indices)
        click.echo(f"Super-resolving {n_sr} images...")
        for pos in range(n_sr):
            sr_images[pos] = _super_resolve(_to_image_hwc(x_batch_cpu[pos]), sr_model, device)
            if (pos + 1) % 100 == 0 or pos + 1 == n_sr:
                click.echo(f"  SR progress: {pos + 1}/{n_sr}")
        # Free SR model memory.
        del sr_model
        torch.cuda.empty_cache()

    explainers = [Explainer.create_explainer(method, _method_kwargs(method)) for method in baseline_methods]
    optimizer = MetricsOptimizer(
        net=net,
        explainers=explainers,
        metrics=explainer_metrics,
        metrics_kwargs=explainer_metrics_kwargs,
        num_classes=len(cifar10_classes),
        device=device,
        seed=seed,
    )
    weights = optimizer.optimize(loader=opt_sampled_ds, server_round=used_round, evaluate_aggregate=evaluate_aggregate)

    optimized_explainer = Explainer.create_explainer(
        ExplainerMethods.CUSTOM_AGGREGATE, {"weights": weights, "explainers": explainers}
    )
    optimized_explanation = optimized_explainer.explain_with_input(
        net=net,
        device=device,
        x_batch=x_batch,
        y_batch=y_batch,
        x_background=bg_img,
        y_background=bg_label,
        timeit=False,
    )
    assert isinstance(optimized_explanation, AttributionExplanation)

    baseline_explanations = {}
    for method, explainer in zip(baseline_methods, explainers):
        explanation = explainer.explain_with_input(
            net=net,
            device=device,
            x_batch=x_batch,
            y_batch=y_batch,
            x_background=bg_img,
            y_background=bg_label,
            timeit=False,
        )
        assert isinstance(explanation, AttributionExplanation)
        baseline_explanations[method] = explanation

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if output_dir is None:
        if run_id is not None:
            output_root = BASE_PATH / f"experiment-{run_id}" / "explanations" / f"round-{used_round}" / stamp
        else:
            output_root = checkpoint.parent / "explanations" / f"round-{used_round}" / stamp
    else:
        output_root = output_dir / stamp

    output_entries: list[OutputEntry] = []
    original_entries: list[OriginalImageEntry] = []
    heatmap_entries: list[HeatmapEntry] = []

    sample_positions = list(range(len(sample_indices)))
    shared_selection: list[int] | None = None
    if images_per_method is not None:
        if images_ours != images_per_method:
            raise ValueError(
                "For comparable outputs, --images-ours must equal --images-per-method when --images-per-method is used."
            )
        shared_selection = rng.sample(sample_positions, min(images_ours, len(sample_positions)))

    ours_selection = shared_selection if shared_selection is not None else rng.sample(
        sample_positions, min(images_ours, len(sample_positions))
    )

    if images_per_method is not None:
        selected_positions = shared_selection if shared_selection is not None else rng.sample(
            sample_positions, min(images_per_method, len(sample_positions))
        )
        baseline_pairs = [(method, pos) for method in baseline_methods for pos in selected_positions]
    else:
        all_pairs = [(method, pos) for method in baseline_methods for pos in sample_positions]
        baseline_pairs = rng.sample(all_pairs, min(images_baseline_total, len(all_pairs)))

    if save_original_images:
        selected_original_positions = sorted(set(ours_selection) | {pos for _, pos in baseline_pairs})
        for pos in selected_original_positions:
            out_path = output_root / "original" / f"sample-{sample_indices[pos]}-label-{int(y_batch_cpu[pos])}.png"
            _save_original_image(x_batch_cpu[pos], out_path, sr_img=sr_images.get(pos))
            original_entries.append(
                OriginalImageEntry(
                    sample_position=pos,
                    sample_index=sample_indices[pos],
                    label=int(y_batch_cpu[pos]),
                    path=str(out_path),
                )
            )

    for pos in ours_selection:
        out_path = output_root / "optimized" / f"sample-{sample_indices[pos]}-label-{int(y_batch_cpu[pos])}.png"
        _save_overlay(
            x_batch_cpu[pos],
            optimized_explanation.attribution[pos],
            out_path,
            render=render,
            sr_img=sr_images.get(pos),
        )
        output_entries.append(
            OutputEntry(
                method=str(ExplainerMethods.CUSTOM_AGGREGATE),
                sample_position=pos,
                sample_index=sample_indices[pos],
                label=int(y_batch_cpu[pos]),
                path=str(out_path),
                optimized=True,
            )
        )
        if save_heatmap_only:
            heatmap_path = output_root / "heatmap" / "optimized" / f"sample-{sample_indices[pos]}.png"
            _save_heatmap_only(optimized_explanation.attribution[pos], heatmap_path, render=render)
            heatmap_entries.append(
                HeatmapEntry(
                    method=str(ExplainerMethods.CUSTOM_AGGREGATE),
                    sample_position=pos,
                    sample_index=sample_indices[pos],
                    label=int(y_batch_cpu[pos]),
                    path=str(heatmap_path),
                    optimized=True,
                )
            )

    for method, pos in baseline_pairs:
        out_path = output_root / "baseline" / str(method) / f"sample-{sample_indices[pos]}.png"
        _save_overlay(
            x_batch_cpu[pos],
            baseline_explanations[method].attribution[pos],
            out_path,
            render=render,
            sr_img=sr_images.get(pos),
        )
        output_entries.append(
            OutputEntry(
                method=str(method),
                sample_position=pos,
                sample_index=sample_indices[pos],
                label=int(y_batch_cpu[pos]),
                path=str(out_path),
                optimized=False,
            )
        )
        if save_heatmap_only:
            heatmap_path = output_root / "heatmap" / str(method) / f"sample-{sample_indices[pos]}.png"
            _save_heatmap_only(baseline_explanations[method].attribution[pos], heatmap_path, render=render)
            heatmap_entries.append(
                HeatmapEntry(
                    method=str(method),
                    sample_position=pos,
                    sample_index=sample_indices[pos],
                    label=int(y_batch_cpu[pos]),
                    path=str(heatmap_path),
                    optimized=False,
                )
            )

    metadata = {
        "run_id": run_id,
        "round": used_round,
        "checkpoint": str(checkpoint),
        "seed": seed,
        "num_clients": num_clients,
        "partitioner": partitioner,
        "alpha": alpha,
        "images_ours": images_ours,
        "images_baseline_total": images_baseline_total,
        "images_per_method": images_per_method,
        "images_per_class": images_per_class,
        "baseline_preset": baseline_preset if not baseline_methods_raw else None,
        "save_original_images": save_original_images,
        "visual_profile": visual_profile,
        "render": asdict(render),
        "save_heatmap_only": save_heatmap_only,
        "super_resolution": super_resolution,
        "shared_image_subset": shared_selection is not None,
        "allowed_indices_json": str(allowed_indices_json) if allowed_indices_json is not None else None,
        "allowed_indices_count": len(allowed_indices_list) if allowed_indices_list is not None else None,
        "baseline_methods": [str(m) for m in baseline_methods],
        "sample_indices": sample_indices,
        "optimization_required_sample_count": optimizer_required_sample_count,
        "optimization_sample_count": len(opt_sample_indices),
        "optimization_sample_indices": opt_sample_indices,
        "weights": {str(k): list(map(float, np.asarray(v).flatten())) for k, v in weights.items()},
        "evaluate_aggregate": evaluate_aggregate,
        "original_outputs": [asdict(e) for e in original_entries],
        "heatmap_outputs": [asdict(e) for e in heatmap_entries],
        "outputs": [asdict(e) for e in output_entries],
    }
    _save_metadata(output_root / "metadata" / "manifest.json", metadata)
    click.echo(f"Generated explanation images in: {output_root}")


if __name__ == "__main__":
    main()
