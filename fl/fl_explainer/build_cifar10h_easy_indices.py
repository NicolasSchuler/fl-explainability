import json
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd

from fl_explainer.constants import BASE_PATH
from fl_explainer.task import cifar10_classes

INDEX_COLUMN_CANDIDATES = (
    "cifar10_test_set_idx",
    "cifar10_test_test_idx",
    "cifar10_test_idx",
    "test_idx",
    "image_index",
    "index",
    "idx",
)
CHOSEN_LABEL_COLUMN_CANDIDATES = (
    "chosen_label",
    "chosen_category",
    "chosen_class",
    "human_label",
    "label",
)
TRUE_LABEL_COLUMN_CANDIDATES = (
    "true_label",
    "true_category",
    "cifar10_test_label",
    "ground_truth_label",
    "ground_truth",
)

_CLASS_NAME_TO_ID = {name.lower().replace("_", "").replace("-", "").replace(" ", ""): idx for idx, name in cifar10_classes.items()}
_CLASS_NAME_TO_ID["car"] = 1
_CLASS_NAME_TO_ID["automobile"] = 1
_CLASS_NAME_TO_ID["plane"] = 0


def _resolve_column_name(
    df: pd.DataFrame,
    explicit_name: str | None,
    candidates: tuple[str, ...],
    description: str,
    required: bool,
) -> str | None:
    if explicit_name is not None:
        if explicit_name not in df.columns:
            raise ValueError(f"{description} column '{explicit_name}' not found in file")
        return explicit_name

    lower_map = {str(col).lower(): str(col) for col in df.columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    if required:
        available = ", ".join(map(str, df.columns))
        raise ValueError(f"Could not infer {description} column. Available columns: {available}")
    return None


def _parse_index(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("Boolean index values are not supported")
    if isinstance(value, (int, np.integer)):
        idx = int(value)
    elif isinstance(value, float) and value.is_integer():
        idx = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        idx = int(value.strip())
    else:
        raise ValueError(f"Unsupported index value: {value!r}")
    return idx


def _parse_label(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("Boolean label values are not supported")
    if isinstance(value, (int, np.integer)):
        label = int(value)
    elif isinstance(value, float) and value.is_integer():
        label = int(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            label = int(stripped)
        else:
            token = stripped.lower().replace("_", "").replace("-", "").replace(" ", "")
            if token not in _CLASS_NAME_TO_ID:
                raise ValueError(f"Unsupported class label: {value!r}")
            label = _CLASS_NAME_TO_ID[token]
    else:
        raise ValueError(f"Unsupported label value: {value!r}")
    if label not in cifar10_classes:
        raise ValueError(f"Label must be in [0, 9], got {label}")
    return label


def _load_annotations(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        return pd.read_csv(path)


def _build_scores(
    df: pd.DataFrame,
    *,
    index_col: str,
    chosen_label_col: str,
    true_label_col: str | None,
) -> pd.DataFrame:
    selected_cols = [index_col, chosen_label_col]
    if true_label_col is not None:
        selected_cols.append(true_label_col)
    if "is_attn_check" in df.columns:
        selected_cols.append("is_attn_check")
    compact = df[selected_cols].dropna(axis=0, how="any").copy()
    compact["index"] = compact[index_col].map(_parse_index)
    compact = compact[compact["index"] >= 0].copy()
    if "is_attn_check" in compact.columns:
        attn = pd.to_numeric(compact["is_attn_check"], errors="coerce").fillna(0).astype(int)
        compact = compact[attn == 0].copy()
    compact["chosen_label"] = compact[chosen_label_col].map(_parse_label)
    if true_label_col is not None:
        compact["true_label"] = compact[true_label_col].map(_parse_label)

    records: list[dict[str, Any]] = []
    num_classes = len(cifar10_classes)
    entropy_norm = np.log(num_classes)
    grouped = compact.groupby("index", sort=True)
    for image_idx, group in grouped:
        chosen_values = group["chosen_label"].to_numpy(dtype=int)
        counts = np.bincount(chosen_values, minlength=num_classes)
        total = int(counts.sum())
        if total <= 0:
            continue
        probs = counts.astype(float) / total
        nz_probs = probs[probs > 0.0]
        entropy = float(-(nz_probs * np.log(nz_probs)).sum())
        normalized_entropy = float(entropy / entropy_norm)

        top_label = int(np.argmax(counts))
        sorted_counts = np.sort(counts)[::-1]
        top_count = int(sorted_counts[0])
        second_count = int(sorted_counts[1]) if len(sorted_counts) > 1 else 0
        top_agreement = float(top_count / total)
        margin = float((top_count - second_count) / total)

        if true_label_col is not None:
            true_values = group["true_label"].to_numpy(dtype=int)
            true_counts = np.bincount(true_values, minlength=num_classes)
            true_label = int(np.argmax(true_counts))
            true_agreement = float((chosen_values == true_label).mean())
            agreement_primary = true_agreement
        else:
            true_label = top_label
            true_agreement = top_agreement
            agreement_primary = top_agreement

        ease_score = agreement_primary - normalized_entropy + 0.25 * margin
        records.append(
            {
                "index": int(image_idx),
                "true_label": true_label,
                "top_label": top_label,
                "num_annotations": total,
                "top_agreement": top_agreement,
                "true_agreement": true_agreement,
                "agreement_primary": agreement_primary,
                "margin": margin,
                "entropy": entropy,
                "normalized_entropy": normalized_entropy,
                "ease_score": ease_score,
            }
        )

    if not records:
        raise ValueError("No valid annotation records were parsed after cleaning input columns.")
    return pd.DataFrame.from_records(records)


def _select_easy_examples(
    scores: pd.DataFrame,
    *,
    min_agreement: float,
    max_normalized_entropy: float,
    min_margin: float,
    top_k: int | None,
    top_k_per_class: int | None,
    strict_per_class: bool,
) -> pd.DataFrame:
    filtered = scores[
        (scores["agreement_primary"] >= min_agreement)
        & (scores["normalized_entropy"] <= max_normalized_entropy)
        & (scores["margin"] >= min_margin)
    ].copy()
    ordered = filtered.sort_values(
        by=["agreement_primary", "normalized_entropy", "margin", "index"],
        ascending=[False, True, False, True],
        kind="mergesort",
    )

    if top_k_per_class is not None:
        chunks = []
        for class_id in sorted(cifar10_classes.keys()):
            per_class = ordered[ordered["true_label"] == class_id]
            if strict_per_class and len(per_class) < top_k_per_class:
                raise ValueError(
                    f"Class {class_id} has only {len(per_class)} matches, but --top-k-per-class={top_k_per_class} "
                    "was requested under --strict-per-class."
                )
            chunks.append(per_class.head(top_k_per_class))
        ordered = pd.concat(chunks, ignore_index=True) if chunks else ordered.iloc[0:0]
        ordered = ordered.sort_values(
            by=["agreement_primary", "normalized_entropy", "margin", "index"],
            ascending=[False, True, False, True],
            kind="mergesort",
        )

    if top_k is not None:
        ordered = ordered.head(top_k)

    return ordered


def _build_per_class_index_lists(df: pd.DataFrame) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for class_id in sorted(cifar10_classes.keys()):
        class_indices = [int(v) for v in df[df["true_label"] == class_id]["index"].tolist()]
        out[str(class_id)] = class_indices
    return out


@click.command()
@click.option(
    "--annotations-path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Path to CIFAR-10H annotations CSV/TSV file.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=BASE_PATH / "cifar10h-easy-indices",
    show_default=True,
    help="Directory for generated easy-index artifacts.",
)
@click.option("--index-column", type=str, default=None, help="Optional override for index column name.")
@click.option("--chosen-label-column", type=str, default=None, help="Optional override for chosen label column name.")
@click.option(
    "--true-label-column",
    type=str,
    default=None,
    help="Optional override for true label column name. If missing, top-vote label is used as class key.",
)
@click.option("--min-agreement", type=click.FloatRange(min=0.0, max=1.0), default=0.85, show_default=True)
@click.option("--max-normalized-entropy", type=click.FloatRange(min=0.0, max=1.0), default=0.35, show_default=True)
@click.option("--min-margin", type=click.FloatRange(min=0.0, max=1.0), default=0.35, show_default=True)
@click.option("--top-k", type=click.IntRange(min=1), default=None, help="Keep only top-k globally after filtering.")
@click.option(
    "--top-k-per-class",
    type=click.IntRange(min=1),
    default=None,
    help="Keep up to top-k examples per class after filtering.",
)
@click.option(
    "--strict-per-class/--allow-partial-per-class",
    default=False,
    show_default=True,
    help="Fail if any class cannot satisfy --top-k-per-class.",
)
def main(
    annotations_path: Path,
    output_dir: Path,
    index_column: str | None,
    chosen_label_column: str | None,
    true_label_column: str | None,
    min_agreement: float,
    max_normalized_entropy: float,
    min_margin: float,
    top_k: int | None,
    top_k_per_class: int | None,
    strict_per_class: bool,
):
    if top_k is None and top_k_per_class is None:
        click.echo("No top-k constraint specified; all filtered examples will be emitted.", err=True)

    raw = _load_annotations(annotations_path)
    index_col = _resolve_column_name(raw, index_column, INDEX_COLUMN_CANDIDATES, "index", required=True)
    chosen_col = _resolve_column_name(
        raw, chosen_label_column, CHOSEN_LABEL_COLUMN_CANDIDATES, "chosen-label", required=True
    )
    true_col = _resolve_column_name(raw, true_label_column, TRUE_LABEL_COLUMN_CANDIDATES, "true-label", required=False)

    scores = _build_scores(raw, index_col=index_col, chosen_label_col=chosen_col, true_label_col=true_col)
    selected = _select_easy_examples(
        scores,
        min_agreement=min_agreement,
        max_normalized_entropy=max_normalized_entropy,
        min_margin=min_margin,
        top_k=top_k,
        top_k_per_class=top_k_per_class,
        strict_per_class=strict_per_class,
    )
    if selected.empty:
        raise ValueError("No easy indices selected. Relax thresholds and/or top-k constraints.")

    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "scores.csv"
    selected_path = output_dir / "selected_easy_scores.csv"
    json_path = output_dir / "easy_indices.json"
    scores.to_csv(scores_path, index=False)
    selected.to_csv(selected_path, index=False)

    selected_indices = [int(v) for v in selected["index"].tolist()]
    selected_by_class = _build_per_class_index_lists(selected)
    payload = {
        "source_annotations_path": str(annotations_path),
        "resolved_columns": {
            "index": index_col,
            "chosen_label": chosen_col,
            "true_label": true_col,
        },
        "selection_config": {
            "min_agreement": min_agreement,
            "max_normalized_entropy": max_normalized_entropy,
            "min_margin": min_margin,
            "top_k": top_k,
            "top_k_per_class": top_k_per_class,
            "strict_per_class": strict_per_class,
        },
        "num_annotations_rows": int(len(raw)),
        "num_unique_images_scored": int(len(scores)),
        "num_selected_images": int(len(selected_indices)),
        "selected_indices": selected_indices,
        "selected_indices_by_class": selected_by_class,
        "class_names": {str(k): v for k, v in cifar10_classes.items()},
        "outputs": {
            "scores_csv": str(scores_path),
            "selected_scores_csv": str(selected_path),
            "easy_indices_json": str(json_path),
        },
    }
    with open(json_path, "w") as fp:
        json.dump(payload, fp, indent=2, sort_keys=True)

    click.echo(f"Wrote easy-index artifacts to: {output_dir}")


if __name__ == "__main__":
    main()
