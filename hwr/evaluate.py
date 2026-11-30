"""Evaluate a trained checkpoint on the official EMNIST ByClass test split.

Produces accuracy, macro/weighted precision-recall-F1, top-3 accuracy, a
per-class table and the 62x62 confusion matrix, written to ``artifacts/``.

    python -m hwr.evaluate --checkpoint models/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .config import (
    ARTIFACTS_DIR,
    BEST_CHECKPOINT,
    CLASS_CHARS,
    IMAGE_SIZE,
    METRICS_PATH,
    resolve_device,
)
from .data import EmnistSubset, load_emnist, make_loader, normalize_batch, raw_arrays
from .model import build_model


@torch.no_grad()
def collect_predictions(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(probabilities, targets)`` for the whole loader."""
    model.eval()
    probs, targets = [], []
    for images, batch_targets in loader:
        images = normalize_batch(images.to(device))
        logits = model(images)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        targets.append(batch_targets.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def compute_metrics(probs: np.ndarray, targets: np.ndarray, class_chars: str) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    y_pred = probs.argmax(axis=1)
    labels = list(range(len(class_chars)))
    target_names = list(class_chars)

    precision, recall, f1, support = precision_recall_fscore_support(
        targets, y_pred, labels=labels, average=None, zero_division=0
    )
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        targets, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(
        targets, y_pred, labels=labels, average="weighted", zero_division=0
    )
    report = classification_report(
        targets, y_pred, labels=labels, target_names=target_names,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(targets, y_pred, labels=labels)

    # Top-3 accuracy: is the true label among the three most likely classes?
    top3 = np.argsort(-probs, axis=1)[:, :3]
    top3_acc = float((top3 == targets[:, None]).any(axis=1).mean())

    per_class = [
        {
            "class": class_chars[i],
            "label_index": i,
            "precision": round(float(precision[i]), 5),
            "recall": round(float(recall[i]), 5),
            "f1": round(float(f1[i]), 5),
            "support": int(support[i]),
        }
        for i in labels
    ]
    weakest = sorted(per_class, key=lambda row: row["f1"])[:10]

    return {
        "test_samples": int(len(targets)),
        "accuracy": round(float(accuracy_score(targets, y_pred)), 5),
        "top3_accuracy": round(top3_acc, 5),
        "precision_macro": round(float(p_macro), 5),
        "recall_macro": round(float(r_macro), 5),
        "f1_macro": round(float(f_macro), 5),
        "precision_weighted": round(float(p_weighted), 5),
        "recall_weighted": round(float(r_weighted), 5),
        "f1_weighted": round(float(f_weighted), 5),
        "per_class": per_class,
        "weakest_classes_by_f1": weakest,
        "confusion_matrix": cm.tolist(),
        "sklearn_classification_report": report,
    }


def plot_confusion_matrix(cm: np.ndarray, class_chars: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(26, 12))
    from matplotlib.colors import LogNorm

    im0 = axes[0].imshow(cm, cmap="viridis", norm=LogNorm(vmin=1))
    axes[0].set_title("Confusion matrix (counts, log colour scale)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    im1 = axes[1].imshow(normalized, cmap="magma", vmin=0, vmax=1)
    axes[1].set_title("Confusion matrix (row-normalised = recall per class)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks(range(len(class_chars)))
        ax.set_yticks(range(len(class_chars)))
        ax.set_xticklabels(list(class_chars), fontsize=6)
        ax.set_yticklabels(list(class_chars), fontsize=6)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle(f"EMNIST ByClass test set ({int(cm.sum()):,} samples, {len(class_chars)} classes)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def evaluate(checkpoint: Path | str = BEST_CHECKPOINT, *, batch_size: int = 512,
             device: str = "auto", num_workers: int = 0,
             metrics_path: Path | str = METRICS_PATH,
             limit_test: int | None = None) -> dict:
    device_obj = resolve_device(device)
    ckpt = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    class_chars = ckpt.get("class_chars", CLASS_CHARS)
    model_kwargs = ckpt.get("model_kwargs", {"num_classes": len(class_chars)})
    model = build_model(**model_kwargs)
    model.load_state_dict(ckpt["model_state"])
    model.to(device_obj).eval()

    test = load_emnist(train=False)
    images, targets = raw_arrays(test)
    indices = np.arange(len(targets))
    if limit_test is not None:
        # Debug only: evaluate on a prefix of the test split (never used to tune).
        indices = indices[: int(limit_test)]
        images, targets = images[indices], targets[indices]
        indices = np.arange(len(targets))
    dataset = EmnistSubset(images, targets, indices)
    loader = make_loader(dataset, batch_size, shuffle=False, num_workers=num_workers)

    print(
        f"evaluating {checkpoint} (epoch {ckpt.get('epoch')}, val_acc {ckpt.get('val_acc')}) "
        f"on {len(dataset):,} official test images",
        flush=True,
    )
    probs, y_true = collect_predictions(model, loader, device_obj)
    metrics = compute_metrics(probs, y_true, class_chars)

    metrics.update(
        {
            "checkpoint": str(checkpoint),
            "checkpoint_epoch": ckpt.get("epoch"),
            "checkpoint_val_acc": ckpt.get("val_acc"),
            "split": "byclass/test (official)",
            "class_chars": class_chars,
            "image_size": IMAGE_SIZE,
            "device": str(device_obj),
        }
    )

    out = Path(metrics_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Side artefacts follow the --out stem, so a small debug run
    # (--out artifacts/metrics_debug.json) cannot overwrite the real figures.
    prefix = "" if out.stem == "metrics" else f"{out.stem}_"
    cm_path = out.parent / f"{prefix}confusion_matrix.npy"
    csv_path = out.parent / f"{prefix}per_class_metrics.csv"
    png_path = out.parent / f"{prefix}confusion_matrix.png"

    cm = np.array(metrics["confusion_matrix"])
    np.save(cm_path, cm)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(metrics["per_class"][0].keys()))
        writer.writeheader()
        writer.writerows(metrics["per_class"])
    plot_confusion_matrix(cm, class_chars, png_path)

    summary = {
        key: metrics[key]
        for key in (
            "accuracy", "top3_accuracy", "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted", "test_samples",
        )
    }
    print(json.dumps(summary, indent=2), flush=True)
    print("weakest classes by F1:", ", ".join(f"{r['class']}={r['f1']:.3f}" for r in metrics["weakest_classes_by_f1"]))
    print(f"wrote {out}, {png_path}, {csv_path}")
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate on the official EMNIST ByClass test set")
    parser.add_argument("--checkpoint", default=str(BEST_CHECKPOINT))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", default=str(METRICS_PATH))
    parser.add_argument("--limit-test", type=int, default=None,
                        help="debug: evaluate only the first N test images")
    args = parser.parse_args(argv)
    evaluate(args.checkpoint, batch_size=args.batch_size, device=args.device,
             num_workers=args.num_workers, metrics_path=args.out,
             limit_test=args.limit_test)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
