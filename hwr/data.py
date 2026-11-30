"""EMNIST ByClass loading, label/orientation verification and dataloaders.

Run ``python -m hwr.data --verify`` to download (once), then check the class
mapping, split sizes, pixel statistics, label balance and image orientation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import EMNIST

from .config import (
    ARTIFACTS_DIR,
    CLASS_CHARS,
    DATA_DIR,
    EMNIST_MEAN,
    EMNIST_STD,
    EXPECTED_TEST_SIZE,
    EXPECTED_TRAIN_SIZE,
    NUM_CLASSES,
    SEED,
)


# --------------------------------------------------------------------------- #
# Raw dataset access
# --------------------------------------------------------------------------- #
def load_emnist(*, train: bool, root: Path | str = DATA_DIR) -> EMNIST:
    """Load one split of EMNIST ByClass (downloading it on first use).

    ``transform=None`` keeps the raw uint8 pixels so that verification code and
    the training dataset can share a single in-memory copy.
    """
    return EMNIST(
        root=str(root),
        split="byclass",
        train=train,
        download=True,
        transform=None,
    )


def raw_arrays(
    dataset: EMNIST, *, upright: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images, targets)`` as uint8 ``(N, 28, 28)`` / int64 ``(N,)``.

    NIST stores EMNIST images transposed (rotated 90 degrees) relative to the
    upright orientation, and torchvision does not correct that. ``upright=True``
    (the default) applies the transpose so glyphs are upright; the orientation
    check in :func:`verify_dataset` proves this is the right transform instead
    of trusting it blindly.
    """
    images = np.asarray(dataset.data, dtype=np.uint8)
    if upright:
        images = np.ascontiguousarray(images.transpose(0, 2, 1))
    targets = np.asarray(dataset.targets, dtype=np.int64)
    return images, targets


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def _sklearn_digit_prototypes() -> dict[int, np.ndarray] | None:
    """Mean 8x8 NIST digit images from scikit-learn (offline reference).

    ``sklearn.datasets.load_digits`` is a small 8x8 subset of the NIST digits,
    the same source EMNIST was built from, so it is a valid upright-orientation
    reference for checking that EMNIST images are not transposed/mirrored.
    """
    try:
        from sklearn.datasets import load_digits
    except ImportError:  # pragma: no cover - sklearn is a hard requirement
        return None

    digits = load_digits()
    prototypes = {}
    for label in range(10):
        mask = digits.target == label
        prototypes[label] = digits.images[mask].mean(axis=0)
    return prototypes


def _resize_to_8x8(image: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.resize(image.astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA)


def orientation_check(
    images: np.ndarray, targets: np.ndarray, *, per_class: int = 200
) -> dict:
    """Score candidate orientations against the sklearn NIST digit reference.

    For digits 0-9 we correlate the EMNIST class prototype (as stored, after a
    90 degree transpose, and after transposing ``k`` times) with the reference
    prototype. The transform with the highest mean correlation is the one that
    puts glyphs upright, which tells us whether the stored images need fixing.
    """

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        a = a.ravel() - a.mean()
        b = b.ravel() - b.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(a.dot(b) / denom) if denom else 0.0

    reference = _sklearn_digit_prototypes()
    if reference is None:
        return {"available": False, "reason": "scikit-learn not installed"}

    variants = {
        "as_stored": lambda x: x,
        "transpose_once": lambda x: x.T,
        "transpose_twice": lambda x: x.T.T,
        "transpose_thrice": lambda x: x.T.T.T,
        "mirror_horizontal": lambda x: np.fliplr(x),
        "transpose_once_and_mirror": lambda x: np.fliplr(x.T),
    }

    prototypes: dict[int, np.ndarray] = {}
    for label in range(10):
        mask = np.flatnonzero(targets == label)[:per_class]
        prototypes[label] = images[mask].mean(axis=0)

    scores = {}
    for name, fn in variants.items():
        values = []
        for label, proto in prototypes.items():
            variant = _resize_to_8x8(fn(proto))
            values.append(corr(variant, reference[label]))
        scores[name] = round(float(np.mean(values)), 4)

    best = max(scores, key=scores.get)
    return {
        "available": True,
        "mean_correlation_by_transform": scores,
        "best_transform": best,
        "best_score": scores[best],
        "note": (
            "Higher correlation with an upright 8x8 NIST digit reference means "
            "that transform restores upright glyphs."
        ),
    }


def verify_dataset(
    train: EMNIST,
    test: EMNIST,
    *,
    report_path: Path | str | None = ARTIFACTS_DIR / "dataset_report.json",
    montage_path: Path | str | None = ARTIFACTS_DIR / "dataset_samples.png",
    strict: bool = True,
) -> dict:
    """Check labels, split sizes, pixel statistics and orientation.

    Raises ``AssertionError`` on an inconsistency that would invalidate
    training (wrong class order, wrong split size, non-28x28 or empty images).
    """
    train_images, train_targets = raw_arrays(train)
    test_images, test_targets = raw_arrays(test)

    checks: list[dict] = []

    def record(name: str, ok: bool, detail) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if strict and not ok:
            raise AssertionError(f"Dataset verification failed: {name} ({detail})")

    # 1. Class order ------------------------------------------------------- #
    classes = list(train.classes)
    record(
        "class_count",
        len(classes) == NUM_CLASSES,
        {"found": len(classes), "expected": NUM_CLASSES},
    )
    record(
        "class_order_matches_expected",
        "".join(classes) == CLASS_CHARS,
        {"found": "".join(classes), "expected": CLASS_CHARS},
    )
    record(
        "class_names_match_test_split",
        list(test.classes) == classes,
        {"train_head": classes[:5], "test_head": list(test.classes)[:5]},
    )

    # 2. Shape + split size -------------------------------------------------- #
    record(
        "train_shape",
        train_images.shape == (EXPECTED_TRAIN_SIZE, 28, 28),
        list(train_images.shape),
    )
    record(
        "test_shape",
        test_images.shape == (EXPECTED_TEST_SIZE, 28, 28),
        list(test_images.shape),
    )
    record(
        "target_range",
        bool(train_targets.min() >= 0 and train_targets.max() < NUM_CLASSES),
        {"min": int(train_targets.min()), "max": int(train_targets.max())},
    )

    # 3. All 62 classes present, both splits --------------------------------- #
    train_counts = np.bincount(train_targets, minlength=NUM_CLASSES)
    test_counts = np.bincount(test_targets, minlength=NUM_CLASSES)
    record("train_covers_all_classes", bool((train_counts > 0).all()), train_counts.tolist())
    record("test_covers_all_classes", bool((test_counts > 0).all()), test_counts.tolist())

    # 4. Pixel statistics ---------------------------------------------------- #
    pixel_mean = float(train_images.mean() / 255.0)
    pixel_std = float(train_images.std() / 255.0)
    ink_ratio = float((train_images > 127).mean())
    record(
        "pixel_range",
        bool(train_images.min() == 0 and train_images.max() == 255),
        {"min": int(train_images.min()), "max": int(train_images.max())},
    )
    record(
        "ink_is_minority_of_pixels",
        0.02 < ink_ratio < 0.45,
        {"ink_ratio": round(ink_ratio, 4)},
    )
    record(
        "non_degenerate_variance",
        pixel_std > 0.05,
        {"mean": round(pixel_mean, 4), "std": round(pixel_std, 4)},
    )

    # 5. Duplicate rows across splits (EMNIST "ByClass" contains duplicates of
    #    the merged classes by construction; this only reports, never fails).
    train_hashes = {hash(train_images[i].tobytes()) for i in range(min(5000, len(train_images)))}
    leaked = sum(
        1 for i in range(min(5000, len(test_images))) if hash(test_images[i].tobytes()) in train_hashes
    )

    # 6. Orientation --------------------------------------------------------- #
    # ``train_images`` is already uprighted by raw_arrays(); also score the raw
    # NIST layout so the report shows why the transpose is applied.
    upright_scores = orientation_check(train_images, train_targets)
    stored_scores = orientation_check(train_images.transpose(0, 2, 1), train_targets)
    orientation = {
        "applied_transpose": True,
        "upright_layout": upright_scores,
        "as_stored_layout": stored_scores,
        "conclusion": (
            "upright" if upright_scores.get("best_transform") == "as_stored" else "unexpected"
        ),
    }
    record(
        "orientation_after_transpose_is_upright",
        orientation["conclusion"] == "upright",
        {
            "best_transform": upright_scores.get("best_transform"),
            "scores": upright_scores.get("mean_correlation_by_transform"),
        },
    )

    report = {
        "split": "byclass",
        "seed": SEED,
        "train_size": int(len(train_images)),
        "test_size": int(len(test_images)),
        "class_chars": "".join(classes),
        "train_class_counts": {c: int(train_counts[i]) for i, c in enumerate(classes)},
        "test_class_counts": {c: int(test_counts[i]) for i, c in enumerate(classes)},
        "pixel_stats": {
            "mean": round(pixel_mean, 4),
            "std": round(pixel_std, 4),
            "ink_ratio": round(ink_ratio, 4),
            "normalization_mean": EMNIST_MEAN,
            "normalization_std": EMNIST_STD,
        },
        "sampled_duplicate_overlap": {
            "checked_test_samples": min(5000, len(test_images)),
            "found_in_train_sample": leaked,
            "note": "EMNIST ByClass intentionally contains duplicate images "
            "across writers; the official split is kept as published.",
        },
        "orientation": orientation,
        "checks": checks,
        "all_critical_checks_passed": all(c["passed"] for c in checks),
    }

    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if montage_path is not None:
        save_sample_montage(train_images, train_targets, classes, Path(montage_path))
    return report


def save_sample_montage(
    images: np.ndarray,
    targets: np.ndarray,
    classes: Sequence[str],
    path: Path,
    *,
    samples_per_class: int = 8,
    seed: int = SEED,
) -> None:
    """Write one row per class so orientation can be eyeballed quickly."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    n_rows = len(classes)
    fig, axes = plt.subplots(n_rows, samples_per_class, figsize=(samples_per_class, n_rows))
    for row, label in enumerate(range(len(classes))):
        idx = np.flatnonzero(targets == label)
        picks = rng.choice(idx, size=min(samples_per_class, len(idx)), replace=False)
        for col in range(samples_per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(picks):
                ax.imshow(images[picks[col]], cmap="gray")
            if col == 0:
                ax.set_ylabel(classes[label], rotation=0, labelpad=12, fontsize=7)
    fig.suptitle("EMNIST ByClass samples (one row per class, label on the left)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Datasets used for training / evaluation
# --------------------------------------------------------------------------- #
class EmnistSubset(Dataset):
    """Thin view over the raw uint8 array.

    Returns ``(uint8 tensor (1,28,28), label)``; normalization (and optional
    augmentation) happen on the batch in the training loop, which keeps data
    loading cheap and avoids copying the ~0.5 GB pixel array per worker.
    """

    def __init__(self, images: np.ndarray, targets: np.ndarray, indices: Iterable[int]) -> None:
        self.images = images
        self.targets = targets
        self.indices = np.asarray(list(indices), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        return torch.from_numpy(self.images[idx]).unsqueeze(0), int(self.targets[idx])


def normalize_batch(batch: torch.Tensor) -> torch.Tensor:
    """uint8 (B,1,28,28) -> standardized float32."""
    return (batch.float().div_(255.0) - EMNIST_MEAN) / EMNIST_STD


def augment_batch(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Mild affine jitter on a normalized batch.

    A single transform is drawn per batch (cheap on CPU) which still exposes the
    network to rotations, shifts and scale changes -- useful because the app
    also has to cope with drawn/photographed input.
    """

    def rand(lo: float, hi: float) -> float:
        return float(torch.empty(1).uniform_(lo, hi, generator=generator))

    angle = rand(-8.0, 8.0)
    translate = [rand(-2.0, 2.0), rand(-2.0, 2.0)]
    scale = rand(0.9, 1.1)
    return transforms.functional.affine(
        batch, angle=angle, translate=translate, scale=scale, shear=[0.0, 0.0]
    )


def stratified_split(
    targets: np.ndarray, val_fraction: float, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Split the *training* split into train/val (test stays untouched)."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(targets))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_fraction,
        random_state=seed,
        stratify=targets,
    )
    return np.sort(train_idx), np.sort(val_idx)


def make_loader(
    dataset: Dataset, batch_size: int, *, shuffle: bool, num_workers: int = 0, seed: int = SEED
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator if shuffle else None,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect / verify the EMNIST ByClass dataset")
    parser.add_argument("--verify", action="store_true", help="run all verification checks")
    parser.add_argument("--strict", action="store_true", help="exit non-zero on a failed check")
    parser.add_argument("--report", default=str(ARTIFACTS_DIR / "dataset_report.json"))
    parser.add_argument("--montage", default=str(ARTIFACTS_DIR / "dataset_samples.png"))
    args = parser.parse_args(argv)

    train = load_emnist(train=True)
    test = load_emnist(train=False)
    print(f"train={len(train)} test={len(test)} classes={len(train.classes)}")
    print("class chars:", "".join(train.classes))

    if args.verify:
        report = verify_dataset(
            train, test, report_path=args.report, montage_path=args.montage, strict=False
        )
        print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2)[:4000])
        for check in report["checks"]:
            print(("PASS " if check["passed"] else "FAIL ") + check["check"], check["detail"])
        print(f"wrote {args.report} and {args.montage}")
        if args.strict and not report["all_critical_checks_passed"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
