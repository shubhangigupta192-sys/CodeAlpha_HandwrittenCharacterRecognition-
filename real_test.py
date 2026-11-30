"""Accuracy of the model on real handwriting collected outside EMNIST.

    python real_test.py

Every image in ``real_samples/`` is labelled by its filename: ``a_1.png`` is an
``a``, ``K_3.jpg`` is a ``K``. Images are run through the same preprocessing and
model as everything else, and the result is reported separately from the EMNIST
test accuracy (which is measured on the official test split by
``python -m hwr.evaluate``).

If the folder is missing or holds no images the script says so and exits without
a score, rather than inventing one.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from hwr.config import ARTIFACTS_DIR, BEST_CHECKPOINT, CLASS_CHARS, PROJECT_ROOT
from hwr.predict import Predictor
from hwr.preprocess import InvalidInputError

DEFAULT_DIR = PROJECT_ROOT / "real_samples"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def label_from_filename(path: Path) -> str | None:
    """``a_1.png`` -> ``a``. Returns ``None`` when the name is not a valid label."""
    label = path.stem.split("_")[0]
    if len(label) == 1 and label in CLASS_CHARS:
        return label
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="real_test.py", description=__doc__.splitlines()[0])
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="folder of labelled real samples")
    parser.add_argument("--checkpoint", default=str(BEST_CHECKPOINT))
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "real_test_metrics.json"))
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = parser.parse_args(argv)

    folder = Path(args.dir)
    if not folder.is_dir():
        print(f"skipped: {folder} does not exist, so no real-sample accuracy was computed.")
        return 0

    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        print(f"skipped: {folder} holds no images, so no real-sample accuracy was computed.")
        return 0

    try:
        predictor = Predictor(args.checkpoint, device=args.device)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    per_letter: dict[str, list[bool]] = defaultdict(list)
    failures: list[dict] = []
    skipped: list[str] = []
    correct = 0
    evaluated = 0

    print(f"real samples: {folder} ({len(images)} images, checkpoint {Path(args.checkpoint).name})")
    print()
    for path in images:
        label = label_from_filename(path)
        if label is None:
            skipped.append(path.name)
            continue
        try:
            result = predictor.predict(path, top_k=3)
        except (InvalidInputError, FileNotFoundError) as exc:
            skipped.append(f"{path.name} ({exc})")
            continue
        evaluated += 1
        hit = result.label == label
        correct += int(hit)
        per_letter[label].append(hit)
        if not hit:
            failures.append(
                {
                    "file": path.name,
                    "expected": label,
                    "predicted": result.label,
                    "confidence": round(result.confidence, 4),
                    "top3": [
                        {"char": char, "probability": round(prob, 4)}
                        for char, prob in zip(result.top_chars, result.top_probs)
                    ],
                }
            )

    if evaluated == 0:
        print("skipped: no image could be scored.")
        return 0

    accuracy = correct / evaluated
    print(f"accuracy: {accuracy * 100:.2f}%  ({correct}/{evaluated} images)")
    print()
    print("per letter:")
    print(f"  {'letter':<8}{'correct':>8}{'total':>7}{'accuracy':>11}")
    for letter in sorted(per_letter, key=lambda c: (c.lower(), c)):
        hits = per_letter[letter]
        print(
            f"  {letter:<8}{sum(hits):>8}{len(hits):>7}"
            f"{sum(hits) / len(hits) * 100:>10.1f}%"
        )

    print()
    if failures:
        print(f"wrong predictions ({len(failures)}):")
        for row in failures:
            top3 = "  ".join(
                f"{item['char']!r} {item['probability'] * 100:.1f}%" for item in row["top3"]
            )
            print(
                f"  {row['file']}: true {row['expected']!r}, predicted {row['predicted']!r} "
                f"({row['confidence'] * 100:.1f}%)  top3: {top3}"
            )
    else:
        print("wrong predictions: none")

    if skipped:
        print()
        print(f"skipped files ({len(skipped)}):")
        for name in skipped:
            print(f"  {name}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "folder": str(folder),
                "checkpoint": str(args.checkpoint),
                "images_evaluated": evaluated,
                "images_correct": correct,
                "accuracy": round(accuracy, 4),
                "per_letter": {
                    letter: {
                        "correct": int(sum(hits)),
                        "total": len(hits),
                        "accuracy": round(sum(hits) / len(hits), 4),
                    }
                    for letter, hits in sorted(per_letter.items())
                },
                "wrong": failures,
                "skipped": skipped,
                "note": "Real handwritten samples, scored separately from the EMNIST test split.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
