"""Predict the character in an image file.

    python predict.py image.png

Prints the top-3 classes with their softmax probabilities. The image is
auto-inverted when it is black-on-white, cropped to the ink, padded, scaled and
centred by :func:`hwr.preprocess.preprocess_image`; images without a visible
character are rejected instead of being given a random label.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from hwr.config import BEST_CHECKPOINT
from hwr.predict import Predictor
from hwr.preprocess import InvalidInputError


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="predict.py",
        description="Predict a single handwritten character from an image file.",
    )
    parser.add_argument("image", help="path to a PNG/JPG/BMP/WEBP image")
    parser.add_argument("--checkpoint", default=str(BEST_CHECKPOINT))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = parser.parse_args(argv)

    try:
        predictor = Predictor(args.checkpoint, device=args.device)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        result = predictor.predict(args.image, top_k=args.top_k)
    except (InvalidInputError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"image: {args.image}")
    if result.preprocessed.background_inverted:
        print("note: input was black-on-white and was inverted automatically")
    for rank, (char, prob) in enumerate(zip(result.top_chars, result.top_probs), start=1):
        print(f"{rank}. {char!r}\t{prob * 100:6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
