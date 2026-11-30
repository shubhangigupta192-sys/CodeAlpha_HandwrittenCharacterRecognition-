"""Read a page of handwritten capital letters.

    python page_read.py page.png

Experimental: expects neat block capitals, one character per stroke cluster,
separated by a visible gap. Joined-up or cursive writing will not work.
Characters the model is less than 50% sure about are printed as ``?``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from hwr.config import BEST_CHECKPOINT
from hwr.page import MIN_CONFIDENCE, read_page
from hwr.predict import Predictor
from hwr.preprocess import InvalidInputError


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="page_read.py",
        description="Segment a page of separate block capitals and read it.",
    )
    parser.add_argument("image", help="path to the page image")
    parser.add_argument("--checkpoint", default=str(BEST_CHECKPOINT))
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=MIN_CONFIDENCE,
        help="below this probability a character is printed as '?' (default 0.5)",
    )
    parser.add_argument("--details", action="store_true", help="also print the top-3 per character")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = parser.parse_args(argv)

    if not Path(args.image).exists():
        print(f"error: no such file: {args.image}", file=sys.stderr)
        return 2

    try:
        predictor = Predictor(args.checkpoint, device=args.device)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        result = read_page(args.image, predictor, min_confidence=args.min_confidence)
    except InvalidInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if result.glyph_count == 0:
        print("no characters found")
        return 0

    print(result.text)
    print()
    print(f"lines: {len(result.lines)}  characters: {result.glyph_count}")

    if args.details:
        print()
        for line_number, line in enumerate(result.lines, start=1):
            print(f"line {line_number}: {line.text}")
            for word in line.words:
                for glyph in word:
                    top3 = "  ".join(f"{char!r} {prob * 100:5.1f}%" for char, prob in glyph.top3)
                    print(f"  {glyph.char:>2}  {glyph.confidence * 100:5.1f}%  {top3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
