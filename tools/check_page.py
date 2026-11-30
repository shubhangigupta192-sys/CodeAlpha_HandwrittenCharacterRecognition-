"""Check the page transcript before running the page evaluation.

    python tools/check_page.py

Prints the word and character count of ``page_samples/page1.txt``, warns when
there are fewer than 100 words, and warns about text the page reader cannot
produce (lowercase letters, punctuation). The transcript is your own text: this
script only counts it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_TEXT = Path("page_samples") / "page1.txt"
TARGET_WORDS = 100


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_page.py", description="Word and character count for the page transcript."
    )
    parser.add_argument("--text", default=str(DEFAULT_TEXT), help="transcript file")
    parser.add_argument(
        "--min-words", type=int, default=TARGET_WORDS, help=f"warn below this (default {TARGET_WORDS})"
    )
    args = parser.parse_args(argv)

    path = Path(args.text)
    if not path.exists():
        print(f"{path} does not exist, so there is nothing to count.")
        return 0

    text = path.read_text(encoding="utf-8")
    words = text.split()

    print(f"file: {path}")
    print(f"words: {len(words)}")
    print(f"characters: {len(text)} (non-space: {sum(not c.isspace() for c in text)})")
    print(f"lines: {len(text.splitlines())}")

    if len(words) < args.min_words:
        print(
            f"warning: {len(words)} words is below the {args.min_words}-word target; "
            "add more text if you want the page test to be representative."
        )
    else:
        print(f"ok: at least {args.min_words} words")

    if any(character.islower() for character in text):
        print(
            "warning: the transcript has lowercase letters. Page mode adds the upper and lower "
            "case probabilities together and prints uppercase, so lowercase words cannot match."
        )
    punctuation = sorted({c for c in text if not c.isalnum() and not c.isspace()})
    if punctuation:
        print(
            "warning: the page reader cannot produce punctuation, which will count as errors: "
            + " ".join(repr(character) for character in punctuation)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
