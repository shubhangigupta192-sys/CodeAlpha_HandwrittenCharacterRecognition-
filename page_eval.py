"""Score ``page_read.py`` against a page image with a known transcript.

    python page_eval.py

Reads ``page_samples/page1.png`` and ``page_samples/page1.txt``, runs the page
reader and reports, against the true text:

* character accuracy       (1 - edit distance / length of the true text)
* character error rate     (edit distance / length of the true text)
* word-level exact match   (words reproduced exactly, aligned with difflib)
* the 10 most common wrong characters (true -> predicted substitutions)

Both texts are whitespace-normalised (single spaces, lines joined) before
comparison. If the folder or either file is missing the script says so and
exits without a score.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from hwr.config import ARTIFACTS_DIR, BEST_CHECKPOINT, PROJECT_ROOT
from hwr.page import MIN_CONFIDENCE, read_page
from hwr.predict import Predictor

DEFAULT_DIR = PROJECT_ROOT / "page_samples"


def normalize(text: str) -> str:
    """Collapse all whitespace to single spaces so layout differences don't count."""
    return " ".join(text.split())


def edit_ops(truth: str, predicted: str) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment: ``(op, truth_char, predicted_char)`` triples."""
    rows, cols = len(truth), len(predicted)
    table = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        table[i][0] = i
    for j in range(cols + 1):
        table[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost = 0 if truth[i - 1] == predicted[j - 1] else 1
            table[i][j] = min(
                table[i - 1][j] + 1,        # deletion
                table[i][j - 1] + 1,        # insertion
                table[i - 1][j - 1] + cost,  # match / substitution
            )

    ops: list[tuple[str, str | None, str | None]] = []
    i, j = rows, cols
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if truth[i - 1] == predicted[j - 1] else 1
            if table[i][j] == table[i - 1][j - 1] + cost:
                op = "match" if cost == 0 else "substitute"
                ops.append((op, truth[i - 1], predicted[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and table[i][j] == table[i - 1][j] + 1:
            ops.append(("deletion", truth[i - 1], None))
            i -= 1
        else:
            ops.append(("insertion", None, predicted[j - 1]))
            j -= 1
    return list(reversed(ops))


def word_accuracy(truth_words: list[str], predicted_words: list[str]) -> float:
    """Share of true words reproduced exactly, aligned with difflib."""
    if not truth_words:
        return 0.0
    matcher = difflib.SequenceMatcher(a=truth_words, b=predicted_words, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(truth_words)


def evaluate_page(image_path: Path, text_path: Path, predictor, *, min_confidence: float) -> dict:
    truth = normalize(text_path.read_text(encoding="utf-8"))
    result = read_page(image_path, predictor, min_confidence=min_confidence)
    predicted = normalize(result.text)

    ops = edit_ops(truth, predicted)
    edits = sum(1 for op in ops if op[0] != "match")
    length = max(len(truth), 1)

    substitutions = Counter(
        (truth_char, predicted_char)
        for op, truth_char, predicted_char in ops
        if op == "substitute"
    )
    wrong = [
        {"true": true_char, "predicted": predicted_char, "count": count}
        for (true_char, predicted_char), count in substitutions.most_common(10)
    ]

    return {
        "page": str(image_path),
        "transcript": str(text_path),
        "true_characters": len(truth),
        "predicted_characters": len(predicted),
        "true_words": len(truth.split()),
        "predicted_words": len(predicted.split()),
        "edit_distance": edits,
        "character_accuracy": round(1.0 - edits / length, 4),
        "character_error_rate": round(edits / length, 4),
        "word_exact_match": round(word_accuracy(truth.split(), predicted.split()), 4),
        "most_common_wrong_characters": wrong,
        "predicted_text": result.text,
        "true_text": truth,
        "min_confidence": min_confidence,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="page_eval.py", description=__doc__.splitlines()[0])
    parser.add_argument("--image", default=str(DEFAULT_DIR / "page1.png"))
    parser.add_argument("--text", default=str(DEFAULT_DIR / "page1.txt"))
    parser.add_argument("--checkpoint", default=str(BEST_CHECKPOINT))
    parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE)
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "page_metrics.json"))
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = parser.parse_args(argv)

    image_path, text_path = Path(args.image), Path(args.text)
    for path in (image_path, text_path):
        if not path.exists():
            print(f"skipped: {path} is missing, so no page metrics were computed.")
            return 0

    try:
        predictor = Predictor(args.checkpoint, device=args.device)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    metrics = evaluate_page(
        image_path, text_path, predictor, min_confidence=args.min_confidence
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"page: {image_path}")
    print(f"true characters: {metrics['true_characters']}  true words: {metrics['true_words']}")
    print(f"predicted characters: {metrics['predicted_characters']}")
    print(f"character accuracy: {metrics['character_accuracy'] * 100:.2f}%")
    print(f"character error rate: {metrics['character_error_rate'] * 100:.2f}%")
    print(f"word-level exact match: {metrics['word_exact_match'] * 100:.2f}%")
    print()
    print("most common wrong characters (true -> predicted):")
    if metrics["most_common_wrong_characters"]:
        for row in metrics["most_common_wrong_characters"]:
            print(f"  {row['true']} -> {row['predicted']}: {row['count']}")
    else:
        print("  none")
    print()
    print("predicted text:")
    print(metrics["predicted_text"])
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
