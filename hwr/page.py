"""Experimental page reader: a page of separate capital letters -> text.

The pipeline is intentionally simple and only works on neat, well separated
block capitals:

1. grayscale, then an adaptive threshold (ink -> white)
2. remove long horizontal/vertical structures (ruled lines)
3. find character-sized contours, drop specks and page-sized blobs
4. group boxes into lines by vertical position, split words by gaps
5. sort everything in reading order and classify each crop with the same
   :func:`hwr.preprocess.preprocess_image` used everywhere else

In page mode only, the upper and lower case probabilities of each letter are
summed and the result is printed uppercase (the underlying 62-class model is
unchanged). Characters below ``min_confidence`` become ``?``. Digits are kept
as they are; punctuation is not supported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .config import CLASS_CHARS
from .preprocess import InvalidInputError, to_gray

MIN_CONFIDENCE = 0.5


@dataclass
class Glyph:
    """One segmented character and what the model made of it."""

    char: str
    confidence: float
    top3: list[tuple[str, float]]
    box: tuple[int, int, int, int]


@dataclass
class Line:
    """One text line: a list of words, each a list of glyphs."""

    words: list[list[Glyph]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join("".join(glyph.char for glyph in word) for word in self.words)


@dataclass
class PageResult:
    lines: list[Line] = field(default_factory=list)
    glyph_count: int = 0

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def binarize(page: np.ndarray) -> np.ndarray:
    """Dark ink on light paper -> white ink on black, via adaptive threshold."""
    if float(np.median(page)) < 127:  # light ink on dark background
        page = 255 - page
    blurred = cv2.GaussianBlur(page, (3, 3), 0)
    block = max(15, (min(blurred.shape[:2]) // 20) | 1)  # odd, >= 15
    return cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 15
    )


def remove_ruled_lines(binary: np.ndarray, length_ratio: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Subtract structures that span a large part of the page (ruled paper lines)."""
    height, width = binary.shape[:2]
    horizontal = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(15, int(width * length_ratio)), 1)
    )
    vertical = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(15, int(height * length_ratio)))
    )
    ruled = cv2.bitwise_or(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical),
    )
    return cv2.subtract(binary, ruled), ruled


def find_glyph_boxes(
    binary: np.ndarray,
    *,
    min_side: int = 4,
    min_area: int = 25,
    max_area_fraction: float = 0.05,
) -> list[tuple[int, int, int, int]]:
    """Character-sized contours as ``(x, y, w, h)`` boxes."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    page_area = float(binary.shape[0] * binary.shape[1])
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < min_side or h < min_side:
            continue
        area = w * h
        if area < min_area or area > max_area_fraction * page_area:
            continue
        boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def group_lines(
    boxes: list[tuple[int, int, int, int]], overlap: float = 0.5
) -> list[list[tuple[int, int, int, int]]]:
    """Group boxes into lines by vertical centre, then sort each line by x."""
    if not boxes:
        return []
    median_height = float(np.median([box[3] for box in boxes]))
    lines: list[dict] = []
    for box in sorted(boxes, key=lambda b: b[1] + b[3] / 2):
        centre = box[1] + box[3] / 2
        for line in lines:
            if abs(line["centre"] - centre) <= overlap * median_height:
                line["boxes"].append(box)
                line["centre"] = float(
                    np.mean([b[1] + b[3] / 2 for b in line["boxes"]])
                )
                break
        else:
            lines.append({"centre": centre, "boxes": [box]})
    lines.sort(key=lambda line: line["centre"])
    return [sorted(line["boxes"], key=lambda b: b[0]) for line in lines]


def split_words(
    boxes: list[tuple[int, int, int, int]], gap_ratio: float = 1.0
) -> list[list[tuple[int, int, int, int]]]:
    """Split a line into words where the horizontal gap is wider than a glyph."""
    if not boxes:
        return []
    median_width = float(np.median([box[2] for box in boxes]))
    words: list[list[tuple[int, int, int, int]]] = [[boxes[0]]]
    for previous, box in zip(boxes, boxes[1:]):
        gap = box[0] - (previous[0] + previous[2])
        if gap > gap_ratio * median_width:
            words.append([])
        words[-1].append(box)
    return words


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def merge_case(probs: np.ndarray, class_chars: str = CLASS_CHARS) -> list[tuple[str, float]]:
    """Sum upper+lowercase probabilities; digits stay single classes.

    Returns ``[(char, probability), ...]`` sorted by probability, descending.
    """
    merged: dict[str, float] = {}
    for char, prob in zip(class_chars, probs):
        key = char.upper() if char.isalpha() else char
        merged[key] = merged.get(key, 0.0) + float(prob)
    return sorted(merged.items(), key=lambda item: item[1], reverse=True)


def classify_glyph(
    crop: np.ndarray,
    predictor,
    box: tuple[int, int, int, int],
    *,
    min_confidence: float = MIN_CONFIDENCE,
) -> Glyph | None:
    """Classify one crop; ``None`` when the crop holds no usable ink."""
    try:
        probs = predictor.predict_proba(crop)
    except InvalidInputError:
        return None
    merged = merge_case(probs, predictor.class_chars)
    char, confidence = merged[0]
    if confidence < min_confidence:
        char = "?"
    return Glyph(char=char, confidence=confidence, top3=merged[:3], box=box)


def read_page(
    image: Any,
    predictor,
    *,
    min_confidence: float = MIN_CONFIDENCE,
    pad_fraction: float = 0.08,
) -> PageResult:
    """Run the whole page pipeline on an image path, PIL image or array."""
    page = to_gray(image)
    cleaned, _ = remove_ruled_lines(binarize(page))
    height, width = page.shape[:2]

    result = PageResult()
    for line_boxes in group_lines(find_glyph_boxes(cleaned)):
        words: list[list[Glyph]] = []
        for word_boxes in split_words(line_boxes):
            glyphs: list[Glyph] = []
            for box in word_boxes:
                x, y, w, h = box
                pad = max(1, int(round(pad_fraction * max(w, h))))
                crop = page[
                    max(0, y - pad) : min(height, y + h + pad),
                    max(0, x - pad) : min(width, x + w + pad),
                ]
                glyph = classify_glyph(
                    np.ascontiguousarray(crop),
                    predictor,
                    box,
                    min_confidence=min_confidence,
                )
                if glyph is None:
                    continue
                glyphs.append(glyph)
                result.glyph_count += 1
            if glyphs:
                words.append(glyphs)
        if words:
            result.lines.append(Line(words=words))
    return result
