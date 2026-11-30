"""Cut a grid of handwritten characters out of a photo of a sheet.

    python tools/crop_grid.py sheet.jpg --rows 2 --cols 13

The sheet is straightened from its own outline, thresholded, and split into
``rows x cols`` equal cells read left to right, top to bottom. Cells are labelled
in the order given by ``--letters`` (default ``a-z``). A cell that contains ink is
saved as ``real_samples/<letter>_<n>.png``; a cell with no ink is reported and
produces no file, so nothing is invented. A labelled contact sheet is written for
checking the crops by eye.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

LETTERS = "abcdefghijklmnopqrstuvwxyz"
MIN_INK_PIXELS = 20
MIN_CELL_SIDE = 10  # px; a smaller cell cannot hold a character


def order_points(points: np.ndarray) -> np.ndarray:
    """Return four points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    total = points.sum(axis=1)
    difference = np.diff(points, axis=1).ravel()
    ordered[0] = points[np.argmin(total)]
    ordered[2] = points[np.argmax(total)]
    ordered[1] = points[np.argmin(difference)]
    ordered[3] = points[np.argmax(difference)]
    return ordered


def find_sheet_quad(gray: np.ndarray, min_area_fraction: float = 0.2) -> np.ndarray | None:
    """Largest bright region that looks like the sheet of paper, if any."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area_fraction * gray.size:
        return None
    perimeter = cv2.arcLength(contour, True)
    corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    if len(corners) != 4:
        # Edges are rounded or ragged: use the rotated box of the same contour.
        corners = cv2.boxPoints(cv2.minAreaRect(contour))
    return order_points(corners)


def rectify(gray: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Warp the sheet quadrilateral to a straight rectangle, or None if it degenerates."""
    top_left, top_right, bottom_right, bottom_left = quad
    width = int(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)))
    height = int(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)))
    if width < 2 or height < 2:
        return None
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    try:
        matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), destination)
        return cv2.warpPerspective(gray, matrix, (width, height))
    except cv2.error:
        return None


def cell_bounds(width: int, height: int, rows: int, cols: int) -> list[tuple[int, int, int, int]]:
    """Equal cells in reading order (left to right, top to bottom)."""
    return [
        (
            round(col * width / cols),
            round(row * height / rows),
            round((col + 1) * width / cols),
            round((row + 1) * height / rows),
        )
        for row in range(rows)
        for col in range(cols)
    ]


def ink_mask(sheet: np.ndarray) -> np.ndarray:
    """Adaptive threshold with the ink turned white."""
    blurred = cv2.GaussianBlur(sheet, (3, 3), 0)
    block = max(15, (min(blurred.shape[:2]) // 30) | 1)
    return cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 15
    )


def extract_cell(
    sheet: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int], inset: float
) -> np.ndarray | None:
    """Crop one cell around its ink, with a small margin; None when the cell is empty."""
    x0, y0, x1, y1 = box
    left, right = x0 + int((x1 - x0) * inset), x1 - int((x1 - x0) * inset)
    top, bottom = y0 + int((y1 - y0) * inset), y1 - int((y1 - y0) * inset)

    coords = cv2.findNonZero(mask[top:bottom, left:right])
    if coords is None or len(coords) < MIN_INK_PIXELS:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    pad = max(2, int(0.15 * max(w, h)))
    height, width = sheet.shape[:2]
    return sheet[
        max(top + y - pad, 0) : min(top + y + h + pad, height),
        max(left + x - pad, 0) : min(left + x + w + pad, width),
    ]


def save_contact_sheet(
    cells: list[tuple[str, np.ndarray | None]], rows: int, cols: int, path: Path
) -> None:
    """Grid preview: every cell in its real position, labelled with its letter."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6), squeeze=False)
    for index, (label, crop) in enumerate(cells):
        axis = axes[divmod(index, cols)]
        axis.set_xticks([])
        axis.set_yticks([])
        if crop is None:
            axis.text(0.5, 0.5, "empty", ha="center", va="center", fontsize=8, color="#999999")
            axis.set_title(label, fontsize=9, color="#999999")
        else:
            axis.imshow(crop, cmap="gray")
            axis.set_title(label, fontsize=10)
    figure.suptitle("Grid crops to check (letter above each cell)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crop_grid.py", description="Cut a grid of handwritten characters out of a sheet photo."
    )
    parser.add_argument("image", help="photo or scan of the sheet")
    parser.add_argument("--rows", type=int, required=True, help="number of rows on the sheet")
    parser.add_argument("--cols", type=int, required=True, help="number of columns on the sheet")
    parser.add_argument(
        "--letters", default=LETTERS, help="label order, left to right then top to bottom (default a-z)"
    )
    parser.add_argument("--out", default="real_samples", help="output folder (default real_samples)")
    parser.add_argument("--preview", default="artifacts/grid_preview.png", help="contact sheet to inspect")
    parser.add_argument(
        "--inset", type=float, default=0.04, help="fraction trimmed from each cell edge (default 0.04)"
    )
    args = parser.parse_args(argv)

    if args.rows < 1 or args.cols < 1:
        return fail("--rows and --cols must be at least 1")
    if not 0.0 <= args.inset < 0.5:
        return fail("--inset must be between 0 and 0.5")

    cells_expected = args.rows * args.cols
    labels = args.letters.strip()[:cells_expected]
    if len(labels) < cells_expected:
        return fail(f"{cells_expected} cells but only {len(labels)} letters given in --letters")
    if len(set(labels)) != len(labels):
        return fail("--letters repeats a letter, so two cells would get the same label")

    path = Path(args.image)
    if not path.exists():
        return fail(f"no such file: {path}")
    photo = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if photo is None:
        return fail(f"could not read {path} as an image")

    sheet = photo
    quad = find_sheet_quad(photo)
    if quad is None:
        print("warning: no sheet outline found, using the whole photo")
    else:
        straightened = rectify(photo, quad)
        if straightened is None:
            print("warning: sheet outline is degenerate, using the whole photo")
        else:
            sheet = straightened

    height, width = sheet.shape[:2]
    if width < args.cols * MIN_CELL_SIDE or height < args.rows * MIN_CELL_SIDE:
        return fail(
            f"sheet is {width}x{height} px for a {args.rows}x{args.cols} grid, so cells would be "
            f"smaller than {MIN_CELL_SIDE} px; crop the photo closer to the paper or use fewer cells"
        )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(output_dir.glob("*.png")))
    if existing:
        print(f"warning: {output_dir} already holds {existing} PNG files; matching names will be replaced")

    mask = ink_mask(sheet)
    previewed: list[tuple[str, np.ndarray | None]] = []
    empty: list[str] = []
    counts: dict[str, int] = {}
    saved = 0

    for label, box in zip(labels, cell_bounds(width, height, args.rows, args.cols)):
        crop = extract_cell(sheet, mask, box, args.inset)
        previewed.append((label, crop))
        if crop is None:
            empty.append(label)
            continue
        counts[label] = counts.get(label, 0) + 1
        Image.fromarray(crop).save(output_dir / f"{label}_{counts[label]}.png")
        saved += 1

    save_contact_sheet(previewed, args.rows, args.cols, Path(args.preview))

    print(f"cells: {cells_expected}  saved crops: {saved}  empty cells: {len(empty)}")
    if empty:
        print("no ink found for: " + ", ".join(empty))
    print(f"crops written to {output_dir}")
    print(f"contact sheet: {args.preview}")
    if saved == 0:
        return fail("no crop contained ink; check --rows/--cols and the sheet photo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
