"""Turn arbitrary user input (drawing canvas, upload, photo) into a 28x28 tensor.

The pipeline mirrors the EMNIST/MNIST convention: ink is bright, the glyph is
cropped to its bounding box, scaled into a 20x20 box preserving aspect ratio
and centred by centre of mass inside 28x28.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from .config import EMNIST_MEAN, EMNIST_STD, IMAGE_SIZE

GLYPH_BOX = 20          # glyph fits in 20x20 inside the 28x28 frame
MIN_INK_PIXELS = 8      # fewer bright pixels than this means "nothing drawn"
MAX_GLYPH_MARKS = 3      # a single glyph has 1-3 marks ("i" is 2, "%" is 3)


class InvalidInputError(ValueError):
    """Raised when an upload cannot be interpreted as a handwritten glyph."""


@dataclass
class Preprocessed:
    tensor: torch.Tensor      # (1, 1, 28, 28) standardized float32
    image28: np.ndarray       # (28, 28) uint8, what the model actually sees
    ink_pixels: int
    background_inverted: bool
    marks: int = 1            # separate ink blobs, ignoring specks


def check_single_character(pre: Preprocessed) -> None:
    """Refuse a page or several characters, which would otherwise become one blob."""
    if pre.marks > MAX_GLYPH_MARKS:
        raise InvalidInputError(
            f"This image contains {pre.marks} separate marks, so it is not a single character. "
            "Upload one character, or run page_read.py to read a whole page."
        )


def _flatten_rgba(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Flatten RGB+alpha onto a background that contrasts with the ink.

    A drawing canvas usually has white ink on transparency, while a scanned
    page has dark ink on white. Choosing the background from the mean luminance
    of the opaque pixels keeps strokes solid in both cases (compositing white
    ink onto white would otherwise leave only the antialiased outline).
    """
    gray = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    alpha_f = alpha.astype(np.float32) / 255.0
    opaque = alpha > 127
    ink_luma = float(gray[opaque].mean()) if opaque.any() else 0.0
    background = 0.0 if ink_luma >= 127 else 255.0
    return np.clip(gray * alpha_f + background * (1.0 - alpha_f), 0, 255).astype(np.uint8)


def _to_gray_array(image: Any) -> np.ndarray:
    """Accept PIL Image, path, bytes or numpy array -> 2-D uint8 grayscale."""
    if isinstance(image, (str, Path)):
        try:
            image = Image.open(image)
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidInputError(f"Could not open image: {exc}") from exc

    if isinstance(image, (bytes, bytearray)):
        try:
            image = Image.open(io.BytesIO(image))
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidInputError(f"Could not decode image bytes: {exc}") from exc

    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "P"):
            rgba = np.asarray(image.convert("RGBA"))
            array = _flatten_rgba(rgba[:, :, :3], rgba[:, :, 3])
        else:
            array = np.asarray(image.convert("L"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        array = image
        if array.ndim == 3:
            if array.shape[2] == 4:
                array = _flatten_rgba(array[:, :, :3].astype(np.uint8), array[:, :, 3])
            else:
                array = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        elif array.ndim == 2 and array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        elif array.ndim not in (2, 3):
            raise InvalidInputError(f"Unsupported array shape {array.shape}")
        array = np.asarray(array, dtype=np.uint8)
    else:
        raise InvalidInputError(f"Unsupported input type: {type(image)!r}")

    if array.size == 0:
        raise InvalidInputError("Image is empty")
    if min(array.shape) < 8:
        raise InvalidInputError(f"Image is too small ({array.shape[1]}x{array.shape[0]})")
    return array


def _centre_by_mass(glyph: np.ndarray, canvas: int = IMAGE_SIZE) -> np.ndarray:
    """Place ``glyph`` on a zero canvas with its centre of mass at the middle."""
    out = np.zeros((canvas, canvas), dtype=np.float32)
    gh, gw = glyph.shape
    if gh > canvas or gw > canvas:  # defensive: never happens with GLYPH_BOX=20
        scale = min(canvas / gh, canvas / gw)
        glyph = cv2.resize(
            glyph, (max(1, int(round(gw * scale))), max(1, int(round(gh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        gh, gw = glyph.shape
    top = (canvas - gh) // 2
    left = (canvas - gw) // 2
    out[top : top + gh, left : left + gw] = glyph

    mass = float(out.sum())
    if mass > 0:
        ys, xs = np.indices(out.shape)
        cy = float((out * ys).sum() / mass)
        cx = float((out * xs).sum() / mass)
        shift_y = int(round(canvas / 2 - 0.5 - cy))
        shift_x = int(round(canvas / 2 - 0.5 - cx))
        out = np.roll(out, (shift_y, shift_x), axis=(0, 1))
    return out


def preprocess_image(image: Any) -> Preprocessed:
    """Full inference pipeline with validation."""
    gray = _to_gray_array(image)

    # Downscale absurdly large uploads before thresholding (speed only).
    if max(gray.shape) > 1024:
        scale = 1024 / max(gray.shape)
        gray = cv2.resize(
            gray,
            (max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )

    # EMNIST convention: bright ink on a dark background. Detect polarity from
    # the median (background dominates a glyph image) and invert if needed.
    inverted = bool(np.median(gray) > 127)
    ink = 255 - gray if inverted else gray

    # Suppress noise, then binarize with Otsu (works for both clean canvases
    # and photographed paper).
    ink = cv2.GaussianBlur(ink, (3, 3), 0)
    _, binary = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Count separate ink marks so a page is not silently squeezed into one glyph.
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    marks = int((areas >= max(4, 0.02 * float(areas.max()))).sum()) if areas.size else 0

    coords = cv2.findNonZero(binary)
    ink_pixels = int(np.count_nonzero(binary))
    if coords is None or ink_pixels < MIN_INK_PIXELS:
        raise InvalidInputError(
            "No handwriting detected. Draw a character or upload a clear image "
            "of a single character."
        )

    x, y, w, h = cv2.boundingRect(coords)
    glyph = binary[y : y + h, x : x + w].astype(np.float32)

    # Scale the longer side to GLYPH_BOX, keep aspect ratio.
    scale = GLYPH_BOX / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    glyph = cv2.resize(glyph, (new_w, new_h), interpolation=cv2.INTER_AREA)

    image28 = _centre_by_mass(glyph, IMAGE_SIZE)
    image28_uint8 = np.clip(image28, 0, 255).astype(np.uint8)

    tensor = torch.from_numpy(image28 / 255.0).unsqueeze(0).unsqueeze(0)
    tensor = (tensor - EMNIST_MEAN) / EMNIST_STD
    return Preprocessed(
        tensor=tensor.float(),
        image28=image28_uint8,
        ink_pixels=ink_pixels,
        background_inverted=inverted,
        marks=marks,
    )


def decode_data_url(data_url: str) -> Image.Image:
    """Decode a browser canvas ``data:image/png;base64,...`` payload."""
    if not isinstance(data_url, str) or "," not in data_url:
        raise InvalidInputError("Malformed drawing payload")
    header, _, payload = data_url.partition(",")
    if "base64" not in header:
        raise InvalidInputError("Drawing payload is not base64 encoded")
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        raise InvalidInputError(f"Could not decode drawing: {exc}") from exc
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidInputError(f"Could not read drawing: {exc}") from exc
    return image


def to_gray(image: Any) -> np.ndarray:
    """Public alias of :func:`_to_gray_array`, used by the page reader."""
    return _to_gray_array(image)


def save_debug_grid(samples: list[tuple[str, np.ndarray]], path: Path) -> None:
    """Utility used by the smoke test: dump preprocessed inputs for eyeballing."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(samples), figsize=(2 * len(samples), 2.4))
    axes = np.atleast_1d(axes)
    for ax, (label, image) in zip(axes, samples):
        ax.imshow(image, cmap="gray")
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
