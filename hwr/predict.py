"""Inference: load a checkpoint and predict the top-k classes for one image.

The command-line entry point lives in ``predict.py`` at the repository root.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .config import BEST_CHECKPOINT, CLASS_CHARS, resolve_device
from .model import build_model
from .preprocess import Preprocessed, check_single_character, preprocess_image


@dataclass
class Prediction:
    top_chars: list[str]
    top_probs: list[float]
    preprocessed: Preprocessed

    @property
    def label(self) -> str:
        return self.top_chars[0]

    @property
    def confidence(self) -> float:
        return self.top_probs[0]


class Predictor:
    """Wraps a trained checkpoint; used by the CLI, the page reader and Streamlit."""

    def __init__(self, checkpoint: Path | str = BEST_CHECKPOINT, device: str = "auto") -> None:
        checkpoint = Path(checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"No checkpoint at {checkpoint}. Train one first: python -m hwr.train --epochs 8"
            )
        self.checkpoint_path = checkpoint
        self.device = resolve_device(device)
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.class_chars: str = ckpt.get("class_chars", CLASS_CHARS)
        self.metadata = {
            "epoch": ckpt.get("epoch"),
            "val_acc": ckpt.get("val_acc"),
            "train_config": ckpt.get("train_config"),
            "stopped_early": ckpt.get("stopped_early"),
        }
        kwargs = ckpt.get("model_kwargs", {"num_classes": len(self.class_chars)})
        self.model = build_model(**kwargs)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_proba(self, image) -> np.ndarray:
        """Full softmax vector over the 62 classes for one image."""
        pre = preprocess_image(image)
        logits = self.model(pre.tensor.to(self.device))
        return torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def predict(self, image, *, top_k: int = 3) -> Prediction:
        """``image`` may be a PIL image, numpy array, file path or PNG bytes."""
        pre = preprocess_image(image)
        check_single_character(pre)
        logits = self.model(pre.tensor.to(self.device))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        top_k = max(1, min(int(top_k), len(self.class_chars)))
        order = np.argsort(-probs)[:top_k]
        return Prediction(
            top_chars=[self.class_chars[i] for i in order],
            top_probs=[float(probs[i]) for i in order],
            preprocessed=pre,
        )

    def predict_batch(self, images: Sequence, *, top_k: int = 3) -> list[Prediction]:
        return [self.predict(image, top_k=top_k) for image in images]
