"""Shared configuration: paths, constants, seeds.

Everything that both training and inference need to agree on lives here so
that a checkpoint saved by ``hwr.train`` can be loaded by ``hwr.predict`` and
``app.py`` without surprises.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

BEST_CHECKPOINT = MODELS_DIR / "best.pt"
LAST_CHECKPOINT = MODELS_DIR / "last.pt"
HISTORY_PATH = ARTIFACTS_DIR / "history.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

SEED = 42

# EMNIST ByClass label order: digits, uppercase letters, lowercase letters.
# This is also what ``EMNIST(...).classes`` returns and what the mapping file
# shipped with the dataset encodes.
CLASS_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
NUM_CLASSES = len(CLASS_CHARS)  # 62

IMAGE_SIZE = 28

# Official EMNIST ByClass split sizes (NIST / Cohen et al. 2017).
EXPECTED_TRAIN_SIZE = 697_932
EXPECTED_TEST_SIZE = 116_323

# Channel statistics of EMNIST ByClass (single grayscale channel).
EMNIST_MEAN = 0.1736
EMNIST_STD = 0.3317


def set_seed(seed: int = SEED) -> None:
    """Seed every RNG we use so runs are reproducible on CPU and GPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    # Deterministic cuDNN kernels; on CPU PyTorch is deterministic already.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # older torch without the flag
        pass


def resolve_device(preference: str = "auto") -> torch.device:
    """Return the device to run on. ``auto`` prefers CUDA when available."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)
