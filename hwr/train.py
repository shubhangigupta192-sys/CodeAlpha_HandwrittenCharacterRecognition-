"""Training loop for the EMNIST ByClass CNN.

The official test split is never loaded here: model selection uses a stratified
validation split carved out of the official training split, so the test metrics
produced by ``hwr.evaluate`` stay honest.

Usage (see README for the full command set):
    python -m hwr.train --epochs 8
    python -m hwr.train --epochs 1 --limit-train 5000   # smoke test
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .config import (
    ARTIFACTS_DIR,
    BEST_CHECKPOINT,
    CLASS_CHARS,
    HISTORY_PATH,
    LAST_CHECKPOINT,
    MODELS_DIR,
    NUM_CLASSES,
    SEED,
    resolve_device,
    set_seed,
)
from .data import (
    EmnistSubset,
    augment_batch,
    load_emnist,
    make_loader,
    normalize_batch,
    raw_arrays,
    stratified_split,
)
from .model import build_model, count_parameters


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.05
    dropout: float = 0.25
    seed: int = SEED
    num_workers: int = 0
    device: str = "auto"
    augment: bool = True
    max_seconds: float | None = None
    limit_train: int | None = None
    log_every: int = 40


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return float((logits.argmax(dim=1) == targets).float().mean().item())


def _run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    augment: bool,
    generator: torch.Generator,
    log_every: int,
    epoch: int,
    epochs: int,
) -> dict:
    """One pass over ``loader``. Training when ``optimizer`` is provided."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_seen = 0.0, 0, 0
    started = time.perf_counter()

    for step, (images, targets) in enumerate(loader, start=1):
        images = normalize_batch(images.to(device, non_blocking=True))
        targets = targets.to(device, non_blocking=True)
        if training and augment:
            images = augment_batch(images, generator)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        batch = targets.shape[0]
        total_loss += float(loss.item()) * batch
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_seen += batch

        if log_every and step % log_every == 0:
            elapsed = time.perf_counter() - started
            speed = total_seen / max(elapsed, 1e-9)
            print(
                f"  epoch {epoch}/{epochs} [{('train' if training else 'val  ')}] "
                f"step {step}/{len(loader)} loss {total_loss / total_seen:.4f} "
                f"acc {total_correct / total_seen:.4f} ({speed:.0f} img/s)",
                flush=True,
            )

    seconds = time.perf_counter() - started
    return {
        "loss": total_loss / max(total_seen, 1),
        "acc": total_correct / max(total_seen, 1),
        "seconds": round(seconds, 2),
        "images": total_seen,
    }


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    epoch: int,
    val_metrics: dict,
    history: list[dict],
    stopped_early: bool,
    elapsed: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "val_acc": val_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "class_chars": CLASS_CHARS,
            "num_classes": NUM_CLASSES,
            "model_kwargs": {"num_classes": NUM_CLASSES, "dropout": cfg.dropout},
            "train_config": asdict(cfg),
            "history": history,
            "stopped_early": stopped_early,
            "elapsed_seconds": round(elapsed, 1),
            "torch_version": torch.__version__,
        },
        path,
    )


def train(cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    print(f"device: {device} | torch {torch.__version__}", flush=True)

    dataset = load_emnist(train=True)
    images, targets = raw_arrays(dataset)
    train_idx, val_idx = stratified_split(targets, cfg.val_fraction, seed=cfg.seed)
    if cfg.limit_train is not None:
        rng = np.random.default_rng(cfg.seed)
        train_idx = np.sort(rng.choice(train_idx, size=min(cfg.limit_train, len(train_idx)), replace=False))
        val_idx = np.sort(rng.choice(val_idx, size=min(max(cfg.limit_train // 10, 500), len(val_idx)), replace=False))

    print(
        f"train images: {len(train_idx)} | val images: {len(val_idx)} "
        f"(stratified split of the official training split only)",
        flush=True,
    )

    train_ds = EmnistSubset(images, targets, train_idx)
    val_ds = EmnistSubset(images, targets, val_idx)
    train_loader = make_loader(
        train_ds, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, seed=cfg.seed
    )
    val_loader = make_loader(
        val_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, seed=cfg.seed
    )

    model = build_model(NUM_CLASSES, cfg.dropout).to(device)
    print(f"model parameters: {count_parameters(model):,}", flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    generator = torch.Generator().manual_seed(cfg.seed)

    history: list[dict] = []
    best_val_acc = -1.0
    stopped_early = False
    run_started = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        train_metrics = _run_epoch(
            model, train_loader, criterion, device, optimizer,
            cfg.augment, generator, cfg.log_every, epoch, cfg.epochs,
        )
        val_metrics = _run_epoch(
            model, val_loader, criterion, device, None,
            False, generator, 0, epoch, cfg.epochs,
        )
        scheduler.step()

        entry = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 5),
            "train_acc": round(train_metrics["acc"], 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_acc": round(val_metrics["acc"], 5),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_seconds": train_metrics["seconds"],
            "val_seconds": val_metrics["seconds"],
            "elapsed_seconds": round(time.perf_counter() - run_started, 1),
        }
        history.append(entry)
        print(
            f"epoch {epoch}/{cfg.epochs}: train_loss {entry['train_loss']:.4f} "
            f"train_acc {entry['train_acc']:.4f} | val_loss {entry['val_loss']:.4f} "
            f"val_acc {entry['val_acc']:.4f} | {entry['train_seconds']:.0f}s",
            flush=True,
        )

        improved = val_metrics["acc"] > best_val_acc
        if improved:
            best_val_acc = val_metrics["acc"]
        elapsed = time.perf_counter() - run_started
        _save_checkpoint(LAST_CHECKPOINT, model, optimizer, cfg, epoch, val_metrics, history, stopped_early, elapsed)
        if improved:
            _save_checkpoint(BEST_CHECKPOINT, model, optimizer, cfg, epoch, val_metrics, history, stopped_early, elapsed)
            print(f"  saved new best checkpoint (val_acc {best_val_acc:.4f})", flush=True)

        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_PATH.write_text(
            json.dumps(
                {
                    "config": asdict(cfg),
                    "device": str(device),
                    "parameters": count_parameters(model),
                    "train_images": int(len(train_idx)),
                    "val_images": int(len(val_idx)),
                    "best_val_acc": round(best_val_acc, 5),
                    "stopped_early": False,
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        if cfg.max_seconds is not None and elapsed >= cfg.max_seconds:
            stopped_early = epoch < cfg.epochs
            print(
                f"time budget reached ({elapsed:.0f}s >= {cfg.max_seconds:.0f}s); "
                f"stopping after epoch {epoch}",
                flush=True,
            )
            # Re-save so the checkpoint records that training was truncated.
            _save_checkpoint(LAST_CHECKPOINT, model, optimizer, cfg, epoch, val_metrics, history, stopped_early, elapsed)
            if improved or not BEST_CHECKPOINT.exists():
                _save_checkpoint(BEST_CHECKPOINT, model, optimizer, cfg, epoch, val_metrics, history, stopped_early, elapsed)
            break

    elapsed = time.perf_counter() - run_started
    summary = {
        "epochs_completed": len(history),
        "epochs_requested": cfg.epochs,
        "stopped_early": stopped_early,
        "best_val_acc": round(best_val_acc, 5),
        "elapsed_seconds": round(elapsed, 1),
        "device": str(device),
        "history_path": str(HISTORY_PATH),
        "best_checkpoint": str(BEST_CHECKPOINT),
        "last_checkpoint": str(LAST_CHECKPOINT),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the EMNIST ByClass CNN")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=None, help="stop after this wall-clock budget")
    parser.add_argument("--limit-train", type=int, default=None, help="debug: use a subset of the train split")
    parser.add_argument("--log-every", type=int, default=40)
    args = parser.parse_args(argv)

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_fraction=args.val_fraction,
        dropout=args.dropout,
        seed=args.seed,
        num_workers=args.num_workers,
        device=args.device,
        augment=not args.no_augment,
        max_seconds=args.max_seconds,
        limit_train=args.limit_train,
        log_every=args.log_every,
    )
    train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
