"""Compact CPU 1D CNN and linear morphology+RR baseline models."""

from __future__ import annotations

import contextlib
import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from engine.constants import CLASSES, RANDOM_SEED, TORCH_NUM_THREADS, WINDOW_SAMPLES
from engine.metrics import binary_abnormal_metrics, multiclass_report


def set_deterministic_cpu(seed: int = RANDOM_SEED, num_threads: int = TORCH_NUM_THREADS) -> None:
    """Configure deterministic seeds and cap PyTorch CPU threads (2-4 threads)."""
    clamped = max(2, min(4, int(num_threads)))
    os.environ["OMP_NUM_THREADS"] = str(clamped)
    os.environ["MKL_NUM_THREADS"] = str(clamped)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(clamped)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(1)


def compute_class_weights(
    y_train: np.ndarray, power: float = 0.5, max_weight: float = 12.0
) -> np.ndarray:
    """Compute tempered inverse-frequency weights strictly from training labels."""
    counts = np.bincount(y_train, minlength=len(CLASSES)).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = (np.sum(counts) / (len(CLASSES) * counts)) ** power
    raw = np.minimum(raw, max_weight)
    return (raw / np.mean(raw)).astype(np.float32)


class BeatCNN1D(nn.Module):
    """Compact 3-block 1D CNN operating purely on annotation-centered 256-sample ECG windows."""

    def __init__(self, n_classes: int = len(CLASSES), dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),  # 256 -> 128
            nn.Conv1d(16, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),  # 128 -> 64
            nn.Dropout(dropout),
            nn.Conv1d(32, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),  # 64 -> 32
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(48, 24),
            nn.ReLU(inplace=True),
            nn.Linear(24, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return self.head(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class LinearBaselineArtifact:
    weights: np.ndarray  # (n_features, n_classes)
    bias: np.ndarray  # (n_classes,)
    mean: np.ndarray  # (n_features,) fit strictly on train
    std: np.ndarray  # (n_features,) fit strictly on train

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = (features.astype(np.float64) - self.mean) / self.std
        logits = x @ self.weights + self.bias
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        return (exps / np.sum(exps, axis=1, keepdims=True)).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": [[round(float(v), 6) for v in row] for row in self.weights],
            "bias": [round(float(v), 6) for v in self.bias],
            "mean": [round(float(v), 6) for v in self.mean],
            "std": [round(float(v), 6) for v in self.std],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LinearBaselineArtifact:
        return cls(
            weights=np.asarray(data["weights"], dtype=np.float64),
            bias=np.asarray(data["bias"], dtype=np.float64),
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
        )


def train_linear_baseline(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 180,
    lr: float = 0.25,
    l2: float = 1e-3,
    seed: int = RANDOM_SEED,
) -> tuple[LinearBaselineArtifact, list[dict[str, Any]]]:
    """Train class-weighted L2 multinomial logistic regression baseline (strict train scaling)."""
    set_deterministic_cpu(seed=seed)
    n_classes = len(CLASSES)
    mean = np.mean(x_train.astype(np.float64), axis=0)
    std = np.std(x_train.astype(np.float64), axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    x_tr = torch.from_numpy(((x_train.astype(np.float64) - mean) / std).astype(np.float32))
    y_tr = torch.from_numpy(y_train.astype(np.int64))
    x_va = torch.from_numpy(((x_val.astype(np.float64) - mean) / std).astype(np.float32))

    class_w = torch.from_numpy(compute_class_weights(y_train, power=0.45, max_weight=10.0))
    layer = nn.Linear(x_train.shape[1], n_classes)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.Adam(layer.parameters(), lr=lr, weight_decay=l2)

    best_score = -1.0
    best_state = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        layer.train()
        optimizer.zero_grad()
        loss = criterion(layer(x_tr), y_tr)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            layer.eval()
            with torch.no_grad():
                probs_va = torch.softmax(layer(x_va), dim=1).numpy()
            pred_va = np.argmax(probs_va, axis=1)
            mc = multiclass_report(y_val, pred_va)
            bn = binary_abnormal_metrics(y_val, probs_va, threshold=0.5)
            score = float(bn["f1_pct"] or 0.0) * 0.5 + float(mc["macro_f1_pct"] or 0.0) * 0.5
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(float(loss.item()), 4),
                    "val_macro_f1_pct": mc["macro_f1_pct"],
                    "val_abnormal_f1_pct": bn["f1_pct"],
                    "val_auroc": bn["auroc"],
                }
            )
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in layer.state_dict().items()}

    layer.load_state_dict(best_state)
    weights = layer.weight.detach().numpy().T.astype(np.float64)
    bias = layer.bias.detach().numpy().astype(np.float64)
    artifact = LinearBaselineArtifact(weights=weights, bias=bias, mean=mean, std=std)
    return artifact, history


def train_cnn_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 16,
    batch_size: int = 512,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    seed: int = RANDOM_SEED,
    num_threads: int = TORCH_NUM_THREADS,
) -> tuple[BeatCNN1D, list[dict[str, Any]], int]:
    """Train BeatCNN1D on CPU with class weighting and val-only checkpoint selection."""
    set_deterministic_cpu(seed=seed, num_threads=num_threads)
    if x_train.shape[1] != WINDOW_SAMPLES:
        raise ValueError(f"Expected window length {WINDOW_SAMPLES}, got {x_train.shape[1]}")

    model = BeatCNN1D(n_classes=len(CLASSES), dropout=0.2)
    class_w = torch.from_numpy(compute_class_weights(y_train, power=0.45, max_weight=10.0))
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_tr_t = torch.from_numpy(x_train.astype(np.float32))
    y_tr_t = torch.from_numpy(y_train.astype(np.int64))
    x_va_t = torch.from_numpy(x_val.astype(np.float32))
    n_train = len(x_tr_t)
    gen = torch.Generator()
    gen.manual_seed(seed)

    best_score = -1.0
    best_epoch = 1
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        total_loss = 0.0
        total_n = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_tr_t[idx]
            by = y_tr_t[idx]
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
            total_n += len(by)
        scheduler.step()

        model.eval()
        val_probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(x_va_t), 512):
                logits = model(x_va_t[i : i + 512])
                val_probs_list.append(torch.softmax(logits, dim=1).numpy())
        probs_va = np.concatenate(val_probs_list, axis=0)
        pred_va = np.argmax(probs_va, axis=1)
        mc = multiclass_report(y_val, pred_va)
        bn = binary_abnormal_metrics(y_val, probs_va, threshold=0.5)
        score = float(bn["f1_pct"] or 0.0) * 0.5 + float(mc["macro_f1_pct"] or 0.0) * 0.5
        avg_loss = total_loss / max(total_n, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_macro_f1_pct": mc["macro_f1_pct"],
                "val_abnormal_f1_pct": bn["f1_pct"],
                "val_sensitivity_pct": bn["sensitivity_pct"],
                "val_precision_pct": bn["precision_pct"],
                "val_auroc": bn["auroc"],
                "selection_score": round(score, 2),
            }
        )
        print(
            f"[CNN epoch {epoch:02d}/{epochs}] loss={avg_loss:.4f} "
            f"val_macro_f1={mc['macro_f1_pct']}% val_abn_f1={bn['f1_pct']}% "
            f"val_sens={bn['sensitivity_pct']}% val_prec={bn['precision_pct']}% "
            f"val_auroc={bn['auroc']}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, history, best_epoch


def predict_cnn_proba(model: BeatCNN1D, windows_z: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run deterministic CPU inference returning (N, 4) float32 probabilities."""
    if len(windows_z) == 0:
        return np.zeros((0, len(CLASSES)), dtype=np.float32)
    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(windows_z), batch_size):
            batch = torch.from_numpy(windows_z[i : i + batch_size].astype(np.float32))
            probs = torch.softmax(model(batch), dim=1).numpy()
            out.append(probs)
    return np.concatenate(out, axis=0).astype(np.float32)
