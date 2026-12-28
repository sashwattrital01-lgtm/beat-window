"""Tests for metric math, 1D CNN architecture, and live offline checkpoint reproduction."""

from __future__ import annotations

import numpy as np
import torch

from engine.constants import ARTIFACTS_DIR, CLASSES, WINDOW_SAMPLES
from engine.metrics import (
    binary_abnormal_metrics,
    binary_auroc,
    binary_average_precision,
    brier_score,
    multiclass_report,
    predict_with_abnormal_threshold,
)
from engine.model import (
    BeatCNN1D,
    compute_class_weights,
    count_parameters,
    predict_cnn_proba,
)


def test_binary_auroc_ap_and_brier_exactness() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    perfect = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
    assert binary_auroc(y, perfect) == 1.0
    assert binary_average_precision(y, perfect) == 1.0
    assert brier_score(y, perfect) is not None

    tied = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    assert binary_auroc(y, tied) == 0.5

    # Single-class edge cases return None cleanly instead of NaN
    y_only_neg = np.array([0, 0, 0], dtype=np.int64)
    assert binary_auroc(y_only_neg, np.array([0.1, 0.2, 0.3])) is None
    assert binary_average_precision(y_only_neg, np.array([0.1, 0.2, 0.3])) is None


def test_multiclass_and_threshold_consistency() -> None:
    y_true = np.array([0, 0, 1, 2, 3], dtype=np.int64)
    probs = np.array(
        [
            [0.9, 0.05, 0.03, 0.02],  # N
            [0.4, 0.4, 0.1, 0.1],  # p_abn = 0.6
            [0.3, 0.6, 0.05, 0.05],  # p_abn = 0.7 -> S
            [0.1, 0.1, 0.75, 0.05],  # p_abn = 0.9 -> V
            [0.6, 0.05, 0.05, 0.3],  # p_abn = 0.4 -> F missed at 0.5
        ],
        dtype=np.float32,
    )
    preds_05 = predict_with_abnormal_threshold(probs, 0.5)
    assert preds_05.tolist() == [0, 1, 1, 2, 0]

    preds_03 = predict_with_abnormal_threshold(probs, 0.3)
    assert int(np.sum(preds_03 != 0)) >= int(np.sum(preds_05 != 0))

    bn = binary_abnormal_metrics(y_true, probs, threshold=0.5)
    assert bn["tp"] == 2 and bn["fp"] == 1 and bn["tn"] == 1 and bn["fn"] == 1
    assert bn["sensitivity_pct"] == 66.67
    assert bn["precision_pct"] == 66.67

    mc = multiclass_report(y_true, preds_05)
    assert mc["classes_present"] == 4
    assert mc["total"] == 5
    assert sum(sum(r) for r in mc["confusion_matrix"]) == 5


def test_cnn_shape_compactness_and_class_weights() -> None:
    model = BeatCNN1D(n_classes=len(CLASSES))
    n_params = count_parameters(model)
    assert 5_000 < n_params < 100_000

    x = torch.randn(4, WINDOW_SAMPLES)
    out = model(x)
    assert out.shape == (4, len(CLASSES))

    y = np.array([0] * 100 + [1] * 20 + [2] * 10 + [3] * 2, dtype=np.int64)
    w = compute_class_weights(y)
    assert w.shape == (4,)
    assert np.all(np.isfinite(w))
    assert w[3] > w[2] > w[1] > w[0]


def test_saved_cnn_checkpoint_reproduces_stored_test_probabilities() -> None:
    model_path = ARTIFACTS_DIR / "cnn_model.pt"
    ex_path = ARTIFACTS_DIR / "exemplars.npz"
    preds_path = ARTIFACTS_DIR / "test_predictions.npz"
    assert model_path.exists() and ex_path.exists() and preds_path.exists()

    model = BeatCNN1D(n_classes=len(CLASSES))
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    with np.load(ex_path) as ez:
        windows_z = ez["windows_z"]
        test_row_idx = ez["test_row_idx"]
    with np.load(preds_path) as pz:
        stored_probs = pz["cnn_probs"][test_row_idx]

    live_probs = predict_cnn_proba(model, windows_z)
    assert live_probs.shape == stored_probs.shape
    max_abs_diff = float(np.max(np.abs(live_probs - stored_probs)))
    assert max_abs_diff < 1e-4, f"Live checkpoint drift {max_abs_diff}"
