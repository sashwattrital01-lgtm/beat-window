"""Repeatable end-to-end build pipeline: download, EDA, patient-disjoint training, artifact export.

Run from repository root:
    uv run --locked python -m engine.build
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from engine.constants import (
    ARTIFACTS_DIR,
    CLASSES,
    FILTER_HIGH_HZ,
    FILTER_LOW_HZ,
    MITDB_LICENSE,
    MITDB_PAGE_URL,
    MITDB_TIME_SPAN,
    POST_PEAK_SAMPLES,
    PRE_PEAK_SAMPLES,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESEARCH_DISCLAIMER,
    SAMPLING_RATE_HZ,
    TEST_RECORDS,
    TIME_AXIS_MS,
    TORCH_NUM_THREADS,
    WINDOW_SAMPLES,
)
from engine.data import (
    BASELINE_FEATURE_NAMES,
    BeatDataset,
    download_mitdb,
    load_mitdb_dataset,
    portable_cache_path,
)
from engine.metrics import (
    binary_abnormal_metrics,
    multiclass_report,
    predict_with_abnormal_threshold,
)
from engine.model import (
    count_parameters,
    predict_cnn_proba,
    set_deterministic_cpu,
    train_cnn_model,
    train_linear_baseline,
)


def _round_list(arr: np.ndarray, digits: int = 4) -> list[float]:
    return [round(float(x), digits) for x in arr.tolist()]


def _summarize_split_counts(ds: BeatDataset) -> dict[str, dict[str, int]]:
    splits_arr = np.asarray(ds.splits)
    summary: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        mask = splits_arr == split_name
        labels_s = ds.labels[mask]
        counts = {code: int(np.sum(labels_s == idx)) for idx, code in enumerate(CLASSES)}
        counts["total"] = int(np.sum(mask))
        counts["abnormal"] = int(np.sum(labels_s != 0))
        summary[split_name] = counts
    return summary


def _compute_class_waveforms(windows_mv: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, code in enumerate(CLASSES):
        mask = labels == idx
        count = int(np.sum(mask))
        if count == 0:
            out[code] = {"count": 0, "mean_mv": [], "p25_mv": [], "p75_mv": []}
            continue
        subset = windows_mv[mask]
        out[code] = {
            "count": count,
            "mean_mv": _round_list(np.mean(subset, axis=0), 4),
            "p25_mv": _round_list(np.percentile(subset, 25, axis=0), 4),
            "p75_mv": _round_list(np.percentile(subset, 75, axis=0), 4),
        }
    return out


def _compute_record_class_averages(
    windows_mv: np.ndarray,
    labels: np.ndarray,
    record_ids: list[str],
    test_records: list[str],
) -> dict[str, dict[str, Any]]:
    rec_arr = np.asarray(record_ids)
    out: dict[str, dict[str, Any]] = {}
    for rec in test_records:
        rec_mask = rec_arr == rec
        per_class: dict[str, Any] = {}
        for idx, code in enumerate(CLASSES):
            mask = rec_mask & (labels == idx)
            count = int(np.sum(mask))
            if count > 0:
                per_class[code] = {
                    "count": count,
                    "mean_mv": _round_list(np.mean(windows_mv[mask], axis=0), 3),
                }
        out[rec] = per_class
    return out


def _select_exemplars(
    test_indices: np.ndarray,
    ds: BeatDataset,
    cnn_probs: np.ndarray,
    baseline_probs: np.ndarray,
    per_class_cap: int = 48,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
    """Select diverse, deterministic held-out test beat exemplars for waveform inspection.

    Picks a balanced blend of confident correct beats, difficult/missed beats, and false
    alarms across distinct recordings for each class.
    """
    y_test = ds.labels[test_indices]
    rec_test = [ds.record_ids[i] for i in test_indices]
    sym_test = [ds.symbols[i] for i in test_indices]
    samp_test = ds.sample_indices[test_indices]
    p_abn = 1.0 - cnn_probs[:, 0]

    chosen_local: list[int] = []
    chosen_set: set[int] = set()

    def _pick_spread(candidates: np.ndarray, k: int) -> None:
        if len(candidates) == 0 or k <= 0:
            return
        # Prefer spreading across distinct recordings first.
        by_rec: dict[str, list[int]] = {}
        for loc in candidates.tolist():
            if loc in chosen_set:
                continue
            by_rec.setdefault(rec_test[loc], []).append(loc)
        ordered: list[int] = []
        round_idx = 0
        while len(ordered) < k:
            added_this_round = False
            for rec in sorted(by_rec):
                bucket = by_rec[rec]
                if round_idx < len(bucket):
                    ordered.append(bucket[round_idx])
                    added_this_round = True
                    if len(ordered) >= k:
                        break
            if not added_this_round:
                break
            round_idx += 1
        for loc in ordered:
            chosen_local.append(loc)
            chosen_set.add(loc)

    # Normal beats: half clear TN (low p_abn), half hardest FP (high p_abn)
    n_idx = np.where(y_test == 0)[0]
    n_order = n_idx[np.argsort(p_abn[n_idx])]
    _pick_spread(n_order[: len(n_order) // 4], per_class_cap // 2)
    _pick_spread(n_order[::-1], per_class_cap - per_class_cap // 2)

    # Abnormal classes (S, V, F): blend of confident TP, borderline, and FN misses
    for cls_idx in (1, 2, 3):
        c_idx = np.where(y_test == cls_idx)[0]
        if len(c_idx) == 0:
            continue
        c_order = c_idx[np.argsort(-p_abn[c_idx])]  # highest p_abn first
        n_high = per_class_cap // 2
        n_low = per_class_cap - n_high
        _pick_spread(c_order, n_high)
        _pick_spread(c_order[::-1], n_low)

    chosen_local_arr = np.asarray(chosen_local, dtype=np.int32)
    global_idx = test_indices[chosen_local_arr]
    exemplar_windows_mv = ds.windows_mv[global_idx].astype(np.float32)

    # Store baseline/cnn sanity metadata alongside local test_predictions index
    meta: list[dict[str, Any]] = []
    for loc in chosen_local_arr.tolist():
        sample_idx = int(samp_test[loc])
        meta.append(
            {
                "test_row_idx": loc,
                "record": rec_test[loc],
                "sample_index": sample_idx,
                "time_sec": round(sample_idx / float(SAMPLING_RATE_HZ), 2),
                "true_class": CLASSES[int(y_test[loc])],
                "true_symbol": sym_test[loc],
                "cnn_p_abnormal": round(float(1.0 - cnn_probs[loc, 0]), 5),
                "baseline_p_abnormal": round(float(1.0 - baseline_probs[loc, 0]), 5),
            }
        )
    return chosen_local_arr, meta, exemplar_windows_mv


def build_all(
    raw_dir: Path = RAW_DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    skip_download: bool = False,
    epochs: int = 12,
    num_threads: int = TORCH_NUM_THREADS,
) -> dict[str, Any]:
    """Run complete MIT-BIH ingestion, training, held-out evaluation, and artifact export."""
    t_start = time.perf_counter()
    set_deterministic_cpu(seed=RANDOM_SEED, num_threads=num_threads)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    download_info: dict[str, Any]
    if skip_download:
        download_info = {"skipped": True, "raw_dir": portable_cache_path(raw_dir)}
    else:
        print("Downloading/verifying MIT-BIH Arrhythmia Database from PhysioNet...", flush=True)
        download_info = download_mitdb(raw_dir=raw_dir)
        print(f"Download verified: {download_info}", flush=True)

    print("Loading, filtering, and windowing 44 non-paced recordings...", flush=True)
    ds = load_mitdb_dataset(raw_dir=raw_dir)
    split_counts = _summarize_split_counts(ds)
    print(f"Split beat counts: {split_counts}", flush=True)

    splits_arr = np.asarray(ds.splits)
    train_idx = np.where(splits_arr == "train")[0]
    val_idx = np.where(splits_arr == "val")[0]
    test_idx = np.where(splits_arr == "test")[0]

    # Verify zero patient overlap inside the realized dataset arrays
    train_patients = {ds.patient_ids[i] for i in train_idx}
    val_patients = {ds.patient_ids[i] for i in val_idx}
    test_patients = {ds.patient_ids[i] for i in test_idx}
    assert not (train_patients & val_patients)
    assert not (train_patients & test_patients)
    assert not (val_patients & test_patients)

    # Train linear morphology+RR baseline (strictly train stats)
    t_base = time.perf_counter()
    baseline_art, baseline_hist = train_linear_baseline(
        ds.features[train_idx],
        ds.labels[train_idx],
        ds.features[val_idx],
        ds.labels[val_idx],
        seed=RANDOM_SEED,
    )
    baseline_train_sec = round(time.perf_counter() - t_base, 2)
    baseline_test_probs = baseline_art.predict_proba(ds.features[test_idx])

    # Train compact 1D CNN on CPU (2-4 threads)
    t_cnn = time.perf_counter()
    cnn_model, cnn_hist, best_epoch = train_cnn_model(
        ds.windows_z[train_idx],
        ds.labels[train_idx],
        ds.windows_z[val_idx],
        ds.labels[val_idx],
        epochs=epochs,
        seed=RANDOM_SEED,
        num_threads=num_threads,
    )
    cnn_train_sec = round(time.perf_counter() - t_cnn, 2)
    cnn_test_probs = predict_cnn_proba(cnn_model, ds.windows_z[test_idx])

    # Evaluate both models strictly on held-out test set at default threshold 0.50
    y_test = ds.labels[test_idx]
    cnn_pred_05 = predict_with_abnormal_threshold(cnn_test_probs, 0.5)
    base_pred_05 = predict_with_abnormal_threshold(baseline_test_probs, 0.5)

    cnn_mc = multiclass_report(y_test, cnn_pred_05)
    cnn_bin = binary_abnormal_metrics(y_test, cnn_test_probs, threshold=0.5)
    base_mc = multiclass_report(y_test, base_pred_05)
    base_bin = binary_abnormal_metrics(y_test, baseline_test_probs, threshold=0.5)

    print(
        f"HELD-OUT TEST (n={len(y_test)} beats, 21 unseen patients) @ thr=0.50:\n"
        f"  1D CNN   : sens={cnn_bin['sensitivity_pct']}% prec={cnn_bin['precision_pct']}% "
        f"macro_f1={cnn_mc['macro_f1_pct']}% auroc={cnn_bin['auroc']} pr_auc={cnn_bin['pr_auc']}\n"
        f"  Baseline : sens={base_bin['sensitivity_pct']}% prec={base_bin['precision_pct']}% "
        f"macro_f1={base_mc['macro_f1_pct']}% "
        f"auroc={base_bin['auroc']} pr_auc={base_bin['pr_auc']}",
        flush=True,
    )

    # Save compact trained model weights
    torch.save(cnn_model.state_dict(), artifacts_dir / "cnn_model.pt")
    (artifacts_dir / "baseline_model.json").write_text(
        json.dumps(
            {
                "feature_names": BASELINE_FEATURE_NAMES,
                "model": baseline_art.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save compact held-out test predictions (enables instant offline threshold/record slicing)
    test_rec_list = sorted(TEST_RECORDS)
    rec_to_idx = {r: i for i, r in enumerate(test_rec_list)}
    sym_vocab = sorted({ds.symbols[i] for i in test_idx})
    sym_to_idx = {s: i for i, s in enumerate(sym_vocab)}

    test_record_idx = np.asarray([rec_to_idx[ds.record_ids[i]] for i in test_idx], dtype=np.uint8)
    test_symbol_idx = np.asarray([sym_to_idx[ds.symbols[i]] for i in test_idx], dtype=np.uint8)
    test_sample_indices = ds.sample_indices[test_idx].astype(np.int32)

    np.savez_compressed(
        artifacts_dir / "test_predictions.npz",
        y_true=y_test.astype(np.uint8),
        record_idx=test_record_idx,
        symbol_idx=test_symbol_idx,
        sample_index=test_sample_indices,
        cnn_probs=cnn_test_probs.astype(np.float32),
        baseline_probs=baseline_test_probs.astype(np.float32),
    )

    # Compute compact waveform averages (overall test + per-record test) and diverse exemplars
    test_windows_mv = ds.windows_mv[test_idx]
    test_record_ids = [ds.record_ids[i] for i in test_idx]
    class_averages = _compute_class_waveforms(test_windows_mv, y_test)
    record_class_averages = _compute_record_class_averages(
        test_windows_mv, y_test, test_record_ids, test_rec_list
    )
    exemplar_local_idx, exemplar_meta, exemplar_windows_mv = _select_exemplars(
        test_idx, ds, cnn_test_probs, baseline_test_probs, per_class_cap=40
    )
    # Also save z-scored exemplars so unit tests can verify cnn_model.pt reproduces cnn_probs!
    exemplar_windows_z = ds.windows_z[test_idx[exemplar_local_idx]].astype(np.float32)

    np.savez_compressed(
        artifacts_dir / "exemplars.npz",
        windows_mv=np.round(exemplar_windows_mv, 4).astype(np.float32),
        windows_z=exemplar_windows_z.astype(np.float32),
        test_row_idx=exemplar_local_idx.astype(np.int32),
    )
    (artifacts_dir / "waveforms.json").write_text(
        json.dumps(
            {
                "sampling_rate_hz": SAMPLING_RATE_HZ,
                "window_samples": WINDOW_SAMPLES,
                "pre_peak_samples": PRE_PEAK_SAMPLES,
                "post_peak_samples": POST_PEAK_SAMPLES,
                "amplitude_unit": "mV",
                "filter_band_hz": [FILTER_LOW_HZ, FILTER_HIGH_HZ],
                "time_ms": TIME_AXIS_MS,
                "class_averages": class_averages,
                "record_class_averages": record_class_averages,
                "exemplars": exemplar_meta,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    pair_meta = {
        rec: ds.header_metadata[rec]["comments"]
        for rec in ("201", "202")
        if rec in ds.header_metadata
    }

    summary: dict[str, Any] = {
        "project": "beat-window",
        "built_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "name": "MIT-BIH Arrhythmia Database v1.0.0 (PhysioNet)",
            "page_url": MITDB_PAGE_URL,
            "license": MITDB_LICENSE,
            "time_span": MITDB_TIME_SPAN,
            "download_verification": download_info,
        },
        "research_disclaimer": RESEARCH_DISCLAIMER,
        "preprocessing": {
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            "window_samples": WINDOW_SAMPLES,
            "pre_peak_samples": PRE_PEAK_SAMPLES,
            "post_peak_samples": POST_PEAK_SAMPLES,
            "filter": f"Zero-phase Butterworth bandpass {FILTER_LOW_HZ}-{FILTER_HIGH_HZ} Hz",
            "lead_selection": "MLII (channel 1 for record 114, channel 0 otherwise)",
            "cnn_input_normalization": "Per-beat z-score standardization",
            "waveform_display_unit": "mV (bandpass-filtered)",
        },
        "classes": CLASSES,
        "test_records": test_rec_list,
        "symbol_vocab": sym_vocab,
        "split_counts": split_counts,
        "exclusions": ds.exclusions,
        "same_patient_201_202_headers": pair_meta,
        "record_stats": ds.record_stats,
        "training": {
            "random_seed": RANDOM_SEED,
            "torch_num_threads": num_threads,
            "cnn_architecture": "BeatCNN1D (3x Conv1d-BN-ReLU-MaxPool + GAP + MLP)",
            "cnn_parameters": count_parameters(cnn_model),
            "cnn_epochs": epochs,
            "cnn_best_epoch": best_epoch,
            "cnn_train_sec": cnn_train_sec,
            "cnn_history": cnn_hist,
            "baseline_architecture": (
                "Class-weighted L2 multinomial logistic regression (12 features)"
            ),
            "baseline_features": BASELINE_FEATURE_NAMES,
            "baseline_train_sec": baseline_train_sec,
            "baseline_history": baseline_hist,
        },
        "test_metrics_at_0_50": {
            "cnn": {"multiclass": cnn_mc, "binary_abnormal": cnn_bin},
            "baseline": {"multiclass": base_mc, "binary_abnormal": base_bin},
        },
        "total_build_sec": round(time.perf_counter() - t_start, 2),
    }

    (artifacts_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Artifacts saved to {artifacts_dir} in {summary['total_build_sec']}s.", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MIT-BIH beat-window analytical artifacts.")
    parser.add_argument("--skip-download", action="store_true", help="Reuse cached data/raw/mitdb.")
    parser.add_argument("--epochs", type=int, default=16, help="CNN training epochs.")
    parser.add_argument("--threads", type=int, default=TORCH_NUM_THREADS, help="CPU threads (2-4).")
    args = parser.parse_args()
    build_all(skip_download=args.skip_download, epochs=args.epochs, num_threads=args.threads)


if __name__ == "__main__":
    main()
