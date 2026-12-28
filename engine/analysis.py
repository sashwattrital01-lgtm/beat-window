"""Offline analytical interface exporting catalog() and analyze(params)."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

import numpy as np

from engine.constants import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CLASS_TO_IDX,
    CLASSES,
    MITDB_LICENSE,
    MITDB_PAGE_URL,
    MITDB_TIME_SPAN,
    MODEL_CHOICES,
    RESEARCH_DISCLAIMER,
    SAMPLING_RATE_HZ,
    THRESHOLD_GRID,
    WINDOW_SAMPLES,
)
from engine.metrics import (
    binary_abnormal_metrics,
    multiclass_report,
    predict_with_abnormal_threshold,
    safe_pct,
)

MAX_EVIDENCE_ROWS = 60
MAX_EXEMPLARS_RETURNED = 12


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    summary_path = ARTIFACTS_DIR / "summary.json"
    wave_path = ARTIFACTS_DIR / "waveforms.json"
    preds_path = ARTIFACTS_DIR / "test_predictions.npz"
    ex_path = ARTIFACTS_DIR / "exemplars.npz"

    for p in (summary_path, wave_path, preds_path, ex_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing offline artifact {p}. Run `uv run --locked python -m engine.build`."
            )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    waveforms = json.loads(wave_path.read_text(encoding="utf-8"))
    with np.load(preds_path) as pz:
        preds = {k: pz[k] for k in pz.files}
    with np.load(ex_path) as ez:
        exemplars_npz = {k: ez[k] for k in ez.files}

    return {
        "summary": summary,
        "waveforms": waveforms,
        "preds": preds,
        "exemplars_npz": exemplars_npz,
    }


def catalog() -> dict[str, Any]:
    """Return service metadata and interactive analytical control definitions."""
    bundle = _load_bundle()
    summary = bundle["summary"]
    test_records: list[str] = summary["test_records"]
    split_counts = summary["split_counts"]
    test_total = split_counts["test"]["total"]

    return {
        "title": "Beat Window",
        "description": (
            "Patient-disjoint 1D CNN classifier flagging abnormal heartbeats (S, V, F) "
            "in unseen MIT-BIH Arrhythmia ECG recordings against a morphology+RR linear baseline. "
            "Research only, not for diagnostic use."
        ),
        "source": (
            f"PhysioNet MIT-BIH Arrhythmia Database v1.0.0 ({MITDB_TIME_SPAN}, "
            f"44 non-paced recordings, 43 patients, {MITDB_LICENSE})"
        ),
        "source_url": MITDB_PAGE_URL,
        "snapshot": (
            f"Offline build {summary['built_at_utc']} | Held-out test: {len(test_records)} "
            f"unseen recordings, {test_total:,} beats (records 201/202 grouped in train)"
        ),
        "methods": [
            "Annotation-centered 256-sample MLII windows (711 ms at 360 Hz: -278 ms to +433 ms) "
            "after 0.5-40 Hz zero-phase Butterworth bandpass filtering.",
            "Strict patient-disjoint split based on de Chazal et al. (2004) with record 202 moved "
            "into the train pool alongside same-patient record 201 (0 shared patients across "
            "train, validation, and held-out test).",
            "Excludes 4 paced records (102, 104, 107, 217), non-beat annotations, boundary-clipped "
            "windows, and under-supported unclassifiable Q beats (reported in exclusions).",
            "Compares a compact CPU 3-block 1D CNN (per-beat z-scored waveform input, "
            "class-weighted cross-entropy) against an L2-regularized multinomial linear "
            "baseline on 12 morphological and RR-interval summary features.",
            "Interactive abnormal probability threshold P(abnormal) = 1 - P(N) governs binary "
            "sensitivity, precision, false-alarm rate, and 4-class assignment consistency.",
        ],
        "controls": [
            {
                "key": "model",
                "label": "Classifier",
                "type": "select",
                "default": "cnn",
                "options": [
                    {"value": "cnn", "label": MODEL_CHOICES["cnn"]},
                    {"value": "baseline", "label": MODEL_CHOICES["baseline"]},
                ],
            },
            {
                "key": "abnormal_threshold",
                "label": "Abnormal threshold",
                "type": "range",
                "min": 0.1,
                "max": 0.9,
                "step": 0.05,
                "default": 0.5,
                "unit": "prob",
            },
            {
                "key": "target_class",
                "label": "Target class",
                "type": "select",
                "default": "all",
                "options": [
                    {"value": "all", "label": "All abnormal (S, V, F)"},
                    {"value": "S", "label": "Supraventricular (S)"},
                    {"value": "V", "label": "Ventricular (V)"},
                    {"value": "F", "label": "Fusion (F)"},
                    {"value": "N", "label": "Normal (N)"},
                ],
            },
            {
                "key": "view",
                "label": "Chart view",
                "type": "select",
                "default": "waveform",
                "options": [
                    {"value": "waveform", "label": "Mean waveform (mV)"},
                    {"value": "threshold", "label": "Sensitivity vs precision (%)"},
                    {"value": "records", "label": "Per-record sensitivity (%)"},
                ],
            },
            {
                "key": "record",
                "label": "Held-out recording",
                "type": "select",
                "default": "all",
                "options": [{"value": "all", "label": f"All unseen ({len(test_records)})"}]
                + [{"value": r, "label": f"Record {r}"} for r in test_records],
            },
        ],
    }


def _normalize_params(params: dict[str, Any] | None) -> dict[str, Any]:
    cat = catalog()
    defaults = {c["key"]: c["default"] for c in cat["controls"]}
    raw = dict(defaults)
    if params:
        unknown = sorted(set(params.keys()) - set(defaults.keys()))
        if unknown:
            raise ValueError(f"Unknown parameter(s): {', '.join(unknown)}")
        raw.update({k: v for k, v in params.items() if v is not None})

    model = str(raw["model"])
    if model not in MODEL_CHOICES:
        raise ValueError(f"Invalid model '{model}'. Choose from {sorted(MODEL_CHOICES)}.")

    try:
        thr = float(raw["abnormal_threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid abnormal_threshold: {raw['abnormal_threshold']}") from exc
    if not math.isfinite(thr) or thr < 0.1 or thr > 0.9:
        raise ValueError("abnormal_threshold must be between 0.10 and 0.90.")
    thr = round(thr, 2)

    target_class = str(raw["target_class"])
    if target_class not in {"all", "N", "S", "V", "F"}:
        raise ValueError(f"Invalid target_class '{target_class}'.")

    view = str(raw["view"])
    if view not in {"waveform", "threshold", "records"}:
        raise ValueError(f"Invalid view '{view}'.")

    test_records = _load_bundle()["summary"]["test_records"]
    record = str(raw["record"])
    if record != "all" and record not in test_records:
        raise ValueError(f"Invalid held-out record '{record}'.")

    return {
        "model": model,
        "abnormal_threshold": thr,
        "target_class": target_class,
        "view": view,
        "record": record,
    }


def _diff_pp(val: float | None, ref: float | None) -> str:
    if val is None or ref is None:
        return "n/a"
    diff = val - ref
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f} pp"


def _outcome_label(true_idx: int, pred_idx: int) -> str:
    true_abn = true_idx != 0
    pred_abn = pred_idx != 0
    if true_abn and pred_abn:
        return "TP"
    if (not true_abn) and pred_abn:
        return "FP"
    if (not true_abn) and (not pred_abn):
        return "TN"
    return "FN"


def _build_waveform_chart(
    waveforms: dict[str, Any],
    record: str,
    target_class: str,
) -> dict[str, Any]:
    time_ms: list[float] = waveforms["time_ms"]
    overall_avg = waveforms["class_averages"]
    rec_avg = waveforms["record_class_averages"]

    if record == "all":
        primary_code = "V" if target_class == "all" else target_class
        if target_class == "all":
            # Weighted average of abnormal classes S, V, F
            weights = [overall_avg[c]["count"] for c in ("S", "V", "F")]
            total_w = sum(weights)
            series_a = [
                round(
                    sum(
                        overall_avg[c]["mean_mv"][i] * overall_avg[c]["count"]
                        for c in ("S", "V", "F")
                    )
                    / total_w,
                    4,
                )
                for i in range(WINDOW_SAMPLES)
            ]
            label_a = "Abnormal mean"
            series_b = overall_avg["N"]["mean_mv"]
            label_b = "Normal mean"
            lo = overall_avg["V"]["p25_mv"]
            hi = overall_avg["V"]["p75_mv"]
            title = (
                f"Mean abnormal vs normal waveform (all unseen recordings, n={total_w:,} abnormal)"
            )
        elif target_class == "N":
            weights = [overall_avg[c]["count"] for c in ("S", "V", "F")]
            total_w = sum(weights)
            series_a = overall_avg["N"]["mean_mv"]
            label_a = "Normal mean"
            series_b = [
                round(
                    sum(
                        overall_avg[c]["mean_mv"][i] * overall_avg[c]["count"]
                        for c in ("S", "V", "F")
                    )
                    / total_w,
                    4,
                )
                for i in range(WINDOW_SAMPLES)
            ]
            label_b = "Abnormal mean"
            lo = overall_avg["N"]["p25_mv"]
            hi = overall_avg["N"]["p75_mv"]
            title = (
                f"Mean Normal (N) vs abnormal waveform (n={overall_avg['N']['count']:,} N beats)"
            )
        else:
            series_a = overall_avg[primary_code]["mean_mv"]
            label_a = f"{primary_code} mean"
            series_b = overall_avg["N"]["mean_mv"]
            label_b = "Normal mean"
            lo = overall_avg[primary_code]["p25_mv"]
            hi = overall_avg[primary_code]["p75_mv"]
            cnt = overall_avg[primary_code]["count"]
            title = (
                f"Mean {CLASS_NAMES[primary_code]} ({primary_code}) vs Normal "
                f"(n={cnt:,} {primary_code} beats)"
            )
        points = [
            {
                "x": f"{time_ms[i]:+.0f}ms",
                "a": series_a[i],
                "b": series_b[i],
                "lo": lo[i],
                "hi": hi[i],
            }
            for i in range(WINDOW_SAMPLES)
        ]
        return {"title": title, "unit": "mV", "a": label_a, "b": label_b, "points": points}

    # Single held-out recording waveform average
    rec_data = rec_avg.get(record, {})
    normal_mean = rec_data["N"]["mean_mv"] if "N" in rec_data else None
    if target_class == "all":
        abn_present = [c for c in ("S", "V", "F") if c in rec_data]
        if abn_present:
            total_abn = sum(rec_data[c]["count"] for c in abn_present)
            series_a = [
                round(
                    sum(rec_data[c]["mean_mv"][i] * rec_data[c]["count"] for c in abn_present)
                    / total_abn,
                    4,
                )
                for i in range(WINDOW_SAMPLES)
            ]
            label_a = "Record abnormal"
            series_b = normal_mean if normal_mean is not None else [None] * WINDOW_SAMPLES
            label_b = "Record normal"
            title = f"Record {record}: mean abnormal (n={total_abn:,}) vs normal waveform"
        else:
            series_a = normal_mean if normal_mean is not None else [None] * WINDOW_SAMPLES
            label_a = "Record normal"
            series_b = overall_avg["N"]["mean_mv"]
            label_b = "Cohort normal"
            title = f"Record {record}: mean normal waveform (0 abnormal beats present)"
    elif target_class == "N":
        series_a = normal_mean if normal_mean is not None else [None] * WINDOW_SAMPLES
        label_a = "Record normal"
        series_b = overall_avg["N"]["mean_mv"]
        label_b = "Cohort normal"
        n_cnt = rec_data["N"]["count"] if "N" in rec_data else 0
        title = f"Record {record}: mean Normal (n={n_cnt:,}) vs cohort Normal"
    else:
        if target_class in rec_data:
            series_a = rec_data[target_class]["mean_mv"]
            label_a = f"Record {target_class}"
            c_cnt = rec_data[target_class]["count"]
            title = f"Record {record}: mean {target_class} (n={c_cnt:,}) vs Normal"
        else:
            series_a = [None] * WINDOW_SAMPLES
            label_a = f"Record {target_class}"
            title = f"Record {record}: no {target_class} beats present (vs Normal)"
        series_b = normal_mean if normal_mean is not None else overall_avg["N"]["mean_mv"]
        label_b = "Record normal" if normal_mean is not None else "Cohort normal"

    points = [
        {"x": f"{time_ms[i]:+.0f}ms", "a": series_a[i], "b": series_b[i]}
        for i in range(WINDOW_SAMPLES)
    ]
    return {"title": title, "unit": "mV", "a": label_a, "b": label_b, "points": points}


def _build_threshold_chart(
    y_true: np.ndarray,
    sel_probs: np.ndarray,
    model_label: str,
    record: str,
) -> dict[str, Any]:
    points = []
    for thr in THRESHOLD_GRID:
        bn = binary_abnormal_metrics(y_true, sel_probs, threshold=thr)
        points.append(
            {
                "x": f"{thr:.2f}",
                "a": bn["sensitivity_pct"],
                "b": bn["precision_pct"],
            }
        )
    scope = "all unseen recordings" if record == "all" else f"record {record}"
    return {
        "title": f"{model_label}: abnormal sensitivity vs precision by threshold ({scope})",
        "unit": "%",
        "a": "Sensitivity",
        "b": "Precision",
        "points": points,
    }


def _build_records_chart(
    y_all: np.ndarray,
    rec_idx_all: np.ndarray,
    sel_probs_all: np.ndarray,
    ref_probs_all: np.ndarray,
    test_records: list[str],
    sel_key: str,
    thr: float,
) -> dict[str, Any]:
    sel_name = "CNN sens" if sel_key == "cnn" else "Baseline sens"
    ref_name = "Baseline sens" if sel_key == "cnn" else "CNN sens"
    points = []
    for i, rec in enumerate(test_records):
        mask = rec_idx_all == i
        bn_sel = binary_abnormal_metrics(y_all[mask], sel_probs_all[mask], threshold=thr)
        bn_ref = binary_abnormal_metrics(y_all[mask], ref_probs_all[mask], threshold=thr)
        points.append(
            {
                "x": f"Rec {rec}",
                "a": bn_sel["sensitivity_pct"],
                "b": bn_ref["sensitivity_pct"],
            }
        )
    return {
        "title": f"Abnormal sensitivity by unseen recording (thr={thr:.2f})",
        "unit": "%",
        "a": sel_name,
        "b": ref_name,
        "points": points,
    }


def _build_evidence_rows(
    y_sub: np.ndarray,
    rec_idx_sub: np.ndarray,
    sym_idx_sub: np.ndarray,
    samp_sub: np.ndarray,
    sel_probs_sub: np.ndarray,
    ref_probs_sub: np.ndarray,
    test_records: list[str],
    sym_vocab: list[str],
    sel_key: str,
    target_class: str,
    thr: float,
) -> list[dict[str, Any]]:
    if len(y_sub) == 0:
        return []

    sel_pred = predict_with_abnormal_threshold(sel_probs_sub, thr)
    ref_pred = predict_with_abnormal_threshold(ref_probs_sub, thr)
    sel_p_abn = np.clip(1.0 - sel_probs_sub[:, 0], 0.0, 1.0)
    ref_p_abn = np.clip(1.0 - ref_probs_sub[:, 0], 0.0, 1.0)

    if target_class == "all":
        # Show informative mix: FN misses, FP false alarms, TP hits, TN samples
        fn_i = np.where((y_sub != 0) & (sel_pred == 0))[0]
        fp_i = np.where((y_sub == 0) & (sel_pred != 0))[0]
        tp_i = np.where((y_sub != 0) & (sel_pred != 0))[0]
        tn_i = np.where((y_sub == 0) & (sel_pred == 0))[0]

        def _take(arr: np.ndarray, scores: np.ndarray, k: int, descending: bool) -> list[int]:
            if len(arr) == 0 or k <= 0:
                return []
            order = np.argsort(-scores[arr] if descending else scores[arr], kind="mergesort")
            chosen = arr[order]
            step = max(1, len(chosen) // k)
            return chosen[::step][:k].tolist()

        picked = (
            _take(tp_i, sel_p_abn, 20, True)
            + _take(fn_i, sel_p_abn, 15, False)
            + _take(fp_i, sel_p_abn, 15, True)
            + _take(tn_i, sel_p_abn, 10, False)
        )
    else:
        cls_idx = CLASS_TO_IDX[target_class]
        c_i = np.where(y_sub == cls_idx)[0]
        if len(c_i) == 0:
            return []
        order = np.argsort(-sel_p_abn[c_i], kind="mergesort")
        sorted_c = c_i[order]
        # Evenly spread across score spectrum to expose both confident hits and failures
        if len(sorted_c) <= MAX_EVIDENCE_ROWS:
            picked = sorted_c.tolist()
        else:
            idxs = np.linspace(0, len(sorted_c) - 1, num=MAX_EVIDENCE_ROWS, dtype=int)
            picked = sorted_c[idxs].tolist()

    # Keep rows deterministic and sorted by severity/record
    rows: list[dict[str, Any]] = []
    for i in picked:
        t_cls = int(y_sub[i])
        p_cls = int(sel_pred[i])
        r_cls = int(ref_pred[i])
        sample_idx = int(samp_sub[i])
        cnn_p = float(sel_p_abn[i]) if sel_key == "cnn" else float(ref_p_abn[i])
        base_p = float(ref_p_abn[i]) if sel_key == "cnn" else float(sel_p_abn[i])
        rows.append(
            {
                "Record": test_records[int(rec_idx_sub[i])],
                "Time (s)": round(sample_idx / float(SAMPLING_RATE_HZ), 2),
                "Symbol": sym_vocab[int(sym_idx_sub[i])],
                "True Class": CLASSES[t_cls],
                "Predicted": CLASSES[p_cls],
                "CNN P(abn)": round(cnn_p, 4),
                "Baseline P(abn)": round(base_p, 4),
                "Ref Pred": CLASSES[r_cls],
                "Outcome": _outcome_label(t_cls, p_cls),
            }
        )
    return rows


def _build_exemplars_payload(
    bundle: dict[str, Any],
    sel_key: str,
    thr: float,
    record: str,
    target_class: str,
) -> list[dict[str, Any]]:
    ex_meta: list[dict[str, Any]] = bundle["waveforms"]["exemplars"]
    windows_mv: np.ndarray = bundle["exemplars_npz"]["windows_mv"]
    preds = bundle["preds"]
    sel_probs_all = preds["cnn_probs"] if sel_key == "cnn" else preds["baseline_probs"]

    selected: list[tuple[int, dict[str, Any]]] = []
    for pos, meta in enumerate(ex_meta):
        if record != "all" and meta["record"] != record:
            continue
        if target_class != "all" and meta["true_class"] != target_class:
            continue
        selected.append((pos, meta))

    if len(selected) > MAX_EXEMPLARS_RETURNED:
        step = max(1, len(selected) // MAX_EXEMPLARS_RETURNED)
        selected = selected[::step][:MAX_EXEMPLARS_RETURNED]

    out: list[dict[str, Any]] = []
    for pos, meta in selected:
        t_row = int(meta["test_row_idx"])
        probs = sel_probs_all[t_row : t_row + 1]
        pred_idx = int(predict_with_abnormal_threshold(probs, thr)[0])
        true_idx = CLASS_TO_IDX[meta["true_class"]]
        p_abn = float(np.clip(1.0 - probs[0, 0], 0.0, 1.0))
        out.append(
            {
                "record": meta["record"],
                "sample_index": meta["sample_index"],
                "time_sec": meta["time_sec"],
                "true_class": meta["true_class"],
                "true_symbol": meta["true_symbol"],
                "pred_class": CLASSES[pred_idx],
                "pred_abnormal_prob": round(p_abn, 4),
                "outcome": _outcome_label(true_idx, pred_idx),
                "unit": "mV",
                "sampling_rate_hz": SAMPLING_RATE_HZ,
                "samples": [round(float(v), 3) for v in windows_mv[pos].tolist()],
            }
        )
    return out


def analyze(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run offline evaluation, waveform comparison, and evidence slicing for given controls."""
    cfg = _normalize_params(params)
    bundle = _load_bundle()
    summary = bundle["summary"]
    waveforms = bundle["waveforms"]
    preds = bundle["preds"]

    test_records: list[str] = summary["test_records"]
    sym_vocab: list[str] = summary["symbol_vocab"]
    y_all: np.ndarray = preds["y_true"].astype(np.int64)
    rec_idx_all: np.ndarray = preds["record_idx"].astype(np.int64)
    sym_idx_all: np.ndarray = preds["symbol_idx"].astype(np.int64)
    samp_all: np.ndarray = preds["sample_index"].astype(np.int64)
    cnn_probs_all: np.ndarray = preds["cnn_probs"].astype(np.float32)
    base_probs_all: np.ndarray = preds["baseline_probs"].astype(np.float32)

    sel_key = cfg["model"]
    thr = cfg["abnormal_threshold"]
    target_class = cfg["target_class"]
    view = cfg["view"]
    record = cfg["record"]

    sel_probs_all = cnn_probs_all if sel_key == "cnn" else base_probs_all
    ref_probs_all = base_probs_all if sel_key == "cnn" else cnn_probs_all
    sel_name = "1D CNN" if sel_key == "cnn" else "Linear baseline"
    ref_name = "baseline" if sel_key == "cnn" else "1D CNN"

    if record == "all":
        mask = np.ones(len(y_all), dtype=bool)
    else:
        r_idx = test_records.index(record)
        mask = rec_idx_all == r_idx

    y_sub = y_all[mask]
    rec_idx_sub = rec_idx_all[mask]
    sym_idx_sub = sym_idx_all[mask]
    samp_sub = samp_all[mask]
    sel_probs_sub = sel_probs_all[mask]
    ref_probs_sub = ref_probs_all[mask]

    sel_pred_sub = predict_with_abnormal_threshold(sel_probs_sub, thr)
    ref_pred_sub = predict_with_abnormal_threshold(ref_probs_sub, thr)

    sel_bin = binary_abnormal_metrics(y_sub, sel_probs_sub, threshold=thr)
    ref_bin = binary_abnormal_metrics(y_sub, ref_probs_sub, threshold=thr)
    sel_mc = multiclass_report(y_sub, sel_pred_sub)
    ref_mc = multiclass_report(y_sub, ref_pred_sub)

    # Target-class recall KPI (defaults to Ventricular V when target_class == "all")
    focus_code = "V" if target_class == "all" else target_class
    focus_idx = CLASS_TO_IDX[focus_code]
    focus_sel = sel_mc["per_class"][focus_idx]
    focus_ref = ref_mc["per_class"][focus_idx]

    other_recalls = ", ".join(
        f"{pc['class_code']} {pc['recall_pct']:.1f}%"
        if pc["recall_pct"] is not None
        else f"{pc['class_code']} n/a"
        for pc in sel_mc["per_class"]
        if pc["class_code"] != focus_code
    )

    sens_detail = (
        f"{sel_bin['tp']:,}/{sel_bin['positives']:,} abnormal flagged; "
        f"vs {ref_name} {ref_bin['sensitivity_pct']}% "
        f"({_diff_pp(sel_bin['sensitivity_pct'], ref_bin['sensitivity_pct'])}) at thr={thr:.2f}"
        if sel_bin["positives"] > 0
        else "No abnormal beats in selected recording."
    )
    prec_detail = (
        f"{sel_bin['tp']:,}/{sel_bin['tp'] + sel_bin['fp']:,} alerts true; "
        f"vs {ref_name} {ref_bin['precision_pct']}% "
        f"({_diff_pp(sel_bin['precision_pct'], ref_bin['precision_pct'])}); "
        f"N false-alarm {sel_bin['false_alarm_rate_pct']}%"
        if sel_bin["precision_pct"] is not None
        else f"0 beats flagged above thr={thr:.2f}."
    )
    macro_detail = (
        f"{sel_mc['classes_present']}-class mean F1 ({sel_mc['total']:,} beats); "
        f"vs {ref_name} {ref_mc['macro_f1_pct']}% "
        f"({_diff_pp(sel_mc['macro_f1_pct'], ref_mc['macro_f1_pct'])}); "
        f"AUROC {sel_bin['auroc']}"
    )
    focus_diff = _diff_pp(focus_sel["recall_pct"], focus_ref["recall_pct"])
    focus_detail = (
        f"n={focus_sel['support']:,} {focus_code} beats; vs {ref_name} "
        f"{focus_ref['recall_pct']}% ({focus_diff}); "
        f"{other_recalls}"
        if focus_sel["support"] > 0
        else f"0 {focus_code} beats in selected recording; {other_recalls}"
    )

    metrics = [
        {
            "label": "Abnormal Sensitivity",
            "value": sel_bin["sensitivity_pct"],
            "unit": "%",
            "detail": sens_detail,
        },
        {
            "label": "Abnormal Precision",
            "value": sel_bin["precision_pct"],
            "unit": "%",
            "detail": prec_detail,
        },
        {
            "label": "Macro-F1",
            "value": sel_mc["macro_f1_pct"],
            "unit": "%",
            "detail": macro_detail,
        },
        {
            "label": f"{focus_code} Class Recall",
            "value": focus_sel["recall_pct"],
            "unit": "%",
            "detail": focus_detail,
        },
    ]

    if view == "waveform":
        chart = _build_waveform_chart(waveforms, record, target_class)
    elif view == "threshold":
        chart = _build_threshold_chart(y_sub, sel_probs_sub, sel_name, record)
    else:
        chart = _build_records_chart(
            y_all, rec_idx_all, sel_probs_all, ref_probs_all, test_records, sel_key, thr
        )

    rows = _build_evidence_rows(
        y_sub,
        rec_idx_sub,
        sym_idx_sub,
        samp_sub,
        sel_probs_sub,
        ref_probs_sub,
        test_records,
        sym_vocab,
        sel_key,
        target_class,
        thr,
    )

    per_class_table = []
    for pc_s, pc_r in zip(sel_mc["per_class"], ref_mc["per_class"], strict=True):
        per_class_table.append(
            {
                **pc_s,
                "baseline_recall_pct": pc_r["recall_pct"]
                if sel_key == "cnn"
                else pc_s["recall_pct"],
                "baseline_f1_pct": pc_r["f1_pct"] if sel_key == "cnn" else pc_s["f1_pct"],
                "cnn_recall_pct": pc_s["recall_pct"] if sel_key == "cnn" else pc_r["recall_pct"],
                "cnn_f1_pct": pc_s["f1_pct"] if sel_key == "cnn" else pc_r["f1_pct"],
            }
        )

    exclusions = summary["exclusions"]
    empty_reason = ""
    if not rows:
        empty_reason = f" No {target_class} beats exist in record {record}."

    note = (
        f"Research only (not diagnostic). {sel_name} evaluated offline on "
        f"{'all 21 unseen recordings' if record == 'all' else f'unseen record {record}'} "
        f"({sel_mc['total']:,} beats, mV waveforms at 360 Hz, 0.5-40 Hz bandpass). "
        f"Excluded: paced records {', '.join(exclusions['paced_records'])}, "
        f"{exclusions['q_unclassifiable_beats_excluded']} Q beats, and "
        f"{exclusions['boundary_window_beats_excluded']} boundary-clipped beats. "
        f"Records 201 and 202 are co-located in train to prevent same-patient leakage."
        f"{empty_reason}"
    )

    # Compact per-record summary for optional UI tables
    record_metrics = []
    for i, rec in enumerate(test_records):
        rmask = rec_idx_all == i
        rb = binary_abnormal_metrics(y_all[rmask], sel_probs_all[rmask], threshold=thr)
        record_metrics.append(
            {
                "record": rec,
                "total_beats": rb["total"],
                "abnormal_beats": rb["positives"],
                "sensitivity_pct": rb["sensitivity_pct"],
                "precision_pct": rb["precision_pct"],
                "specificity_pct": rb["specificity_pct"],
                "abnormal_prevalence_pct": safe_pct(rb["positives"], rb["total"], 2),
            }
        )

    extra = {
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "window_samples": WINDOW_SAMPLES,
        "pre_peak_samples": waveforms["pre_peak_samples"],
        "post_peak_samples": waveforms["post_peak_samples"],
        "time_ms": waveforms["time_ms"],
        "amplitude_unit": waveforms["amplitude_unit"],
        "filter_band_hz": waveforms["filter_band_hz"],
        "waveforms": {
            "class_averages": waveforms["class_averages"],
            "exemplars": _build_exemplars_payload(bundle, sel_key, thr, record, target_class),
        },
        "per_class_metrics": per_class_table,
        "confusion_matrix": {
            "labels": list(CLASSES),
            "matrix": sel_mc["confusion_matrix"],
        },
        "binary_confusion": {
            "tp": sel_bin["tp"],
            "fp": sel_bin["fp"],
            "tn": sel_bin["tn"],
            "fn": sel_bin["fn"],
            "threshold": thr,
            "auroc": sel_bin["auroc"],
            "pr_auc": sel_bin["pr_auc"],
            "brier": sel_bin["brier"],
        },
        "record_metrics": record_metrics,
        "split_summary": exclusions["split_integrity"],
        "exclusions": {
            "paced_records": exclusions["paced_records"],
            "non_beat_annotations_ignored": exclusions["non_beat_annotations_ignored"],
            "q_unclassifiable_beats_excluded": exclusions["q_unclassifiable_beats_excluded"],
            "boundary_window_beats_excluded": exclusions["boundary_window_beats_excluded"],
        },
        "model_comparison": {
            "selected_model": sel_key,
            "cnn_params": summary["training"]["cnn_parameters"],
            "cnn_best_epoch": summary["training"]["cnn_best_epoch"],
            "cnn_at_threshold": {
                "abnormal_sensitivity_pct": sel_bin["sensitivity_pct"]
                if sel_key == "cnn"
                else ref_bin["sensitivity_pct"],
                "abnormal_precision_pct": sel_bin["precision_pct"]
                if sel_key == "cnn"
                else ref_bin["precision_pct"],
                "macro_f1_pct": sel_mc["macro_f1_pct"]
                if sel_key == "cnn"
                else ref_mc["macro_f1_pct"],
                "auroc": sel_bin["auroc"] if sel_key == "cnn" else ref_bin["auroc"],
            },
            "baseline_at_threshold": {
                "abnormal_sensitivity_pct": ref_bin["sensitivity_pct"]
                if sel_key == "cnn"
                else sel_bin["sensitivity_pct"],
                "abnormal_precision_pct": ref_bin["precision_pct"]
                if sel_key == "cnn"
                else sel_bin["precision_pct"],
                "macro_f1_pct": ref_mc["macro_f1_pct"]
                if sel_key == "cnn"
                else sel_mc["macro_f1_pct"],
                "auroc": ref_bin["auroc"] if sel_key == "cnn" else sel_bin["auroc"],
            },
        },
        "research_disclaimer": RESEARCH_DISCLAIMER,
    }

    return {
        "metrics": metrics,
        "chart": chart,
        "rows": rows,
        "note": note,
        "extra": extra,
    }
