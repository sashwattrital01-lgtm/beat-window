"""Contract, determinism, parameter validation, and offline artifact tests for engine."""

from __future__ import annotations

import json
import math

import pytest

import engine
from engine.constants import ARTIFACTS_DIR, SAMPLING_RATE_HZ, WINDOW_SAMPLES


def _canonical_json(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False)


def test_catalog_contract() -> None:
    cat = engine.catalog()
    for key in ("title", "description", "source", "source_url", "snapshot", "methods", "controls"):
        assert cat[key], f"Missing or empty catalog key: {key}"
    assert cat["source_url"].startswith("https://")
    assert isinstance(cat["methods"], list)
    controls = cat["controls"]
    assert 3 <= len(controls) <= 6
    keys = [c["key"] for c in controls]
    assert len(keys) == len(set(keys))
    for c in controls:
        if c["type"] == "select":
            opts = [o["value"] for o in c["options"]]
            assert c["default"] in opts
            assert all(isinstance(v, str) for v in opts)
        elif c["type"] == "range":
            assert c["min"] <= c["default"] <= c["max"]
            assert c["step"] > 0
        else:
            raise AssertionError(f"Unexpected control type: {c}")


def test_default_analyze_deterministic_and_valid_schema() -> None:
    cat = engine.catalog()
    defaults = {c["key"]: c["default"] for c in cat["controls"]}
    r1 = engine.analyze({})
    r2 = engine.analyze(defaults)
    assert _canonical_json(r1) == _canonical_json(r2)

    assert len(r1["metrics"]) == 4
    for m in r1["metrics"]:
        assert isinstance(m["label"], str) and m["label"]
        assert m["value"] is None or (
            isinstance(m["value"], (int, float)) and math.isfinite(m["value"])
        )
        if m["unit"] == "%" and m["value"] is not None:
            assert 0.0 <= m["value"] <= 100.0
        assert isinstance(m["detail"], str) and m["detail"]

    chart = r1["chart"]
    assert 12 <= len(chart["points"]) <= 500
    assert chart["unit"] == "mV"
    assert isinstance(chart["a"], str) and isinstance(chart["b"], str)

    rows = r1["rows"]
    assert len(rows) > 0
    row_keys = set(rows[0].keys())
    for row in rows:
        assert set(row.keys()) == row_keys
        assert all(v is None or type(v) in (str, int, float, bool) for v in row.values())

    assert "Research only" in r1["note"]
    assert "201" in r1["note"] and "202" in r1["note"]


def test_extra_waveform_schema_and_provenance() -> None:
    res = engine.analyze({})
    extra = res["extra"]
    assert extra["sampling_rate_hz"] == SAMPLING_RATE_HZ
    assert extra["window_samples"] == WINDOW_SAMPLES
    assert len(extra["time_ms"]) == WINDOW_SAMPLES
    assert extra["amplitude_unit"] == "mV"

    class_avg = extra["waveforms"]["class_averages"]
    assert set(class_avg.keys()) == {"N", "S", "V", "F"}
    for code, entry in class_avg.items():
        assert entry["count"] > 0, f"Expected test support for {code}"
        assert len(entry["mean_mv"]) == WINDOW_SAMPLES
        assert len(entry["p25_mv"]) == WINDOW_SAMPLES
        assert len(entry["p75_mv"]) == WINDOW_SAMPLES

    exemplars = extra["waveforms"]["exemplars"]
    assert len(exemplars) > 0
    for ex in exemplars:
        assert ex["sampling_rate_hz"] == SAMPLING_RATE_HZ
        assert ex["unit"] == "mV"
        assert len(ex["samples"]) == WINDOW_SAMPLES
        assert ex["true_class"] in {"N", "S", "V", "F"}
        assert ex["pred_class"] in {"N", "S", "V", "F"}
        assert ex["outcome"] in {"TP", "FP", "TN", "FN"}

    split = extra["split_summary"]
    assert split["patient_overlap"] == 0
    assert split["pair_201_202_split"] == "train"
    assert split["excluded_paced_records"] == ["102", "104", "107", "217"]


def test_controls_change_outcomes_and_views() -> None:
    low = engine.analyze({"abnormal_threshold": 0.15})
    high = engine.analyze({"abnormal_threshold": 0.85})
    assert low["metrics"][0]["value"] >= high["metrics"][0]["value"]
    assert low["extra"]["binary_confusion"]["fn"] <= high["extra"]["binary_confusion"]["fn"]

    cnn = engine.analyze({"model": "cnn"})
    base = engine.analyze({"model": "baseline"})
    assert cnn["metrics"] != base["metrics"]

    thr_view = engine.analyze({"view": "threshold"})
    assert thr_view["chart"]["unit"] == "%"
    assert 12 <= len(thr_view["chart"]["points"]) <= 500

    rec_view = engine.analyze({"view": "records"})
    assert rec_view["chart"]["unit"] == "%"
    assert len(rec_view["chart"]["points"]) == 21

    v_only = engine.analyze({"target_class": "V"})
    assert v_only["metrics"][3]["label"] == "V Class Recall"
    assert all(r["True Class"] == "V" for r in v_only["rows"])


def test_invalid_parameters_and_empty_record_class() -> None:
    with pytest.raises(ValueError, match="Unknown parameter"):
        engine.analyze({"not_a_real_key": 123})
    with pytest.raises(ValueError, match="Invalid model"):
        engine.analyze({"model": "transformer"})
    with pytest.raises(ValueError, match="abnormal_threshold"):
        engine.analyze({"abnormal_threshold": 0.99})
    with pytest.raises(ValueError, match="Invalid target_class"):
        engine.analyze({"target_class": "X"})
    with pytest.raises(ValueError, match="Invalid view"):
        engine.analyze({"view": "pie"})
    # Paced record 102 and train record 201 must not be exposed as held-out test records.
    with pytest.raises(ValueError, match="Invalid held-out record"):
        engine.analyze({"record": "102"})
    with pytest.raises(ValueError, match="Invalid held-out record"):
        engine.analyze({"record": "201"})

    # Record 103 has 0 V beats in MIT-BIH: should return graceful empty rows + null recall.
    empty_v = engine.analyze({"record": "103", "target_class": "V"})
    assert empty_v["rows"] == []
    assert empty_v["metrics"][3]["value"] is None
    assert "No V beats exist" in empty_v["note"]


def test_artifacts_are_compact_for_offline_distribution() -> None:
    total_bytes = sum(p.stat().st_size for p in ARTIFACTS_DIR.iterdir() if p.is_file())
    assert total_bytes < 5 * 1024 * 1024, f"Artifacts too large: {total_bytes} bytes"
