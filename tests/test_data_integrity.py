"""Tests for MIT-BIH split integrity, leakage prevention, signal processing, and downloader."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest

from engine.constants import (
    ALL_MITDB_RECORDS,
    PACED_RECORDS,
    SAME_PATIENT_PAIR,
    TEST_RECORDS,
    TRAIN_RECORDS,
    VAL_RECORDS,
    WINDOW_SAMPLES,
    record_to_patient,
)
from engine.data import (
    bandpass_filter,
    download_file_with_retry,
    extract_summary_features,
    normalize_window,
    parse_sha256sums,
    select_mlii_channel,
    verify_split_integrity,
)


def test_split_integrity_and_201_202_same_patient() -> None:
    report = verify_split_integrity()
    assert report["patient_overlap"] == 0
    assert report["pair_201_202_split"] in {"train", "val", "test"}
    assert report["excluded_paced_records"] == PACED_RECORDS

    r201, r202 = SAME_PATIENT_PAIR
    assert record_to_patient(r201) == record_to_patient(r202)
    assert r201 in TRAIN_RECORDS and r202 in TRAIN_RECORDS
    assert r201 not in TEST_RECORDS and r202 not in TEST_RECORDS
    assert r201 not in VAL_RECORDS and r202 not in VAL_RECORDS

    # All 48 MIT-BIH records strictly partitioned with paced excluded.
    all_assigned = set(TRAIN_RECORDS) | set(VAL_RECORDS) | set(TEST_RECORDS) | set(PACED_RECORDS)
    assert all_assigned == set(ALL_MITDB_RECORDS)
    assert len(all_assigned) == 48


def test_select_mlii_channel_handles_record_114_order() -> None:
    idx, name = select_mlii_channel(["V5", "MLII"])
    assert idx == 1 and name == "MLII"

    idx0, name0 = select_mlii_channel(["MLII", "V1"])
    assert idx0 == 0 and name0 == "MLII"

    fallback_idx, fallback_name = select_mlii_channel(["V2", "V5"])
    assert fallback_idx == 0 and fallback_name == "V2"


def test_bandpass_filter_removes_dc_and_preserves_band() -> None:
    fs = 360
    t = np.arange(fs * 4, dtype=np.float64) / fs
    dc_offset = 2.5
    drift = 0.8 * np.sin(2 * np.pi * 0.1 * t)
    cardiac = 1.0 * np.sin(2 * np.pi * 8.0 * t)
    hf_noise = 0.5 * np.sin(2 * np.pi * 90.0 * t)

    filtered = bandpass_filter(dc_offset + drift + cardiac + hf_noise, fs=fs)
    assert filtered.dtype == np.float32
    assert np.all(np.isfinite(filtered))
    # DC offset removed, 8 Hz signal retained in interior
    mid = filtered[fs : fs * 3]
    assert abs(float(np.mean(mid))) < 0.05
    assert 0.55 < float(np.std(mid)) < 0.85


def test_normalize_window_handles_flat_and_normal_signals() -> None:
    flat = np.full(WINDOW_SAMPLES, 3.14, dtype=np.float32)
    z_flat = normalize_window(flat)
    assert np.all(z_flat == 0.0)
    assert np.all(np.isfinite(z_flat))

    sig = np.linspace(-2.0, 4.0, WINDOW_SAMPLES, dtype=np.float32)
    z_sig = normalize_window(sig)
    assert abs(float(np.mean(z_sig))) < 1e-5
    assert abs(float(np.std(z_sig)) - 1.0) < 1e-4


def test_extract_summary_features_shape_and_rr_ratios() -> None:
    rng = np.random.default_rng(7)
    wins = rng.normal(0.0, 0.4, size=(5, WINDOW_SAMPLES)).astype(np.float32)
    pre_rr = np.array([0.4, 0.8, 0.8, 0.6, 1.0], dtype=np.float32)
    post_rr = np.array([1.2, 0.8, 0.8, 0.9, 0.7], dtype=np.float32)
    loc_rr = np.array([0.8, 0.8, 0.8, 0.8, 0.8], dtype=np.float32)
    feats = extract_summary_features(wins, pre_rr, post_rr, loc_rr)
    assert feats.shape == (5, 12)
    assert np.all(np.isfinite(feats))
    # pre_rr_ratio is column 9
    assert np.isclose(feats[0, 9], 0.5, atol=1e-4)
    assert np.isclose(feats[0, 10], 1.5, atol=1e-4)


def test_parse_sha256sums() -> None:
    digest = "a" * 64
    text = f"# comment\n{digest}  ./100.hea\n{'b' * 64} 100.dat\ninvalid line\n"
    parsed = parse_sha256sums(text)
    assert parsed == {"100.hea": digest, "100.dat": "b" * 64}


def test_download_file_with_retry_recovers_and_verifies_sha256(tmp_path: Path) -> None:
    import hashlib

    payload = b"hello-mitdb-waveform"
    expected_sha = hashlib.sha256(payload).hexdigest()
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, content=b"temporary error")
        return httpx.Response(200, content=payload)

    dest = tmp_path / "sample.hea"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = download_file_with_retry(
            client,
            "https://example.test/sample.hea",
            dest,
            expected_sha256=expected_sha,
            max_retries=3,
            backoff_base=0.0,
        )
    assert out == dest
    assert attempts["count"] == 2
    assert dest.read_bytes() == payload

    # Corrupted SHA-256 must fail cleanly and leave no .part file
    bad_dest = tmp_path / "bad.hea"
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=payload))
        ) as client,
        pytest.raises(RuntimeError, match="SHA-256 mismatch"),
    ):
        download_file_with_retry(
            client,
            "https://example.test/bad.hea",
            bad_dest,
            expected_sha256="0" * 64,
            max_retries=1,
            backoff_base=0.0,
        )
    assert not bad_dest.exists()
    assert not bad_dest.with_suffix(".hea.part").exists()
