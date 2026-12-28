"""PhysioNet MIT-BIH Arrhythmia download, validation, preprocessing, and dataset builder."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt

from engine.constants import (
    AAMI_SYMBOL_MAP,
    ALL_MITDB_RECORDS,
    CLASS_TO_IDX,
    FILTER_HIGH_HZ,
    FILTER_LOW_HZ,
    FILTER_ORDER,
    MITDB_FILES_URL,
    PACED_RECORDS,
    POST_PEAK_SAMPLES,
    PRE_PEAK_SAMPLES,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SAMPLING_RATE_HZ,
    TEST_RECORDS,
    TRAIN_RECORDS,
    VAL_RECORDS,
    WINDOW_SAMPLES,
    record_to_patient,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def portable_cache_path(raw_dir: Path) -> str:
    """Describe a cache path without recording machine-specific absolute paths."""
    try:
        return raw_dir.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return "external cache (path omitted)"


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse PhysioNet SHA256SUMS.txt into {filename: hex_digest}."""
    sums: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            digest = parts[0].lower()
            name = parts[-1].lstrip("./")
            if len(digest) == 64:
                sums[name] = digest
    return sums


def download_file_with_retry(
    client: httpx.Client,
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    max_retries: int = 4,
    backoff_base: float = 1.0,
) -> Path:
    """Download a single file atomically via .part with retry, timeout, and optional SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (
        dest.exists()
        and dest.stat().st_size > 0
        and (expected_sha256 is None or _sha256_file(dest) == expected_sha256.lower())
    ):
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                hasher = hashlib.sha256()
                written = 0
                with part.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        hasher.update(chunk)
                        written += len(chunk)
                if written == 0:
                    raise ValueError(f"Empty response for {url}")
                if expected_sha256 is not None:
                    actual = hasher.hexdigest()
                    if actual != expected_sha256.lower():
                        raise ValueError(
                            f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, "
                            f"got {actual}"
                        )
            part.replace(dest)
            return dest
        except (httpx.HTTPError, ValueError, OSError) as exc:
            last_exc = exc
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(backoff_base * (2 ** (attempt - 1)))
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_exc}")


def download_mitdb(
    raw_dir: Path = RAW_DATA_DIR,
    records: list[str] | None = None,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Download and SHA-256-validate MIT-BIH Arrhythmia Database files from PhysioNet."""
    target_records = list(records) if records is not None else list(ALL_MITDB_RECORDS)
    raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "beat-window-research/0.1 (MIT-BIH offline analysis)"}

    with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers=headers) as client:
        sums_path = download_file_with_retry(
            client, f"{MITDB_FILES_URL}SHA256SUMS.txt", raw_dir / "SHA256SUMS.txt"
        )
        records_path = download_file_with_retry(
            client, f"{MITDB_FILES_URL}RECORDS", raw_dir / "RECORDS"
        )
        sums = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
        remote_records = [
            r.strip() for r in records_path.read_text(encoding="utf-8").splitlines() if r.strip()
        ]

        missing_from_remote = sorted(set(target_records) - set(remote_records))
        if missing_from_remote:
            raise ValueError(f"Records missing from PhysioNet RECORDS file: {missing_from_remote}")

        downloaded_files = 0
        for rec in target_records:
            for ext in (".hea", ".dat", ".atr"):
                fname = f"{rec}{ext}"
                expected = sums.get(fname)
                dest = raw_dir / fname
                existed = dest.exists() and (expected is None or _sha256_file(dest) == expected)
                download_file_with_retry(
                    client,
                    f"{MITDB_FILES_URL}{fname}",
                    dest,
                    expected_sha256=expected,
                )
                if not existed:
                    downloaded_files += 1

    return {
        "raw_dir": portable_cache_path(raw_dir),
        "records_verified": len(target_records),
        "files_downloaded": downloaded_files,
        "sha256_entries": len(sums),
    }


def bandpass_filter(
    signal: np.ndarray,
    fs: int = SAMPLING_RATE_HZ,
    low_hz: float = FILTER_LOW_HZ,
    high_hz: float = FILTER_HIGH_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter for baseline-wander and noise attenuation."""
    nyquist = 0.5 * fs
    sos = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal.astype(np.float64)).astype(np.float32)


def select_mlii_channel(sig_names: list[str]) -> tuple[int, str]:
    """Select the MLII lead index (record 114 stores MLII in channel 1 rather than 0)."""
    normalized = [name.strip().upper() for name in sig_names]
    if "MLII" in normalized:
        idx = normalized.index("MLII")
        return idx, sig_names[idx]
    return 0, sig_names[0]


def normalize_window(window_mv: np.ndarray) -> np.ndarray:
    """Per-beat z-score normalization (zero cross-beat or cross-patient leakage)."""
    mean = float(np.mean(window_mv))
    std = float(np.std(window_mv))
    if std < 1e-6:
        return np.zeros_like(window_mv, dtype=np.float32)
    return ((window_mv - mean) / std).astype(np.float32)


def extract_summary_features(
    windows_mv: np.ndarray,
    pre_rr_sec: np.ndarray,
    post_rr_sec: np.ndarray,
    local_rr_mean_sec: np.ndarray,
) -> np.ndarray:
    """Extract compact, interpretable morphological + RR-interval features for linear baseline."""
    n = windows_mv.shape[0]
    if n == 0:
        return np.zeros((0, 12), dtype=np.float32)

    eps = 1e-6
    r_idx = PRE_PEAK_SAMPLES
    # QRS region around the annotation peak (-15 to +15 samples = +-42 ms)
    qrs = windows_mv[:, r_idx - 15 : r_idx + 15]
    pre_qrs = windows_mv[:, r_idx - 70 : r_idx - 20]
    post_qrs = windows_mv[:, r_idx + 20 : r_idx + 100]

    r_amp = windows_mv[:, r_idx]
    qrs_max = np.max(qrs, axis=1)
    qrs_min = np.min(qrs, axis=1)
    qrs_p2p = qrs_max - qrs_min
    qrs_energy = np.sqrt(np.mean(qrs * qrs, axis=1) + eps)
    win_std = np.std(windows_mv, axis=1)
    pre_std = np.std(pre_qrs, axis=1)
    post_mean = np.mean(post_qrs, axis=1)

    # Window skewness
    centered = windows_mv - np.mean(windows_mv, axis=1, keepdims=True)
    skew = np.mean(centered**3, axis=1) / ((win_std + eps) ** 3)

    pre_rr_ratio = pre_rr_sec / np.maximum(local_rr_mean_sec, 0.2)
    post_rr_ratio = post_rr_sec / np.maximum(local_rr_mean_sec, 0.2)
    rr_diff_ratio = (post_rr_sec - pre_rr_sec) / np.maximum(local_rr_mean_sec, 0.2)

    features = np.column_stack(
        [
            r_amp,
            qrs_min,
            qrs_p2p,
            qrs_energy,
            win_std,
            pre_std,
            post_mean,
            skew,
            pre_rr_sec,
            pre_rr_ratio,
            post_rr_ratio,
            rr_diff_ratio,
        ]
    )
    return features.astype(np.float32)


BASELINE_FEATURE_NAMES = [
    "r_amp_mv",
    "qrs_min_mv",
    "qrs_p2p_mv",
    "qrs_rms_mv",
    "window_std_mv",
    "pre_qrs_std_mv",
    "st_t_mean_mv",
    "window_skew",
    "pre_rr_sec",
    "pre_rr_ratio",
    "post_rr_ratio",
    "rr_asymmetry",
]


@dataclass
class BeatDataset:
    windows_mv: np.ndarray  # (N, WINDOW_SAMPLES) float32 bandpass-filtered mV
    windows_z: np.ndarray  # (N, WINDOW_SAMPLES) float32 per-beat z-scored
    features: np.ndarray  # (N, 12) float32 morphological + RR features
    labels: np.ndarray  # (N,) int64 class index in 0..3 (N, S, V, F)
    symbols: list[str]  # original MIT-BIH symbol
    record_ids: list[str]
    patient_ids: list[str]
    sample_indices: np.ndarray  # (N,) int64 R-peak sample index in recording
    splits: list[str]  # "train" | "val" | "test"
    record_stats: list[dict[str, Any]]
    exclusions: dict[str, Any]
    header_metadata: dict[str, dict[str, Any]]


def _split_for_record(record_id: str) -> str:
    if record_id in TRAIN_RECORDS:
        return "train"
    if record_id in VAL_RECORDS:
        return "val"
    if record_id in TEST_RECORDS:
        return "test"
    raise ValueError(f"Record {record_id} is not assigned to train/val/test")


def verify_split_integrity() -> dict[str, Any]:
    """Verify zero patient overlap across train/val/test and 201/202 co-location."""
    train_set, val_set, test_set = set(TRAIN_RECORDS), set(VAL_RECORDS), set(TEST_RECORDS)
    paced_set = set(PACED_RECORDS)

    assert not (train_set & val_set), "Train/val record overlap"
    assert not (train_set & test_set), "Train/test record overlap"
    assert not (val_set & test_set), "Val/test record overlap"
    assert not ((train_set | val_set | test_set) & paced_set), "Paced record leaked into split"
    assert (train_set | val_set | test_set | paced_set) == set(ALL_MITDB_RECORDS), (
        "Split does not partition all 48 MIT-BIH records"
    )

    train_p = {record_to_patient(r) for r in TRAIN_RECORDS}
    val_p = {record_to_patient(r) for r in VAL_RECORDS}
    test_p = {record_to_patient(r) for r in TEST_RECORDS}
    overlap = (train_p & val_p) | (train_p & test_p) | (val_p & test_p)
    assert not overlap, f"Patient overlap detected: {overlap}"

    s201, s202 = _split_for_record("201"), _split_for_record("202")
    assert s201 == s202, f"Records 201 ({s201}) and 202 ({s202}) must share the same split"

    return {
        "strategy": "Patient-disjoint DS1+/DS2- (de Chazal 2004 with 202 moved into train pool)",
        "train_records": len(TRAIN_RECORDS),
        "val_records": len(VAL_RECORDS),
        "test_records": len(TEST_RECORDS),
        "train_patients": len(train_p),
        "val_patients": len(val_p),
        "test_patients": len(test_p),
        "patient_overlap": 0,
        "pair_201_202_split": s201,
        "excluded_paced_records": list(PACED_RECORDS),
    }


def load_mitdb_dataset(raw_dir: Path = RAW_DATA_DIR) -> BeatDataset:
    """Load, filter, window, and split all non-paced MIT-BIH records from raw_dir."""
    split_check = verify_split_integrity()
    usable_records = sorted(TRAIN_RECORDS + VAL_RECORDS + TEST_RECORDS)

    all_windows_mv: list[np.ndarray] = []
    all_windows_z: list[np.ndarray] = []
    all_features: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_symbols: list[str] = []
    all_record_ids: list[str] = []
    all_patient_ids: list[str] = []
    all_sample_indices: list[np.ndarray] = []
    all_splits: list[str] = []

    record_stats: list[dict[str, Any]] = []
    header_metadata: dict[str, dict[str, Any]] = {}
    excluded_non_beat = 0
    excluded_q_beats = 0
    excluded_boundary = 0
    excluded_non_finite = 0
    symbol_counts: dict[str, int] = {}

    for rec_id in usable_records:
        rec_path = str(raw_dir / rec_id)
        record = wfdb.rdrecord(rec_path)
        annotation = wfdb.rdann(rec_path, "atr")

        if record.fs != SAMPLING_RATE_HZ:
            raise ValueError(f"Record {rec_id} has fs={record.fs}, expected {SAMPLING_RATE_HZ}")

        ch_idx, ch_name = select_mlii_channel(list(record.sig_name))
        sig_raw = record.p_signal[:, ch_idx].astype(np.float64)
        if not np.all(np.isfinite(sig_raw)):
            bad = int(np.sum(~np.isfinite(sig_raw)))
            sig_raw = np.nan_to_num(sig_raw, nan=0.0, posinf=0.0, neginf=0.0)
            excluded_non_finite += bad
        sig_filt = bandpass_filter(sig_raw, fs=SAMPLING_RATE_HZ)

        header_metadata[rec_id] = {
            "channels": list(record.sig_name),
            "selected_channel": ch_name,
            "selected_channel_idx": ch_idx,
            "sig_len": int(record.sig_len),
            "duration_sec": round(float(record.sig_len) / SAMPLING_RATE_HZ, 1),
            "comments": list(record.comments) if record.comments else [],
        }

        # Filter to beat annotations first so RR intervals are computed on consecutive beats.
        beat_positions: list[int] = []
        beat_syms: list[str] = []
        beat_classes: list[str] = []
        rec_q_excluded = 0
        rec_boundary_excluded = 0
        rec_non_beat = 0
        for sample, sym in zip(annotation.sample, annotation.symbol, strict=True):
            aami = AAMI_SYMBOL_MAP.get(sym)
            if aami is None:
                rec_non_beat += 1
                continue
            beat_positions.append(int(sample))
            beat_syms.append(sym)
            beat_classes.append(aami)
            symbol_counts[sym] = symbol_counts.get(sym, 0) + 1

        excluded_non_beat += rec_non_beat
        positions_arr = np.asarray(beat_positions, dtype=np.int64)
        n_beats = len(positions_arr)
        pre_rr = np.empty(n_beats, dtype=np.float32)
        post_rr = np.empty(n_beats, dtype=np.float32)
        local_rr = np.empty(n_beats, dtype=np.float32)

        rr_sec = (
            np.diff(positions_arr) / float(SAMPLING_RATE_HZ) if n_beats > 1 else np.array([0.8])
        )
        median_rr = float(np.median(rr_sec)) if len(rr_sec) else 0.8
        for i in range(n_beats):
            pre_rr[i] = float(rr_sec[i - 1]) if i > 0 else median_rr
            post_rr[i] = float(rr_sec[i]) if i < n_beats - 1 else median_rr
            lo = max(0, i - 10)
            hi = min(len(rr_sec), i)
            local_rr[i] = float(np.median(rr_sec[lo:hi])) if hi > lo else median_rr

        rec_win_mv: list[np.ndarray] = []
        rec_win_z: list[np.ndarray] = []
        rec_pre_rr: list[float] = []
        rec_post_rr: list[float] = []
        rec_loc_rr: list[float] = []
        rec_labels: list[int] = []
        rec_syms_kept: list[str] = []
        rec_samples_kept: list[int] = []
        rec_class_counts = {"N": 0, "S": 0, "V": 0, "F": 0, "Q": 0}

        sig_len = sig_filt.shape[0]
        for i, pos in enumerate(beat_positions):
            aami = beat_classes[i]
            if aami == "Q":
                rec_q_excluded += 1
                rec_class_counts["Q"] += 1
                continue
            start = pos - PRE_PEAK_SAMPLES
            end = pos + POST_PEAK_SAMPLES
            if start < 0 or end > sig_len:
                rec_boundary_excluded += 1
                continue
            win = sig_filt[start:end]
            if win.shape[0] != WINDOW_SAMPLES or not np.all(np.isfinite(win)):
                excluded_non_finite += 1
                continue
            rec_win_mv.append(win)
            rec_win_z.append(normalize_window(win))
            rec_pre_rr.append(float(pre_rr[i]))
            rec_post_rr.append(float(post_rr[i]))
            rec_loc_rr.append(float(local_rr[i]))
            rec_labels.append(CLASS_TO_IDX[aami])
            rec_syms_kept.append(beat_syms[i])
            rec_samples_kept.append(pos)
            rec_class_counts[aami] += 1

        excluded_q_beats += rec_q_excluded
        excluded_boundary += rec_boundary_excluded

        split = _split_for_record(rec_id)
        patient_id = record_to_patient(rec_id)
        kept = len(rec_labels)
        if kept > 0:
            w_mv = np.stack(rec_win_mv, axis=0).astype(np.float32)
            w_z = np.stack(rec_win_z, axis=0).astype(np.float32)
            feats = extract_summary_features(
                w_mv,
                np.asarray(rec_pre_rr, dtype=np.float32),
                np.asarray(rec_post_rr, dtype=np.float32),
                np.asarray(rec_loc_rr, dtype=np.float32),
            )
            all_windows_mv.append(w_mv)
            all_windows_z.append(w_z)
            all_features.append(feats)
            all_labels.append(np.asarray(rec_labels, dtype=np.int64))
            all_symbols.extend(rec_syms_kept)
            all_record_ids.extend([rec_id] * kept)
            all_patient_ids.extend([patient_id] * kept)
            all_sample_indices.append(np.asarray(rec_samples_kept, dtype=np.int64))
            all_splits.extend([split] * kept)

        record_stats.append(
            {
                "record_id": rec_id,
                "patient_id": patient_id,
                "split": split,
                "channel": ch_name,
                "total_kept": kept,
                "N": rec_class_counts["N"],
                "S": rec_class_counts["S"],
                "V": rec_class_counts["V"],
                "F": rec_class_counts["F"],
                "Q_excluded": rec_q_excluded,
                "boundary_excluded": rec_boundary_excluded,
                "non_beat_annotations": rec_non_beat,
            }
        )

    exclusions = {
        "paced_records": list(PACED_RECORDS),
        "non_beat_annotations_ignored": excluded_non_beat,
        "q_unclassifiable_beats_excluded": excluded_q_beats,
        "boundary_window_beats_excluded": excluded_boundary,
        "non_finite_samples_repaired_or_dropped": excluded_non_finite,
        "raw_symbol_counts_non_paced": dict(sorted(symbol_counts.items())),
        "split_integrity": split_check,
    }

    return BeatDataset(
        windows_mv=np.concatenate(all_windows_mv, axis=0),
        windows_z=np.concatenate(all_windows_z, axis=0),
        features=np.concatenate(all_features, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        symbols=all_symbols,
        record_ids=all_record_ids,
        patient_ids=all_patient_ids,
        sample_indices=np.concatenate(all_sample_indices, axis=0),
        splits=all_splits,
        record_stats=record_stats,
        exclusions=exclusions,
        header_metadata=header_metadata,
    )
