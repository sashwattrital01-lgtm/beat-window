"""Domain constants and split definitions for MIT-BIH Arrhythmia ECG analysis."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "mitdb"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MITDB_PAGE_URL = "https://physionet.org/content/mitdb/1.0.0/"
MITDB_FILES_URL = "https://physionet.org/files/mitdb/1.0.0/"
MITDB_LICENSE = "Open Data Commons Attribution License v1.0 (ODC-By 1.0)"
MITDB_TIME_SPAN = "1975-1979 (48 half-hour recordings, 360 Hz)"
RESEARCH_DISCLAIMER = (
    "Research and educational demonstration only. "
    "Not validated or intended for clinical or diagnostic use."
)

SAMPLING_RATE_HZ = 360
PRE_PEAK_SAMPLES = 100  # ~277.8 ms before R-peak annotation
POST_PEAK_SAMPLES = 156  # ~433.3 ms after R-peak annotation
WINDOW_SAMPLES = PRE_PEAK_SAMPLES + POST_PEAK_SAMPLES  # 256 samples (~711.1 ms)
FILTER_LOW_HZ = 0.5
FILTER_HIGH_HZ = 40.0
FILTER_ORDER = 3

RANDOM_SEED = 42
TORCH_NUM_THREADS = 4

# AAMI EC57 mapping from MIT-BIH beat annotation symbols to superclasses.
AAMI_SYMBOL_MAP: dict[str, str] = {
    # Normal / non-ectopic (N)
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    # Supraventricular ectopic (S)
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    # Ventricular ectopic (V)
    "V": "V",
    "E": "V",
    # Fusion (F)
    "F": "F",
    # Unknown / unclassifiable (Q) - tracked and reported, excluded from 4-class model
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

CLASSES = ["N", "S", "V", "F"]
CLASS_TO_IDX = {code: idx for idx, code in enumerate(CLASSES)}
CLASS_NAMES: dict[str, str] = {
    "N": "Normal / non-ectopic",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
}
ABNORMAL_CLASSES = {"S", "V", "F"}

# Standard 48 MIT-BIH Arrhythmia Database records.
ALL_MITDB_RECORDS = [
    "100",
    "101",
    "102",
    "103",
    "104",
    "105",
    "106",
    "107",
    "108",
    "109",
    "111",
    "112",
    "113",
    "114",
    "115",
    "116",
    "117",
    "118",
    "119",
    "121",
    "122",
    "123",
    "124",
    "200",
    "201",
    "202",
    "203",
    "205",
    "207",
    "208",
    "209",
    "210",
    "212",
    "213",
    "214",
    "215",
    "217",
    "219",
    "220",
    "221",
    "222",
    "223",
    "228",
    "230",
    "231",
    "232",
    "233",
    "234",
]

# Paced recordings excluded per AAMI EC57 / de Chazal et al. (2004).
PACED_RECORDS = ["102", "104", "107", "217"]

# Patient identity mapping. Records 201 and 202 are from the same 68-year-old male subject
# (confirmed by MIT-BIH documentation and header metadata).
SAME_PATIENT_PAIR = ("201", "202")


def record_to_patient(record_id: str) -> str:
    """Return canonical patient identifier, grouping records 201 and 202 together."""
    if record_id in SAME_PATIENT_PAIR:
        return "P201_202"
    return f"P{record_id}"


# Classic de Chazal et al. (2004) DS1 / DS2 split puts 201 in DS1 and 202 in DS2,
# creating same-patient leakage. We resolve this by moving 202 into the train pool (DS1+).
TRAIN_POOL_RECORDS = [
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "202",  # Moved from classic DS2 to eliminate 201/202 same-patient leakage
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230",
]

# Patient-disjoint inner validation split carved strictly from TRAIN_POOL_RECORDS.
# Keeps fusion-rich 208 (372 F) and supraventricular-rich 209 (383 S) in train,
# while maintaining all 4 classes (N, S, V, F) in val. TEST_RECORDS remain untouched.
VAL_RECORDS = ["118", "124", "205", "223"]
TRAIN_RECORDS = [r for r in TRAIN_POOL_RECORDS if r not in VAL_RECORDS]

# Strictly held-out test split (DS2 minus record 202; 21 records, 21 unique patients).
TEST_RECORDS = [
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "210",
    "212",
    "213",
    "214",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234",
]

MODEL_CHOICES = {
    "cnn": "1D CNN (waveform)",
    "baseline": "Linear baseline (summary features)",
}

THRESHOLD_GRID = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95 (19 points)
TIME_AXIS_MS = [
    round((idx - PRE_PEAK_SAMPLES) * 1000.0 / SAMPLING_RATE_HZ, 1) for idx in range(WINDOW_SAMPLES)
]
