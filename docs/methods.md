# Beat Window — Methods, Provenance, and Validation

> **Disclaimer:** Research and educational demonstration only. Not validated, cleared, or intended for clinical or diagnostic use.

## 1. Research Question

How well does a compact one-dimensional convolutional neural network (1D CNN) flag abnormal heartbeats (`S`, `V`, `F`) in **unseen patient recordings**, compared with a simple interpretable linear baseline trained on the same patient-disjoint split?

## 2. Dataset, URL, Licensing, and Attribution

- **Dataset:** MIT-BIH Arrhythmia Database v1.0.0 (PhysioNet)
- **Public URL:** https://physionet.org/content/mitdb/1.0.0/
- **Direct file base:** https://physionet.org/files/mitdb/1.0.0/ (`RECORDS`, `SHA256SUMS.txt`, `<rec>.hea`, `<rec>.dat`, `<rec>.atr`)
- **Collection span:** 1975–1979 (Beth Israel Hospital Arrhythmia Laboratory, Boston, MA); 48 half-hour two-channel ambulatory ECG recordings at 360 Hz (11-bit resolution over a 10 mV range).
- **License:** Open Data Commons Attribution License v1.0 (**ODC-By 1.0**).
- **Required citations:**
  - Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng in Med and Biol 20(3):45–50 (May–June 2001).
  - Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG, Mietus JE, Moody GB, Peng C-K, Stanley HE. *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals.* Circulation 101(23):e215–e220 (2000).
- **Reference split literature:** de Chazal P, O'Dwyer M, Reilly RB. *Automatic classification of heartbeats using ECG morphology and heartbeat interval features.* IEEE Trans Biomed Eng 51(7):1196–1206 (2004).

### Data integrity & download verification
`engine/data.py` downloads all 48 record triplets (`.hea`, `.dat`, `.atr`) from PhysioNet into the git-ignored cache `data/raw/mitdb/` using:
- Explicit HTTP timeouts (30 s) and exponential backoff retries (up to 4 attempts).
- Atomic `.part` writes promoted only after full SHA-256 verification against PhysioNet's `SHA256SUMS.txt`.
- Rejection and cleanup of empty or hash-mismatched files.

## 3. Signal Preprocessing and Windowing

1. **Lead selection:** Programmatically selects `MLII` by inspecting each header's `sig_name` (record `114` stores `MLII` in channel 1 rather than channel 0).
2. **Bandpass filtering:** Zero-phase 3rd-order Butterworth bandpass filter (`scipy.signal.butter` + `sosfiltfilt`) from **0.5 Hz to 40.0 Hz** removes baseline wander, DC offset, and high-frequency muscle/powerline noise while preserving P–QRS–T morphology in millivolts (`mV`).
3. **Annotation-centered windows:** Each beat annotation at sample index $r$ produces a 256-sample window (~711.1 ms at 360 Hz):
   $$w[k] = x[r - 100 + k], \quad k \in \{0, \dots, 255\}$$
   spanning **$-277.8\text{ ms}$** before to **$+430.6\text{ ms}$** after the R-peak annotation. Windows crossing recording boundaries are excluded and counted.
4. **Per-beat CNN normalization:** Each window fed to the 1D CNN is independently z-score standardized (zero cross-beat or cross-patient leakage):
   $$z[k] = \frac{w[k] - \mu_w}{\sigma_w}$$
   (constant windows with $\sigma_w < 10^{-6}$ map to zeros). Display exemplars and class averages retain filtered `mV` amplitudes.

## 4. AAMI EC57 Label Mapping and Exclusions

| AAMI Class | Name | MIT-BIH Symbols | Included in Model |
| --- | --- | --- | --- |
| `N` | Normal / non-ectopic | `N`, `L`, `R`, `e`, `j` | Yes (class 0) |
| `S` | Supraventricular ectopic | `A`, `a`, `J`, `S` | Yes (class 1) |
| `V` | Ventricular ectopic | `V`, `E` | Yes (class 2) |
| `F` | Fusion | `F` | Yes (class 3) |
| `Q` | Unknown / unclassifiable | `/`, `f`, `Q` | Tracked & excluded (tiny non-paced support) |

- **Paced recordings excluded** (per AAMI EC57 / de Chazal et al. 2004): `102`, `104`, `107`, `217` (44 non-paced recordings remain).
- **Non-beat annotations** (rhythm changes `+`, noise `~`, wave peaks, etc.) are excluded before computing consecutive RR intervals.
- **Boundary-clipped beats** (`r < 100` or `r + 156 > sig_len`) and **non-finite samples** are excluded and tallied in `artifacts/summary.json`.

## 5. Patient-Disjoint Split (Records 201 / 202 Handled)

MIT-BIH contains 48 recordings from 47 subjects: **records `201` and `202` come from the same 68-year-old male patient**. The classic de Chazal et al. (2004) DS1/DS2 split places `201` in DS1 (train) and `202` in DS2 (test), introducing same-patient leakage.

To eliminate this leakage:
- **Train pool (`DS1+`, 23 records, 22 unique patients):** classic DS1 **plus record `202`**.
  - **Train (19 records, 18 patients):** `101, 106, 108, 109, 112, 114, 115, 116, 119, 122, 201, 202, 203, 207, 208, 209, 215, 220, 230`
  - **Validation (4 records, 4 patients):** `118, 124, 205, 223` (used strictly for checkpoint selection; keeps fusion-rich `208` and supraventricular-rich `209` in train while covering all 4 classes `N, S, V, F` in val; never mixed with train or test)
- **Strictly held-out test (`DS2-`, 21 records, 21 unique patients):** `100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`

`verify_split_integrity()` asserts zero record overlap, zero patient overlap across all three splits, `201` and `202` sharing the exact same split, and complete partitioning of all 48 MIT-BIH records.

## 6. Models and Exact Metric Definitions

### 6.1 Compact 1D CNN (`BeatCNN1D`)
Pure waveform model trained on z-scored 256-sample MLII windows (`torch` CPU, deterministic seed `42`, capped at 4 threads):
- Block 1: `Conv1d(1→16, k=7, pad=3)` → `BatchNorm1d` → `ReLU` → `MaxPool1d(2)` (256→128)
- Block 2: `Conv1d(16→32, k=5, pad=2)` → `BatchNorm1d` → `ReLU` → `MaxPool1d(2)` (128→64) → `Dropout(0.2)`
- Block 3: `Conv1d(32→48, k=3, pad=1)` → `BatchNorm1d` → `ReLU` → `MaxPool1d(2)` (64→32) → `Dropout(0.2)`
- Head: `AdaptiveAvgPool1d(1)` → `Linear(48→24)` → `ReLU` → `Linear(24→4)`
- Loss: tempered inverse-frequency class-weighted cross-entropy (`power=0.45`, capped at `10.0`, computed strictly from training labels).
- Optimizer: `AdamW(lr=2.5e-3, weight_decay=1e-4)` with `CosineAnnealingLR` and gradient norm clipping (`2.0`).
- Checkpoint selection: best validation composite score `0.5 * val_macro_f1 + 0.5 * val_abnormal_f1`.

### 6.2 Linear Baseline (Morphology + RR)
Class-weighted L2-regularized multinomial logistic regression (`Adam`, `lr=0.25`, `weight_decay=1e-3`, train-only feature standardization) over 12 interpretable features:
`r_amp_mv`, `qrs_min_mv`, `qrs_p2p_mv`, `qrs_rms_mv`, `window_std_mv`, `pre_qrs_std_mv`, `st_t_mean_mv`, `window_skew`, `pre_rr_sec`, `pre_rr_ratio`, `post_rr_ratio`, `rr_asymmetry`.

### 6.3 Thresholding & Metrics
Let $p_c$ be the predicted probability for class $c \in \{\text{N}, \text{S}, \text{V}, \text{F}\}$. The abnormal score is:
$$p_{\text{abn}} = 1 - p_{\text{N}}$$
At threshold $\tau \in [0.10, 0.90]$:
- Binary prediction: abnormal iff $p_{\text{abn}} \ge \tau$.
- Multiclass prediction (consistent with $\tau$): $\arg\max_{c \in \{\text{S},\text{V},\text{F}\}} p_c$ if $p_{\text{abn}} \ge \tau$, else `N`.
- **Sensitivity (Recall):** $\text{TP} / (\text{TP} + \text{FN}) \times 100$
- **Precision:** $\text{TP} / (\text{TP} + \text{FP}) \times 100$
- **Specificity:** $\text{TN} / (\text{TN} + \text{FP}) \times 100$; **False-alarm rate:** $\text{FP} / (\text{TN} + \text{FP}) \times 100$
- **Macro-F1:** unweighted mean of per-class $F_1 = 2\,\text{TP} / (2\,\text{TP} + \text{FP} + \text{FN}) \times 100$ across classes with `support > 0`.
- **AUROC:** exact Mann–Whitney U statistic with average-rank tie handling.
- **PR-AUC (Average Precision):** exact step-wise mean precision at positive ranks sorted by descending $p_{\text{abn}}$.
- **Brier score:** $\frac{1}{n}\sum_i (p_{\text{abn},i} - y_{\text{abn},i})^2$.

## 7. Measured Results (Held-Out Test)

Strictly held-out test set: **21 unseen recordings / 21 unseen patients, 47,549 beats** (`N=42,179`, `S=1,782`, `V=3,201`, `F=387`; abnormal prevalence `11.29%`). Records `201` and `202` share patient `P201_202` in `train` (header metadata confirms both come from the same `68 M` analog tape).

| Split | Records | Patients | N | S | V | F | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 19 | 18 | 39,592 | 796 | 3,200 | 385 | 43,973 |
| Val (inner) | 4 | 4 | 8,314 | 203 | 607 | 30 | 9,154 |
| Test (held-out) | 21 | 21 | 42,179 | 1,782 | 3,201 | 387 | 47,549 |

Exclusions: 4 paced records (`102`, `104`, `107`, `217`), `2,991` non-beat annotations, `15` unclassifiable `Q` beats, `42` boundary-clipped beats, `0` non-finite samples.

### Held-out test performance at default threshold $\tau = 0.50$

| Metric | 1D CNN (waveform, 8,748 params) | Linear Baseline (12 morph+RR features) |
| --- | ---: | ---: |
| Abnormal Sensitivity (%) | 58.86 | 66.42 |
| Abnormal Specificity (%) | 93.65 | 96.48 |
| Abnormal Precision (%) | 54.14 | 70.61 |
| Abnormal F1 (%) | 56.40 | 68.45 |
| False-Alarm Rate (%) | 6.35 | 3.52 |
| AUROC | 0.8394 | 0.8398 |
| PR-AUC (Average Precision) | **0.6350** | 0.6141 |
| Brier Score | 0.0822 | 0.0685 |
| Macro-F1 (4-class, %) | 40.90 | 58.20 |
| Normal (`N`) Recall / F1 (%) | 93.65 / 94.17 | 96.48 / 96.12 |
| Supraventricular (`S`) Recall / F1 (%) | 0.73 / 1.10 | 12.57 / 17.30 |
| Ventricular (`V`) Recall / F1 (%) | **89.41** / 68.33 | 81.54 / 77.13 |
| Fusion (`F`) Recall / F1 (%) | 0.00 / 0.00 | 58.14 / 42.25 |

**Key analytical finding:** The compact pure-waveform 1D CNN (best validation checkpoint: epoch 10 of 16, 285.4 s CPU training at 4 threads, `cnn_model.pt` = 43.5 KB) **outperforms** the linear baseline on **Ventricular (`V`) recall (+7.87 pp: 89.41% vs 81.54%)** and **PR-AUC (+0.0209: 0.6350 vs 0.6141)** — demonstrating strong learned QRS/T-wave morphology sensitivity. However, without RR-interval timing, it misses most supraventricular premature (`S`) beats (0.73% vs 12.57%) and fails to generalize on fusion (`F`) beats where 96% of training `F` beats (`372/385`) come from a single patient (`208`) and 94% of test `F` beats (`362/387`) come from a single patient (`213`).

### Confusion matrices ($\tau = 0.50$, rows = true `[N, S, V, F]`, cols = predicted `[N, S, V, F]`)
- **1D CNN:** `[[39501, 493, 2111, 74], [1696, 13, 72, 1], [323, 10, 2862, 6], [190, 66, 131, 0]]`
- **Baseline:** `[[40694, 327, 832, 326], [1446, 224, 105, 7], [215, 256, 2610, 120], [142, 0, 20, 225]]`

## 8. Offline Artifacts and `extra` Waveform Schema

All derived artifacts under `artifacts/` are compact, permitted for offline distribution, and require zero raw data or network access at runtime:
- `artifacts/cnn_model.pt` — PyTorch `state_dict` for `BeatCNN1D`.
- `artifacts/baseline_model.json` — linear baseline weights, bias, and train-only mean/std.
- `artifacts/test_predictions.npz` — held-out test labels, record/symbol indices, sample indices, and exact `cnn_probs` / `baseline_probs`.
- `artifacts/exemplars.npz` — filtered `mV` and z-scored windows for diverse held-out beat exemplars (used both for UI waveform rendering and live checkpoint verification tests).
- `artifacts/waveforms.json` — `sampling_rate_hz`, `time_ms`, overall class averages (`mean_mv`, `p25_mv`, `p75_mv`), per-record class averages, and exemplar metadata.
- `artifacts/summary.json` — full provenance, exclusions, split integrity checks, 201/202 header comments, training histories, per-record beat counts, and held-out test metrics.

### `analyze(params)["extra"]` waveform contract
```json
{
  "sampling_rate_hz": 360,
  "window_samples": 256,
  "pre_peak_samples": 100,
  "post_peak_samples": 156,
  "time_ms": [-277.8, "...", 430.6],
  "amplitude_unit": "mV",
  "filter_band_hz": [0.5, 40.0],
  "waveforms": {
    "class_averages": {
      "N": { "count": 0, "mean_mv": ["256 floats"], "p25_mv": ["256 floats"], "p75_mv": ["256 floats"] },
      "S": { "...": "..." },
      "V": { "...": "..." },
      "F": { "...": "..." }
    },
    "exemplars": [
      {
        "record": "200",
        "sample_index": 12345,
        "time_sec": 34.29,
        "true_class": "V",
        "true_symbol": "V",
        "pred_class": "V",
        "pred_abnormal_prob": 0.9912,
        "outcome": "TP",
        "unit": "mV",
        "sampling_rate_hz": 360,
        "samples": ["256 floats in mV"]
      }
    ]
  }
}
```
Additional structured keys in `extra`: `per_class_metrics`, `confusion_matrix`, `binary_confusion`, `record_metrics`, `split_summary`, `exclusions`, `model_comparison`, `research_disclaimer`.

## 9. Rebuild and Verification Commands

```bash
uv sync --python 3.11
uv run --locked python -m engine.build --epochs 14 --threads 4
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python ../work/studies-1228/audit.py --core
```

To rebuild offline using an existing verified cache in `data/raw/mitdb/`:
```bash
uv run --locked python -m engine.build --skip-download --epochs 14 --threads 4
```

## 10. Limitations

1. **Single-lead morphology only:** The CNN sees only the 711 ms MLII window around the pre-annotated R-peak and does **not** use RR intervals, rhythm history, or the second ECG lead (unlike the baseline which uses RR ratios). This makes distinguishing premature supraventricular (`S`) beats from normal sinus (`N`) beats fundamentally harder when P-wave morphology is subtle or obscured.
2. **Oracle R-peak annotations:** Windows are centered on MIT-BIH reference beat annotations; end-to-end clinical deployment would additionally require a validated QRS detector under noise/artifacts.
3. **Class imbalance & Fusion (`F`) rarity:** Fusion beats are rare and morphologically intermediate between `N` and `V`, producing lower precision/recall and higher variance across patients.
4. **Excluded paced records and `Q` beats:** Results do not generalize to paced rhythms (`102`, `104`, `107`, `217`) or unclassifiable `Q` beats.
5. **Single fixed split & cohort age:** Evaluated on one patient-disjoint split of a 1975–1979 hospital Holter dataset (43 non-paced patients). Thresholds and performance may shift on modern wearable devices, different leads, or external cohorts.
6. **Zero-phase record filtering:** `sosfiltfilt` operates offline over each full recording; real-time streaming inference requires a causal filter equivalent.
7. **Research only:** No clinical calibration, regulatory validation, or prospective safety study has been performed.
