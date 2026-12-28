# Beat Window
 
 ## Research question

How well does a one-dimensional CNN flag abnormal beats in unseen recordings?

Real MIT-BIH Arrhythmia ECG via PhysioNet, annotation-centered windows, patient-disjoint split incl records 201/202 handled, 1D CNN vs simple baseline, per-class recall and abnormal sensitivity/precision. CPU training with compact inference. Include waveform exemplars/averages and class performance. Research only, no diagnostic use. Follow attribution requirements.
 
 [Project brief](https://www.instagram.com/p/DfZ69sNDG2c/) · Heartbeat classifier · Antigravity
 
 ## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.


 ## Integration checks
 
 Use branch `feat/analytics`. Keep the trained demo compact, CPU only, offline, and quick. Set `[tool.uv] package = false`. If PyTorch is necessary use a CPU wheel index with uv. Test `uv run --locked python verify_analysis.py --core`. Default and neighboring settings must have evidence and chart points. Expose waveform samples with labels and sampling rate in `extra` and document the exact schema. Document source citations, dependencies and data rights. Only use permitted evidence for distribution. Supply original code and validation. Do not edit outside this repository, build UI, edit service.py, or publish.
 
 ## Module log

### Analytical Core Handoff (`feat/analytics`, 2026-12-28)

- **Packages & modules:**
  - `engine/__init__.py` — exports `catalog()` and `analyze(params)` (purely offline, zero network/training per request).
  - `engine/constants.py` — PhysioNet URLs, ODC-By 1.0 license metadata, 360 Hz window geometry (`256` samples: `-100` to `+156`), AAMI EC57 symbol map, paced exclusions (`102, 104, 107, 217`), patient identity mapping (`201`/`202` -> `P201_202`), and leakage-free split lists.
  - `engine/data.py` — timeout/retry PhysioNet downloader with atomic `.part` writes and SHA-256 verification against `SHA256SUMS.txt`, MLII lead selection (handles record `114` channel order), 0.5–40 Hz zero-phase Butterworth bandpass filter, per-beat z-score normalization, 12 morphological+RR summary features, `verify_split_integrity()`.
  - `engine/metrics.py` — pure-NumPy confusion matrix, multiclass report, binary abnormal metrics, exact tie-aware Mann–Whitney AUROC, step-wise Average Precision (PR-AUC), Brier score, threshold-consistent prediction helper.
  - `engine/model.py` — deterministic CPU setup (capped 2–4 threads), compact `BeatCNN1D` (3× `Conv1d-BN-ReLU-MaxPool` + GAP + MLP, 8,748 params), L2 class-weighted linear baseline (`LinearBaselineArtifact`).
  - `engine/build.py` — repeatable end-to-end build (`python -m engine.build [--skip-download] [--epochs 16] [--threads 4]`).
  - `engine/analysis.py` — `catalog()` (5 controls: `model`, `abnormal_threshold`, `target_class`, `view`, `record`) and `analyze(params)` returning `{metrics, chart, rows, note, extra}` with mV waveforms (`sampling_rate_hz=360`, `window_samples=256`, `class_averages` with IQR band, dynamic `exemplars`), per-class metrics, confusion matrices, per-record metrics, and split provenance.
- **Data provenance & split:**
  - Real MIT-BIH Arrhythmia Database v1.0.0 (`https://physionet.org/content/mitdb/1.0.0/`, 1975–1979, ODC-By 1.0). All 48 record triplets (144 files) downloaded & SHA-256 verified into git-ignored `data/raw/mitdb/`.
  - Real `.hea` headers confirmed records `201` and `202` come from the same `68 M` analog tape; `202` was moved into the train pool (`DS1+`) alongside `201` (`patient_overlap = 0` across train/val/test).
  - Realized counts: train 19 rec / 18 patients (`N=39,592, S=796, V=3,200, F=385`, total `43,973`); inner val 4 rec / 4 patients (`118, 124, 205, 223`; `N=8,314, S=203, V=607, F=30`, total `9,154`); strictly held-out test 21 rec / 21 patients (`N=42,179, S=1,782, V=3,201, F=387`, total `47,549`).
  - Exclusions: paced records `102, 104, 107, 217`; `2,991` non-beat annotations; `15` unclassifiable `Q` beats; `42` boundary-clipped beats; `0` non-finite samples.
- **Compact offline artifacts (`artifacts/`, ~2.04 MB total):**
  - `cnn_model.pt` (43.5 KB, 8,748 params, best val epoch 10/16, 285.4 s CPU train @ 4 threads)
  - `baseline_model.json` (2.0 KB), `test_predictions.npz` (1.55 MB), `exemplars.npz` (268.6 KB), `waveforms.json` (148.8 KB), `summary.json` (28.8 KB).
- **Held-out test metrics (`thr=0.50`, 21 unseen patients, 47,549 beats):**
  - **1D CNN (waveform only):** sens `58.86%`, prec `54.14%`, spec `93.65%`, F1 `56.40%`, AUROC `0.8394`, PR-AUC `0.6350`, Brier `0.0822`, macro-F1 `40.90%` (`N` 93.65/94.17, `S` 0.73/1.10, `V` 89.41/68.33, `F` 0.00/0.00).
  - **Linear baseline (12 morph+RR features):** sens `66.42%`, prec `70.61%`, spec `96.48%`, F1 `68.45%`, AUROC `0.8398`, PR-AUC `0.6141`, Brier `0.0685`, macro-F1 `58.20%` (`N` 96.48/96.12, `S` 12.57/17.30, `V` 81.54/77.13, `F` 58.14/42.25).
  - See [docs/methods.md](docs/methods.md) for exact math, citations, `extra` waveform schema, rebuild steps, and limitations (pure waveform CNN excels on `V` recall `+7.87 pp` & PR-AUC `+0.0209`, but lacks RR timing for `S` and multi-patient `F` diversity).
- **Refresh commands:**
  - `uv sync --python 3.11`
  - `uv run --locked python -m engine.build --epochs 16 --threads 4` (add `--skip-download` to reuse cached `data/raw/mitdb/`)
- **Verification:**
  - `uv run --locked pytest -q` -> **17 passed** (includes live CPU `cnn_model.pt` reproduction check `<1e-4`).
  - `uv run --locked ruff check .` -> **All checks passed!**
  - `uv run --locked ruff format --check .` -> **13 files already formatted**
  - `uv run --locked python verify_analysis.py --core` -> **PASS beat-window 6.25 sec** (`unchanged []`, default 256 points, 60 rows).
- **Extra API routes:** None (`custom_routes` not required). Research only; not for diagnostic use.
- **Limitations:** Single-lead waveform CNN without RR timing; oracle R-peak annotations; `F` dominated by single patients (`208` train, `213` test); paced records & `Q` beats excluded; 1975–1979 cohort; zero-phase offline bandpass filter.

## Service integration

Verified the analytical engine with the FastAPI service on 28 December 2026. The 30 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. The project-specific controls and results are in `Experience.tsx`. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 30 Python tests and 6 browser tests, including all 5 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
