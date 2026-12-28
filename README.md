# Beat Window

**Heartbeat classifier · How well does a one-dimensional CNN flag abnormal beats in unseen recordings?**

Testing beats from the same person on both sides of a split can exaggerate performance. This benchmark separates recordings by person and examines the errors that remain across beat types. It is for education only.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md)

![Beat Window dashboard showing between heartbeats for the default scenario](docs/desktop.png)

## What the default run shows

Across the unseen recordings, abnormal sensitivity was 58.86% and precision was 54.14%. Ventricular recall reached 89.41%, but the network missed most supraventricular examples and all fusion beats in the default evaluation.

| Measure | Result |
| --- | ---: |
| Abnormal Sensitivity | 58.86% |
| Abnormal Precision | 54.14% |
| Macro-F1 | 40.9% |
| V Class Recall | 89.41% |

`model=cnn` · `abnormal_threshold=0.5` · `target_class=all` · `view=waveform` · `record=all`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/beat-window.git
cd beat-window
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t beat-window .
docker run --rm -p 127.0.0.1:8000:8000 beat-window
```

## Method and scope

A one-dimensional convolutional network uses 256-sample windows anchored to existing annotations. Records from the same person stay together. This tests classification on known beat locations. See the [PhysioNet MIT-BIH reference](https://physionet.org/content/mitdb/1.0.0/) for provenance.

**Data** · [PhysioNet MIT-BIH Arrhythmia Database v1.0.0 (1975-1979 (48 half-hour recordings, 360 Hz), 44 non-paced recordings, 43 patients, Open Data Commons Attribution License v1.0 (ODC-By 1.0))](https://physionet.org/content/mitdb/1.0.0/)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

Compare class waveforms around the annotated beat and review how many abnormal beats the classifier misses.

Across the unseen recordings, abnormal sensitivity was 58.86% and precision was 54.14%. Ventricular recall reached 89.41%, but the network missed most supraventricular examples and all fusion beats in the default evaluation.

A one-dimensional convolutional network uses 256-sample windows anchored to existing annotations. Records from the same person stay together. This tests classification on known beat locations. See the [PhysioNet MIT-BIH reference](https://physionet.org/content/mitdb/1.0.0/) for provenance.

## How the pieces connect

```mermaid
flowchart LR
    A["MIT-BIH Arrhythmia"] --> B["Validate and prepare"]
    B --> C["Between heartbeats"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **30 Python tests** and **6 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
