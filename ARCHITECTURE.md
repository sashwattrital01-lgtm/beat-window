# Beat Window architecture

## Research question

How well does a one-dimensional CNN flag abnormal beats in unseen recordings?

Real MIT-BIH Arrhythmia ECG via PhysioNet, annotation-centered windows, patient-disjoint split incl records 201/202 handled, 1D CNN vs simple baseline, per-class recall and abnormal sensitivity/precision. CPU training with compact inference. Include waveform exemplars/averages and class performance. Research only, no diagnostic use. Follow attribution requirements.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
