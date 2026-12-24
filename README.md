# better-detection: MI detection from 12-lead ECGs

Research code for detecting myocardial infarction (MI) on PTB-XL, and for saying where the infarct is.
**Research use only. Not validated for clinical use.** A flag can mean an old infarct, not an acute one.

## Current state

Shipped model: **E03**, one Inception network (1 MB ONNX, ~3 ms per ECG on one CPU thread) that outputs
P(MI), infarct region, and NORM/STTC/HYP/CD. Task: any MI (including old) vs **every** other ECG.

PTB-XL fold 10 (2,203 ECGs, never used in training), thresholds fixed on fold 9:

| Output tier | Sensitivity | False-positive rate |
|---|---:|---:|
| possible or likely (`screen`) | 0.964 | 0.402 |
| likely (`rule_in`) | 0.638 | 0.050 |

- AUC 0.925 [0.912, 0.936]; probabilities calibrated (ECE 0.010).
- Location given MI: anterior AUC 0.93, inferior 0.92, lateral 0.83.
- Main weakness: ST/T changes. 63% of STTC ECGs without MI are flagged at `screen`.
- External validation on non-PTB-XL hospitals: see [benchmarks](docs/benchmarks.md).

What this is not: a hospital device or an acute-MI (STEMI) alarm. That needs outcome-labelled hospital data,
regulatory clearance and prospective validation. Full numbers and history: [benchmarks](docs/benchmarks.md),
[research log](docs/research-log.md).

## Quick start

```bash
python -m venv .venv && . .venv/Scripts/activate        # Windows; .venv/bin/activate elsewhere
pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA build; skip for CPU-only
pip install -e ".[train,dev]"                                          # or just `pip install -e .` to predict
```

Score files (no torch needed). Reads WFDB, CSV, JSON, EDF, DICOM waveform, GE MUSE XML and Philips XML; any lead
order, V/mV/µV, any whole-number rate from 100 Hz. Install readers with `pip install -e ".[formats]"`.

```bash
python -m ecgmi.deploy.predict ecg.xml other.hea --prevalence 0.10
```

Output is one `ecgmi.v1` JSON object per file: `quality` (usable, errors, warnings), `mi` (calibrated
probability, tier likely/possible/unlikely, thresholds), `location`, `differential`, `model` (id, sha256),
`disclaimer`. Unusable recordings return `usable: false` and `mi: null`, never a negative.
Region probabilities come from separate heads and can exceed P(MI).

HTTP API (`pip install -e ".[formats,api]"`, or Docker):

```bash
uvicorn ecgmi.api:app --port 8000
docker build -t ecgmi . && docker run -p 8000:8000 ecgmi
curl -F files=@ecg.xml "http://localhost:8000/v1/analyze?prevalence=0.1"
```

Endpoints: `POST /v1/analyze` (file, WFDB pair or zip), `POST /v1/analyze/json`, `GET /v1/model`, `GET /v1/health`.
Uploads live in a temp folder for the request only and are never logged.

Train and compare (PTB-XL downloads through kagglehub, or pass `--data-root DIR`):

```bash
python -m ecgmi.train --task mi_vs_rest              # or multilabel, multilabel_noaux; --keep-amplitude
python -m ecgmi.evaluate experiments/E00_mi_vs_norm_prod experiments/E01_mi_vs_rest_inception
```

Each training run writes `experiments/E<n>_<task>_<model>/`: `model.onnx`, `model.pt`, `config.json`
(args, git commit, data hash, device), `history.json`, `train.log`, `report.txt` (fold 10).

## Layout

```
ecgmi/
  data/       ptbxl.py (labels, regions), cache.py, splits.py (folds, E00 leak check)
  models.py   SimpleCNN, Inception, ResNet with n_outputs heads
  train.py    one loop for every task, writes an experiment folder
  evaluate.py same unseen fold-10 patients for every model, bootstrap CIs
  external.py PhysioNet 2021 sets (PTB, CPSC-Extra, Ningbo), thresholds fixed on PTB-XL
  api.py      FastAPI service
  deploy/     export.py (ONNX with normalisation, calibration, thresholds), predict.py, readers.py (torch-free)
experiments/  one folder per run; E00 is the archived MI-vs-NORM pipeline
docs/         research-log.md, benchmarks.md, data.md
archive/      keras/ (earliest pipelines), mi_detection_prod/ (E00's code)
scripts/      check_comments.py, download_external.py, make_golden.py
tests/        synthetic ECGs plus real fixtures (fixtures/LICENSES.txt); golden/ = expected outputs
```

## Checks

```bash
pytest                                   # CUDA_VISIBLE_DEVICES= to force CPU
ruff check ecgmi tests scripts && ruff format --check ecgmi tests scripts
python scripts/check_comments.py --all
```

## Docs

- [Research log](docs/research-log.md): what was tried, what happened, what was decided.
- [Benchmarks](docs/benchmarks.md): every model on the same patients.
- [Data protocol](docs/data.md): PTB-XL version, splits, labels, leakage rules, caveats.
