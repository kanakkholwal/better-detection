# Research log

Newest first. Each entry: question, change, result, decision. Numbers come from runs, not estimates.
Experiment folders are in `experiments/`; the cross-model table is `docs/benchmarks.md`.

## 2026-12-24 (later): external validation, variance, capacity, manuscript

- External sets (PhysioNet 2021; thresholds frozen on PTB-XL): E03 AUC 0.870 PTB, 0.879 CPSC-Extra, 0.937 Ningbo;
  E00 0.741, 0.748, 0.891. On Ningbo E00 wins MI vs normal (0.991 vs 0.981) and loses MI vs all.
- Calibration: temperature scaling left ECE ~0.19; pos_weight shifts logits by log(w), so switched to Platt (ECE 0.010).
- Seeds: 5 per config, SD of fold-10 AUC 0.001-0.002. XResNet101 (145x params) 0.915, worse and 20x slower.
- Decision (product): ship E03, the multi-label Inception model.

## 2026-12-24: MI vs everything, infarct regions, repo restructure

**Question.** Does the MI-vs-NORM model hold up on the ECGs it never saw in training: abnormal, but not MI?

**Result: no.** E00's Inception, fold-10 patients E00 never saw (851 ECGs, 75 MI):

- AUC 0.985 for MI vs NORM, **0.757 for MI vs all non-MI**.
- At its `screen` threshold it flagged 75% of STTC, 69% of HYP and 75% of CD records without MI.
- In practice it was detecting "abnormal ECG", not MI.

**Change.** Train on MI vs every other record (task `mi_vs_rest`), same Inception, same optimiser, official folds.
First run with the old code: fold-10 AUC for MI vs all non-MI 0.926 (z-score), 0.926 (amplitude kept).
Reproduced through `ecgmi` as E01 and E02; see benchmarks.

**Open.** STTC stays the main source of false positives: ST/T changes mimic infarction.

**Also done.**

- Multi-label head (task `multilabel`): P(MI), 4 infarct regions, and NORM/STTC/HYP/CD as "what else it could be".
  `multilabel_noaux` drops the last four to measure their effect. E03, E04.
- Repo restructured into the `ecgmi` package; legacy pipelines in `archive/`.
- Fixed on Windows: ONNX export crashed on a cp1252 console; `torch.cuda.is_available()` is True with zero devices.
- Prod's training loop is not reproducible across two in-process runs; the `ecgmi` loop is.

## Before 2026-12-24 (handoff)

- E00 (`archive/mi_detection_prod`): SimpleCNN, Inception, ResNet + XGBoost on embeddings, MI vs NORM, test AUC 0.9789.
- Inception alone 0.9783. Paired bootstrap 95% CI of the difference: -0.0007 to +0.0018. One-thread CPU per ECG:
  2.9 ms (Inception ONNX) vs 19.5 ms (ensemble). Decision: drop the ensemble.
- Thresholds tuned for accuracy cost sensitivity; `ecgmi` sets them on validation sensitivity (97% `screen`, 95% `balanced`).
- Earlier Keras pipelines (`archive/keras`): MI vs NORM, various splits, AUC 0.92-0.996. Not comparable to the above.
