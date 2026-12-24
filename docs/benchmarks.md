# Benchmarks

All numbers come from `ecgmi.evaluate` / `ecgmi.external` runs; logs are reproducible from the commands shown.
Task: **MI (any, including old) vs every other ECG.** FPR = share of non-MI ECGs flagged.

## Protocol

- **PTB-XL fold 10**, never used for training, early stopping or thresholds (`docs/data.md`).
- **Thresholds** are fixed on fold 9: `screen` 97% sensitivity, `balanced` 95%, `rule_in` 95% specificity.
  Tiers: likely >= `rule_in` > possible >= `screen` > unlikely.
- **Matched sensitivity:** thresholds re-set on the test rows so models compare at equal sensitivity. For comparison only.
- **CIs:** 2,000 bootstrap resamples by patient (PTB-XL) or record (external sets).
- **Calibration:** Platt scaling per output, fitted on fold 9, inside the ONNX file.

## PTB-XL, all of fold 10 (2,203 ECGs, 553 MI)

`python -m ecgmi.evaluate experiments/E01_... E02_... E03_... E04_... --full-fold`

| Model | AUC [95% CI] | ECE | FPR @90% sens | FPR @95% sens | STTC FPR @95% |
|---|---|---:|---:|---:|---:|
| E01 mi_vs_rest | 0.926 [0.913, 0.938] | 0.017 | 0.223 | 0.319 | 0.561 |
| E02 mi_vs_rest, mV kept | 0.926 [0.912, 0.938] | 0.019 | 0.213 | 0.346 | 0.535 |
| **E03 multilabel (shipped)** | 0.925 [0.912, 0.936] | **0.010** | 0.221 | 0.335 | 0.556 |
| E04 multilabel, no aux heads | 0.927 [0.915, 0.938] | 0.017 | 0.214 | 0.328 | 0.507 |

AUC differences from E01 are all within ±0.002, with CIs spanning 0: **no model is better than another**.

E03 at its validation thresholds:

| Tier cut | Sensitivity | FPR all | NORM | STTC | HYP | CD |
|---|---:|---:|---:|---:|---:|---:|
| `screen` | 0.964 | 0.402 | 0.270 | 0.634 | 0.546 | 0.570 |
| `balanced` | 0.946 | 0.318 | 0.198 | 0.535 | 0.475 | 0.464 |
| `rule_in` ("likely") | 0.638 | 0.050 | 0.025 | 0.091 | 0.104 | 0.090 |

E03 infarct location (AUC among MI records, i.e. given MI): anterior 0.931, inferior 0.917, lateral 0.825,
posterior 0.722 (n=10, noise).

## PTB-XL fold 10, patients E00 never saw (851 ECGs, 75 MI)

The only fair comparison with E00, which trained on most of fold 10's MI and NORM patients. Few MI, so wide CIs.

| Model | AUC [95% CI] | FPR @90% sens | STTC | HYP | CD |
|---|---|---:|---:|---:|---:|
| E00 MI vs NORM (handoff model) | 0.757 [0.703, 0.806] | 0.503 | 0.641 | 0.631 | 0.681 |
| E01 mi_vs_rest | 0.894 [0.853, 0.930] | 0.339 | 0.467 | 0.429 | 0.381 |
| E03 multilabel | 0.882 [0.841, 0.920] | 0.384 | 0.501 | 0.458 | 0.469 |

E01 minus E00: +0.137 [+0.087, +0.192].

## External validation (thresholds fixed on PTB-XL)

EXTERNAL_PLACEHOLDER

## Not comparable

`archive/keras` pipelines: MI vs NORM only, mixed split methods, AUC 0.92-0.996. E00's own MI-vs-NORM test AUC 0.979.
Those numbers exclude the ECGs that cause most false positives, so they say little about practical use.
