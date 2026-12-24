# Benchmarks

All numbers come from `ecgmi.evaluate` / `ecgmi.external`; full outputs are in `experiments/reports/`.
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

Seed variance (E01/E03 configs retrained with seeds 1-4, E05-E12): MI vs all 0.9253 ± 0.0012, multi-label
0.9260 ± 0.0022 (mean ± SD over 5 seeds, fold-10 AUC).

Capacity: XResNet101 (E13, 33.3 M parameters, PTB-XL benchmark architecture, same protocol and head) reached
0.915, below the 0.23 M-parameter Inception (0.925). One-thread CPU latency, model only: E03 2.4 ms (0.97 MB ONNX),
XResNet101 47.1 ms (127 MB); `scripts/bench_latency.py`.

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

`python -m ecgmi.external C:/.../cinc2021 experiments/E03_... E00_...`

PhysioNet Challenge 2021 sets; no patient or hospital overlap with PTB-XL. Labels are the challenge's SNOMED
codes: MI = 164865005, 57054005, 54329005, 164867002 (any infarct, old or new, as in PTB-XL).
Thresholds and calibration are those fixed on PTB-XL fold 9; nothing is refit. Records shorter than 10 s,
with flat leads or NaN are refused, not scored (CPSC-Extra 22, Ningbo 1,576).
CPSC-Extra mirror verified byte-identical to PhysioNet; Ningbo mirror has identical signals and Dx codes.

| Set | ECGs (MI) | Model | AUC [95% CI] | AUC vs normal only | ECE |
|---|---|---|---|---|---:|
| CPSC-Extra (China) | 3,431 (1,501) | **E03** | 0.879 [0.867, 0.890] | n/a | 0.045 |
| | | E00 | 0.748 [0.732, 0.764] | n/a | 0.259 |
| Ningbo (China) | 33,329 (164) | **E03** | 0.937 [0.917, 0.954] | 0.981 | 0.142 |
| | | E00 | 0.891 [0.873, 0.907] | **0.991** | 0.313 |
| PTB Diagnostic (Berlin) | 516 (368) | **E03** | 0.870 [0.841, 0.899]* | 0.942 | 0.202 |
| | | E00 | 0.741 [0.690, 0.792]* | 0.942 | 0.212 |

\* PTB has several records per patient and the challenge headers carry no patient ID, so its record-level CIs
are too narrow.

Ningbo shows the core problem: E00 wins on MI vs normal and loses on MI vs everything. Its ECE is high at
0.5% prevalence; `--prevalence` re-weights for such settings.

E03 at PTB-XL thresholds (sensitivity on MI, FPR on the rest):

| Set | Cut | Sens. | FPR all | normal sinus | ST/T | conduction | hypertrophy |
|---|---|---:|---:|---:|---:|---:|---:|
| CPSC-Extra | `screen` | 0.967 | 0.543 | n/a | 0.474 | 0.745 | 0.527 |
| | `rule_in` | 0.734 | 0.154 | n/a | 0.137 | 0.274 | 0.209 |
| Ningbo | `screen` | 0.951 | 0.357 | 0.121 | 0.606 | 0.737 | 0.716 |
| | `rule_in` | 0.841 | 0.093 | 0.011 | 0.203 | 0.254 | 0.296 |
| PTB | `screen` | 0.886 | 0.378 | 0.125 | n/a | 0.500 (n=18) | n/a |
| | `rule_in` | 0.677 | 0.101 | 0.000 | n/a | 0.111 (n=18) | n/a |

E00 at its own `rule_in` on Ningbo flags 88% of conduction and 92% of hypertrophy ECGs without MI (E03: 25%, 30%).
Sensitivity transfers to CPSC-Extra and Ningbo but drops on PTB (0.886 at `screen`); false positives on
abnormal non-MI ECGs roughly double to triple.
E01, E02, E04 score within 0.01 AUC of E03 on both sets (full output: `experiments/reports/external_cpsc_ningbo.txt`).

Full outputs: `experiments/reports/external_ptb.txt`.

## Not comparable

`archive/keras` pipelines: MI vs NORM only, mixed split methods, AUC 0.92-0.996. E00's own MI-vs-NORM test AUC 0.979.
Those numbers exclude the ECGs that cause most false positives, so they say little about practical use.
