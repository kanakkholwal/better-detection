# Data protocol

## Source

- PTB-XL v1.0.1, Kaggle mirror `khyeh0719/ptb-xl-dataset` (what E00 was trained on). 21,837 ECGs, 10 s, 12 leads.
- `ecgmi` reads the 100 Hz files (`records100/`), in mV, no filtering.
- `--data-root DIR` uses a local copy; otherwise `kagglehub` downloads it.
- First load reads every WFDB file once (about 8 min on Windows) into `<data-root>/../ptbxl_signal_cache/`.
  The cache key is the hash of `ptbxl_database.csv`, so another release builds its own cache. Override with `ECGMI_CACHE`.

## Splits

| | Folds | Use |
|---|---|---|
| train | 1-8 | fitting |
| val | 9 | early stopping, thresholds |
| test | 10 | reporting only |

- PTB-XL's `strat_fold` never splits a patient; `official_folds` asserts it.
- **E00 is the exception.** It used its own patient-wise `GroupShuffleSplit` on MI+NORM records only.
  Many fold-10 patients were in E00's training set.
- `ecgmi.evaluate` therefore scores every model on fold-10 patients E00 never saw.
  It first re-derives E00's split and checks it against E00's saved validation labels.
  If that check fails, the PTB-XL copy differs from E00's. Use the Kaggle copy; do not remove the check.

## Labels

- Superclasses (`MI`, `NORM`, `STTC`, `HYP`, `CD`) from `scp_statements.csv`, diagnostic codes only, any likelihood.
- A record can carry several superclasses. "STTC, no MI" means STTC present and MI absent.
- **Task `mi_vs_rest`:** MI vs every other record, nothing dropped.
  E00's MI vs NORM drops ~31% of PTB-XL (records with neither, or both), mostly abnormal ECGs without MI.
- **Infarct regions** come from the codes, not PTB-XL's `diagnostic_subclass`. That column files ILMI, IPLMI and IPMI
  under inferior only, leaving 201 lateral and 17 posterior records. Region sets are in `ecgmi/data/ptbxl.py`.

| Region | Records | Fold 10 |
|---|---:|---:|
| anterior | 3,084 | 308 |
| inferior | 3,281 | 328 |
| lateral | 1,193 | 119 |
| posterior | 101 | 10 |

Posterior fold-10 numbers are noise (n=10).

## Caveats

- MI labels include old and undated infarcts (`infarction_stadium1`, mostly "unknown"). A flag does not mean acute MI.
- Labels come from cardiologist reports of the ECG itself, not from troponin or angiography.
- PTB-XL comes from one manufacturer's devices (Schiller) in Germany, 1989-1996. Real-world performance on other
  devices and populations is unmeasured until an external dataset is added.
