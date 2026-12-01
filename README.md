# LiteHR-Sleep

Code, result files and analysis scripts for the article

> S. Tanala, **"Lightweight Sleep Staging from Heart Rate: Transfer from Clinical ECG to
> Smartwatch-Exported Heart Rate"** (manuscript under review).

A sleep-staging network with 18,876 parameters (69,144 multiply–accumulates per 30-s
epoch) that classifies wake / light / deep / REM from heart rate alone. It is trained
on ECG-derived heart rate from the open HMC database and applied, without labelled
target data, to Apple Watch heart rate from the Walch and BIDSleep datasets. The
repository contains everything needed to regenerate every table and figure in the
article from the public datasets.

**Archived version:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24728992.svg)](https://doi.org/10.5281/zenodo.24728992) — release v1.0.0, DOI [10.5281/zenodo.24728992](https://doi.org/10.5281/zenodo.24728992)

## Main results (5 seeds, 95 % participant-bootstrap CI)

| | HMC test (in-domain) | Walch (zero-shot) | BIDSleep (zero-shot) |
|---|---|---|---|
| Four-class Cohen's κ | 0.45 (0.40–0.49) | 0.29 (0.24–0.33) | 0.27 (0.24–0.30) |

All configurations, baselines and corrections are in `paper_tables/` and `results/revision/summary.json`.

## Data (not redistributed — all open access on PhysioNet)

| Dataset | Version | Role |
|---|---|---|
| HMC sleep staging database | 1.1 | training source (ECG) |
| Walch, sleep-accel | 1.0.0 | target (Apple Watch HR, PSG labels) |
| BIDSleep | 1.0.1 | target (Apple Watch HR, Dreem 2 EEG labels, `expert_label`) |
| MIT-BIH Arrhythmia Database | 1.0.0 | R-peak detector validation |

## Install

```
pip install -r requirements.txt wfdb
```
Tested with Python 3.11, PyTorch 2.x, NumPy 2.x on Windows 10 and Linux, CPU only.

## Reproduce

See [`RUN_REVISION.md`](RUN_REVISION.md) for the full procedure. In short:

```
python scripts/prepare_data.py   --hmc <HMC> --walch <WALCH> --bidsleep <BIDSLEEP> --out cache/
python scripts/validate_rpeaks.py --mitdb <MITDB> --out results_rev/rpeaks_mitdb.json
python scripts/validate_rpeaks.py --hmc <HMC> --n_hmc 20 --out results_rev/rpeaks_hmc.json
python scripts/run_revision.py   --cache cache/ --out results_rev/
python scripts/analyse_revision.py --cache cache/ --res results_rev/ --tex tables/ --fig figures/
python scripts/posthoc_v4.py --res results_rev/ --tex tables/   # participant-balanced kappa, combined configuration, selection checks
```
`run_revision.py` trains 63 models plus 3 baseline fits (about half a day on one CPU
core) and is resumable. `prepare_data.py` writes `cache/split.json`; the split used in
the article is included in `cache/` so it can be checked against a new run.

A synthetic smoke test (no data needed, a few minutes):
```
python scripts/prepare_data.py --synthetic --out cache_syn/
python scripts/run_revision.py --cache cache_syn/ --out rev_syn/ --quick
python scripts/analyse_revision.py --cache cache_syn/ --res rev_syn/ --tex /tmp/tex --fig /tmp/fig
```
Synthetic numbers are meaningless; they only check that the pipeline runs.

## Contents

| Path | What it is |
|---|---|
| `ppgsleep/` | signal processing, consumer-stream augmentation, model, training, statistics, baselines, int8 simulation, dataset loaders |
| `scripts/` | data preparation, R-peak validation, experiment runner, analysis (tables, figures, LaTeX macros), layer table |
| `cache/accounting.json`, `cache/split.json` | dataset accounting and the participant IDs of the train / validation / test split used in the article |
| `results/revision/` | results of the article: per-night predictions of every configuration and seed (`preds/`), few-shot runs, R-peak validation, environment report, summary |
| `paper_tables/` | the LaTeX tables and macros generated from `results/revision/` and used in the manuscript |
| `results/v2_single_seed/` | an earlier single-seed analysis on a partial HMC cache, kept for reference only; superseded by `results/revision/` |

Trained checkpoints are not included; they are re-created by `run_revision.py`.

## Citation

Please cite the article and this software archive (see `CITATION.cff`):

> Tanala, S. (2026). *LiteHR-Sleep: code and results for lightweight sleep staging from heart rate, transferred from clinical ECG to PPG-derived smartwatch data* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24728992

## License

MIT — see `LICENSE`. The datasets keep their own PhysioNet licences.
