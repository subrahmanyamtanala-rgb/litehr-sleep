# Running the revision experiments

Every number in the revised manuscript comes from these four steps. Nothing is typed
by hand: step 4 writes `paper/generated/*.tex` and the result figures, and the
manuscript reads them on the next `pdflatex` run.

## 0. Data (all open access on PhysioNet)
| Dataset | Version | Folder passed to the scripts |
|---|---|---|
| HMC sleep staging | 1.1 (all 151 recordings, ~ several GB) | `/data/hmc-sleep-staging/1.1` |
| Walch sleep-accel | 1.0.0 | `/data/sleep-accel` |
| BIDSleep | note which one you have: 1.0.0 or 1.0.1 | `/data/bidsleep-dataset/<version>` |
| MIT-BIH Arrhythmia (for R-peak validation) | 1.0.0 | `/data/mitdb` |

Use **all 151 HMC recordings**. The v2 run used a partial cache (only 12 test
recordings, which implies ~60 in total); the reviewer flagged this.

```
pip install -r requirements.txt wfdb
```

## 1. Load, cache and account (minutes)
```
python scripts/prepare_data.py --hmc /data/hmc-sleep-staging/1.1 \
    --walch /data/sleep-accel --bidsleep /data/bidsleep-dataset/1.0.1 --out cache/
```
Writes `cache/accounting.json` (found / included / excluded with reasons, participants,
beats rejected) and `cache/split.json` (participant IDs of train / val / test).

## 2. R-peak validation (minutes)
```
python scripts/validate_rpeaks.py --mitdb /data/mitdb --out results_rev/rpeaks_mitdb.json
python scripts/validate_rpeaks.py --hmc /data/hmc-sleep-staging/1.1 --n_hmc 20 --out results_rev/rpeaks_hmc.json
```

## 3. Train all configurations (long; resumable)
```
python scripts/run_revision.py --cache cache/ --out results_rev/
```
63 trainings + 3 baseline fits (core configs x 5 seeds, variants x 3 seeds).
On one CPU core a training of 40 x 100 steps takes roughly 10-15 min, so the full set
is about half a day. Finished (config, seed) files are skipped, so it can be stopped
and restarted, or split across terminals/machines that share `results_rev/`:
```
python scripts/run_revision.py --cache cache/ --out results_rev/ --configs full noCSA noMask noTCN unweighted noMask_unweighted hgb
python scripts/run_revision.py --cache cache/ --out results_rev/ --configs maskOnly maskDrop ffill interp
python scripts/run_revision.py --cache cache/ --out results_rev/ --configs aug_noise aug_gaps aug_sparse aug_quant
python scripts/run_revision.py --cache cache/ --out results_rev/ --configs norm_first60 norm_causal norm_population
```
Run the first line first: `full` also produces the int8 checks, the few-shot results
and `env.json` (CPU model, versions, latency, activation memory).

## 4. Tables, figures and macros (minutes)
```
python scripts/analyse_revision.py --cache cache/ --res results_rev/ \
    --tex ../paper/generated --fig ../paper/figures
cd ../paper && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```
The analysis can be run on partial results; missing configurations are left out of the
tables and their macros print as red placeholders.

## What to send back
`cache/accounting.json`, `cache/split.json`, the whole `results_rev/` folder except
`models/` (or zip it all), and `paper/generated/`. The red "Finalise after run" notes in
the manuscript are then replaced by text that matches the numbers.

## Smoke test (no data, ~5 min)
```
python scripts/prepare_data.py --synthetic --out cache_syn/
python scripts/run_revision.py --cache cache_syn/ --out rev_syn/ --quick
python scripts/analyse_revision.py --cache cache_syn/ --res rev_syn/ --tex /tmp/tex --fig /tmp/fig
```
Synthetic numbers are meaningless; they only check that the pipeline runs.
