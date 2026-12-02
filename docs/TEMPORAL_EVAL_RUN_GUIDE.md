# Temporal-structure evaluation (3rd revision round) — run guide

What this adds, in response to the final-round comments:

| Reviewer request | Implementation |
|---|---|
| Tasks beyond binary price direction, where temporal structure matters | 4 new tasks from the partner's pattern families: momentum persistence (1a), acceleration/deceleration (1c/1d), volatility expansion/contraction (2b/2c), volatility clustering (2a) — `temporal_eval/tasks.py` |
| Datasets beyond daily prices and one sector | Daily equities from 4 non-financial sectors (Technology, Healthcare, Energy, Utilities; Yahoo Finance) + intraday (1-min and 5-min) commodity futures from the partner |
| When graph-based generation should be preferred over simpler alternatives | Two more simple baselines next to VRP (return shuffle, block bootstrap), temporal/graph fidelity metrics, paired tests vs. VRP → decision guidance in the paper |
| (R1) formal definition of the evaluation framework | Paper only (Sec. 5.1) |

Everything is CPU-only (no GPU, no torch needed). Deep baselines (`sts`, `cgan`) can be added to `methods`, but are off by default.

## 1. Put the data in place (once)

```bash
cd ~/time-series-generation          # project root on the server
mkdir -p data/01_raw/futures
# copy historicaldata.zip to the server first (it is confidential: do not commit it)
unzip -o historicaldata.zip -d data/01_raw/futures
ls data/01_raw/futures                # 5 x historicaldata_<ConId>.csv
git status --short data/01_raw/futures   # must print nothing (git-ignored)
```

The Financials dataset is read from the existing `data/03_sliced_data/sliced_data_{20,60}.pkl`. If those are missing, run `kedro run --pipeline data_preprocessing_only` first.

The sector equities are downloaded from Yahoo Finance on the first run and cached in `data/02_intermediate/sector_prices.csv` (needs internet once; later runs never re-download unless `refresh: true`).

## 2. Environment

```bash
source ~/.venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH}"   # src for the package, $PWD for ts2g2
python -c "import catboost, sklearn, ts2g2, yfinance; print('deps ok')"
```

## 3. Smoke test (about 2 minutes)

```bash
python scripts/smoke_test_temporal_eval.py
```

It must end with `SMOKE TEST PASSED`.

## 4. Full run

```bash
mkdir -p logs
nohup kedro run --pipeline temporal_eval > logs/temporal_eval.log 2>&1 &
tail -f logs/temporal_eval.log
```

Or run one dataset family at a time:

```bash
kedro run --pipeline temporal_eval --tags futures      # ~30-60 min
kedro run --pipeline temporal_eval --tags sectors      # ~1.5-2 h (+ download)
kedro run --pipeline temporal_eval --tags financials   # ~4-6 h
kedro run --pipeline temporal_eval_report              # rebuild tables from checkpoints
```

The times are rough estimates for the 8-core / 16-thread workstation. Expect the whole run to take one night (about 6–10 h). The main knobs, all in `conf/base/parameters_temporal.yml`:

- `max_train_rows` (default 60000) caps the CatBoost training size per fit.
- `seeds` is 5 by default; use `[0, 1]` for a quick pass.
- `n_jobs` sets the number of parallel NVG/HVG generation workers.
- `financials.ticker_file` restricts the tickers, e.g. to the 160-ticker list.

### Checkpoint / resume

Every finished `(dataset, window, method, seed, task, protocol, classifier)` result is appended to
`data/07_model_output/temporal_eval/<dataset>_w<w>/results.jsonl`, and synthetic windows are cached per `(method, seed)`.
If the run stops (Ctrl-C, reboot, OOM), just launch the same command again: finished work is skipped.

Progress:

```bash
wc -l data/07_model_output/temporal_eval/*/results.jsonl
```

Each dataset/window needs `seeds × tasks × classifiers × (1 + 2 × methods)` = 5×5×2×11 = **550** lines.

## 5. Outputs (what goes into the paper)

`data/08_reporting/temporal_eval/`:

- `auc_<dataset>_w<w>_catboost_synthetic.tex` holds TSTR ROC AUC (mean ± 95% CI over 5 seeds) for each task and method. These go into the new Tables 10–12.
- `auc_..._mixed.tex` and `auc_..._logreg_*.tex` hold the mixed-data results and the classifier sensitivity check.
- `paired_vrp.csv` and `paired_return_shuffle.csv` hold paired per-seed differences against the simple baselines, with 95% CI and a `significant` flag. These are the key numbers for the guidance section.
- `fidelity_<dataset>_w<w>.tex` holds the temporal and graph fidelity metrics, including the "Real (held-out)" noise floor (new Table 13).
- `overview_synthetic_catboost.csv` gives one table across everything.
- `runtime.csv` holds generation time per method.

Send me the whole `data/08_reporting/temporal_eval/` folder, plus `data/07_model_output/temporal_eval/*/dataset_summary.json`. From those, the `\TBD{}` placeholders in the paper can be filled in.

## 6. Protocol details (for reference)

- **Chronological split per series:** the earliest 70% of windows go to train, the next 10% to validation, and the latest 20% to test. Generators only see real train windows (for synthetic train) and real validation windows (for synthetic validation). The real test period is never used for generation.
- **Labels and features:** the label comes from the window's suffix (the last `h` steps; `h` = 5 for w=20 and 15 for w=60; `h` = 1 for direction). Features are 24 scale-free statistics of the prefix, based on log returns. For synthetic data, both are computed from the synthetic window.
- **Futures windows:** they never cross a trading-session gap (more than 30 minutes without bars). Stale windows, with more than 50% zero returns, are dropped.
- **Confidentiality:** futures contracts are anonymised as Futures-A…E. The raw CSVs and all synthetic windows derived from them stay git-ignored.
