# Cursor prompt: run the temporal-structure experiments (3rd revision round)

Copy everything inside the block below into Cursor (Agent mode). Open the project folder first, either locally or on the server via Remote-SSH. Before pasting, set the two values in **[brackets]**.

---

```text
You are working in a Kedro project for a research paper on synthetic financial time series
generation (graph-based generators NVG/HVG vs. baselines). Your job is to RUN the new
"temporal_eval" experiments end-to-end, monitor them, fix only genuine environment/runtime
problems, and report the results. Do not redesign the experiments.

## Context
- Project root: [ABSOLUTE PATH OF THE PROJECT, e.g. /home/joze/time-series-generation]
- Location of the confidential futures zip: [PATH TO historicaldata.zip]
- Read these files first, in this order, before running anything:
  1. docs/TEMPORAL_EVAL_RUN_GUIDE.md   (the authoritative run instructions)
  2. conf/base/parameters_temporal.yml (all experiment settings)
  3. src/financial_time_series_generation/temporal_eval/*.py and
     src/financial_time_series_generation/pipelines/temporal_evaluation/*.py
- The pipeline is CPU-only. Do NOT try to use or fix the GPU (the AMD GPU / ROCm stack
  is known to fail with HIP errors). Never import torch unless asked to enable sts/cgan.

## Hard rules
1. No shortcuts. The final results must come from `kedro run --pipeline temporal_eval`
   with the settings in conf/base/parameters_temporal.yml (5 seeds, all tasks, both
   classifiers, all datasets). Reduced settings are allowed ONLY for the smoke test.
2. Do not change experimental logic (tasks, labels, features, split, generators,
   CatBoost hyper-parameters, metrics). If you believe something is a bug, stop and explain
   it to me with file/line references and a proposed diff; do not apply it without approval.
   Pure environment fixes (missing package, PYTHONPATH, paths) are fine — tell me what you did.
3. The futures data are CONFIDENTIAL. Keep them only in data/01_raw/futures/. Never commit,
   upload, print raw rows to chat, or copy them anywhere else. Verify with
   `git status --short data/` that nothing under data/01_raw/futures or
   data/05_synthetic_data/temporal_eval is tracked.
4. Never delete anything in data/07_model_output/temporal_eval/ or
   data/05_synthetic_data/temporal_eval/ — these are the checkpoints that make the run
   resumable. If a run dies, just relaunch the same command; finished work is skipped.
5. Run long jobs with nohup in the background and log to logs/; never block the terminal
   for hours. Check progress periodically instead.

## Steps
1. Environment
   - Activate the project venv (e.g. `source ~/.venv/bin/activate` or `.venv/bin/activate`).
   - `export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH}"` (src = package, $PWD = vendored ts2g2).
   - Verify: `python -c "import catboost, sklearn, networkx, ts2g2, yfinance, kedro; print('ok')"`.
     Install anything missing with pip (into the venv) and tell me which packages you added.
2. Data
   - `mkdir -p data/01_raw/futures logs && unzip -o [PATH TO historicaldata.zip] -d data/01_raw/futures`
     (5 files historicaldata_<ConId>.csv expected).
   - Check data/03_sliced_data/sliced_data_20.pkl and sliced_data_60.pkl exist. If not, run
     `kedro run --pipeline data_preprocessing_only` (do NOT run data_preprocessing, it re-downloads).
   - Internet is needed once for the sector equities (Yahoo Finance); they are cached to
     data/02_intermediate/sector_prices.csv. If the download is rate-limited, wait and retry;
     do not reduce the ticker list without asking me.
3. Smoke test (≈2 min): `python scripts/smoke_test_temporal_eval.py`
   It must print "SMOKE TEST PASSED". If it fails, diagnose and report before continuing.
4. Full run, one dataset family at a time (smallest first, so problems surface early):
     nohup kedro run --pipeline temporal_eval --tags futures    > logs/te_futures.log 2>&1 &
   when finished:
     nohup kedro run --pipeline temporal_eval --tags sectors    > logs/te_sectors.log 2>&1 &
   when finished:
     nohup kedro run --pipeline temporal_eval --tags financials > logs/te_financials.log 2>&1 &
   when finished:
     kedro run --pipeline temporal_eval_report
   Expected total time: roughly one night (6–10 h) on an 8-core machine.
5. Monitoring (every ~30 min, or when I ask):
   - `pgrep -af "kedro run"` and `tail -n 30 logs/te_*.log`
   - `wc -l data/07_model_output/temporal_eval/*/results.jsonl`
     Each dataset/window directory is complete at 550 lines
     (5 seeds × 5 tasks × 2 classifiers × (1 real + 5 methods × 2 protocols)).
   - Watch memory with `free -h`. If the machine runs out of memory, lower
     `evaluation.n_jobs` (NVG/HVG workers) in parameters_temporal.yml and relaunch; tell me.
6. Sanity checks once everything is finished — report any violation:
   - every results.jsonl has 550 lines; no AUC is NaN (except where a training set had one class);
   - "real" (TRTR) AUCs are identical across methods for the same seed/task/classifier;
   - data/08_reporting/temporal_eval/ contains paired_overview_catboost.tex,
     auc_<dataset>_w<w>_catboost_synthetic.tex for every dataset/window, fidelity_*.tex,
     summary.csv, paired_vrp.csv, paired_return_shuffle.csv, paired_block_bootstrap.csv,
     runtime.csv.

## Report back to me (in chat, as markdown)
1. What you ran, any environment fixes or packages installed, total wall-clock time per family.
2. The dataset sizes from data/07_model_output/temporal_eval/*/dataset_summary.json
   (series and windows per split, per dataset/window).
3. The contents of data/08_reporting/temporal_eval/paired_overview_catboost.tex rendered as a
   markdown table, plus a short factual summary: for each task, on how many dataset/window
   combinations NVG and HVG are significantly better / not different / significantly worse
   than VRP, return shuffle and block bootstrap. State facts only; do not spin the results.
4. The fidelity table for futures_5min w20 and financials_daily w20 as markdown.
5. Any anomalies, warnings or suspicious numbers you noticed.
Finally, create a single archive with only the outputs I need (no raw or synthetic data):
   tar czf temporal_eval_results.tar.gz data/08_reporting/temporal_eval \
       data/07_model_output/temporal_eval/*/dataset_summary.json \
       data/07_model_output/temporal_eval/*/*.csv
and tell me its path.
```

---

## Optional add-on: include deep baselines (STS, cGAN)

Append this to the prompt only if you decide to add them. Expect extra hours of compute, and torch must be installed in its CPU build.

```text
Additional task: after the main run has finished, add the STS deep baseline to all datasets
and cGAN to the futures datasets only.
- In conf/base/parameters_temporal.yml set evaluation.methods to
  [nvg, hvg, vrp, return_shuffle, block_bootstrap, sts] and relaunch
  `kedro run --pipeline temporal_eval` (finished results are reused; only sts runs).
- Then run cGAN for futures only: temporarily set methods to [cgan] and run
  `kedro run --pipeline temporal_eval --tags futures`; restore the methods list afterwards.
- Force CPU: export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" before running.
- Re-run `kedro run --pipeline temporal_eval_report` and report as above.
```
