# Paper Revisions — Status & Handoff

This file is the entry point for resuming revision work on a different
machine. Read this first.

## What we are doing
Revising the JDIQ submission **"Fiaingen: A financial time series
generative method matching real-world data quality"** (manuscript ID
`JDIQ-2026-02-RP-0013`). Both reviewers asked for major revision; the
manuscript PDF lives at `JDIQ-2026-02-RP-0013_Proof_hi.pdf` (gitignored;
local only). All revision work happens on the `revisions` branch.

## What the reviewers asked for (1-paragraph summary)

* **Reviewer 1** — 4 missing citations: Cont 2001 (stylized facts),
  Sakoe & Chiba 1978 (DTW), van der Maaten & Hinton 2008 (t-SNE),
  Dorogush et al. 2017 (CatBoost — shows up as `[?]` in the PDF).
  Plus errata: ref [5] is a placeholder ("John Doe and Jane Smith"),
  refs [14]/[15] are duplicate, Table 2 is truncated.
* **Reviewer 2** — substantive concerns: (1) no rigorous quality metrics
  beyond t-SNE; (2) dataset design decisions unjustified
  (sectors / window sizes / ticker counts); (3) CatBoost results lack
  alternative metrics, classifier sensitivity, hyperparameter disclosure,
  confidence intervals, statistical tests; (4) no runtime scaling
  analysis (no window-size comparison, no theoretical O(n²) discussion
  for NVG); (5) results "should be apples-to-apples on a common ticker
  subset."

## Where we are right now

| Status | Item |
|---|---|
| ✅ done | New quality-metric pipeline (MMD, Wasserstein-marginal, Wasserstein-sliced, TimeGAN discriminative, TimeGAN predictive) for every method × window |
| ✅ done | Result CSVs committed: `data/07_model_output/evaluation_metrics/evaluation_metrics_w{20,60}.csv` |
| ✅ done | Generative-method audit (TimeGAN, cGAN, STS) — no conceptual bugs found, see below |
| ⏳ next | Apples-to-apples re-run of the new metrics on the common 160-ticker subset |
| ⏳ next | Classification additions (F1, PR-AUC, balanced accuracy, class balance, classifier sensitivity, repeated runs + CI + Wilcoxon, hyperparameter disclosure) |
| ⏳ next | Runtime scaling (NVG O(n²) curve, window-60 numbers, parallel-vs-serial breakdown) |
| ⏳ optional | One-sector sanity check (NVG/HVG only on a different sector) |
| ⏳ optional | Common-small-subset cGAN runtime benchmark |
| 🔜 last | Manuscript edits (citations, errata, all justification text) |

Total remaining code-only effort: **~3 focused working days** + ~2 days
passive wall-clock if the optional cGAN benchmark is run.

## Key results so far (w20)

cGAN (0.014) and DiffusionTS (0.017) beat the graph methods on
MMD; NVG/HVG/VRP cluster around 0.04. **The story is:** deep generative
models look more like real data on distribution-similarity metrics, but
the paper's downstream-utility result (CatBoost ROC AUC) favours graph
methods. These are complementary, not contradictory — frame the paper as
"optimising for utility over visual fidelity." Full numbers in
`data/07_model_output/evaluation_metrics/evaluation_metrics_w20.csv`.

## Generative-method audit findings

No conceptual bugs in TimeGAN, cGAN, or STS implementations — see the
detailed audit in the conversation log. The three things that should be
**disclosed in the paper text** (not fixed in code):

1. **STS uses `Sum([AR(1), Seasonal(num_seasons=5)])`** — the paper §5.1.3
   describes only the trend choice and omits the seasonal term. The
   `# Simpler model: Remove seasonal component` comment in
   `nodes/STS.py:51` is a stale note; the seasonal was always active and
   is consistent across `nodes/STS.py`, `STS_experiments.py`, and
   `STS_experiments.ipynb` cells 83-86, 138-141. Add one sentence to
   §5.1.3 disclosing the seasonal.
2. **STS's `generate()` returns a 20-step forecast** (i.e. for input
   window `[t, t+19]`, synthetic = `[t+20, t+39]`), not a posterior
   re-sample of the same window. Disclose this in §5.1.3.
3. **TimeGAN flattens 130 per-ticker windows into one continuous series
   and re-slices** with stride 1 (Yoon et al. convention) — standard,
   most TimeGAN papers don't disclose it either; safe to keep silent.

Also: paper §5.1.2 cites the cGAN architecture as `cgan_base_c4_11` —
the actual `tsgm` name is `cgan_base_c4_l1` (lowercase L, not 11). Fix
in the paper.

## How to resume on another machine

```bash
git clone git@github.com:tinazezlin/time-series-generation.git
cd time-series-generation
git checkout revisions

# Pull large pickles from the SSH server (data/ is gitignored).
# Minimum files needed for the evaluation_metrics pipeline:
#   data/03_sliced_data/sliced_data_dict_{20,60}.pkl
#   data/05_synthetic_data/*.pkl (all method × window combos)

python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install "kedro~=0.19.11" \
  "kedro-datasets[pandas-csvdataset,pandas-exceldataset,pandas-parquetdataset]>=3.0" \
  "scikit-learn~=1.5.1" "numpy<2" pandas scipy tensorflow openpyxl
.venv/bin/pip install --no-deps -e .

# Re-run the new metrics:
.venv/bin/python scripts/run_evaluation_metrics.py
```

The `kedro run --pipeline evaluation_metrics` form also works **on the
SSH server** (where the full project dep stack lives: tsgm, ts2g2,
dtaidistance, catboost, yfinance, etc.). The standalone driver
(`scripts/run_evaluation_metrics.py`) is what you use locally without
that stack — it bypasses Kedro's registry to avoid the missing-imports
chain.

## Key files added during the revision (all on `revisions` branch)

- `src/financial_time_series_generation/nodes/evaluation_metrics.py` —
  pure metric functions + orchestrator.
- `src/financial_time_series_generation/pipelines/evaluation_metrics/` —
  Kedro wiring (10 nodes for w20 + 3 for w60 + 2 aggregators).
- `scripts/run_evaluation_metrics.py` — standalone driver.
- `data/07_model_output/evaluation_metrics/*.csv` — first results.
- `notebooks/segment_failure_analysis.ipynb` +
  `notebooks/ts2g2_natural_visibility_100_examples.py` — segment-level
  failure analysis kept from the pre-revision exploration (may be useful
  when writing the limitations / scope discussion).

## When in doubt
The PDF of the submitted paper and the reviewer comments are the
source of truth for what the revision must address. The PDF is at
`JDIQ-2026-02-RP-0013_Proof_hi.pdf` (gitignored, not on GitHub —
fetch from the SSH server if missing locally).
