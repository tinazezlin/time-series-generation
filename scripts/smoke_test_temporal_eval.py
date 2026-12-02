"""2-minute smoke test of the temporal evaluation on the server.

Exercises every component with tiny settings (3 futures contracts, NVG/HVG via
ts2g2, simple baselines, CatBoost with 50 iterations, logistic regression)
and writes to a throw-away directory. Run from the project root:

    PYTHONPATH=src:. python scripts/smoke_test_temporal_eval.py

If this prints "SMOKE TEST PASSED", launch the full Kedro run.
"""

import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, ".")

from financial_time_series_generation.temporal_eval import generators as G  # noqa: E402
from financial_time_series_generation.temporal_eval.evaluate import run_temporal_evaluation  # noqa: E402
from financial_time_series_generation.temporal_eval.futures_data import futures_window_store  # noqa: E402
from financial_time_series_generation.temporal_eval.report import write_report  # noqa: E402
from financial_time_series_generation.temporal_eval.windows import make_store  # noqa: E402

OUT = "/tmp/temporal_eval_smoke"
shutil.rmtree(OUT, ignore_errors=True)

raw_dir = "data/01_raw/futures"
if os.path.isdir(raw_dir) and any(f.endswith(".csv") for f in os.listdir(raw_dir)):
    store = futures_window_store(raw_dir, 20, "5min")
    keep = sorted(store["windows"])[:3]
    store["windows"] = {k: store["windows"][k][:200] for k in keep}
else:
    print("[smoke] no futures data found -> using a synthetic random-walk store")
    rng = np.random.default_rng(0)
    store = make_store("rw", 20, {f"S{i}": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (200, 20)), axis=1))
                                  for i in range(3)})

# 1) ts2g2 generators work and are deterministic
w = {k: v[:5] for k, v in store["windows"].items()}
for m in ("nvg", "hvg"):
    a, sec = G.generate(m, w, 0)
    b, _ = G.generate(m, w, 0)
    assert all(a[k].shape == w[k].shape for k in w), m
    assert all(np.allclose(a[k], b[k]) for k in w), f"{m} not deterministic"
    print(f"[smoke] {m}: OK ({sec:.2f}s for {sum(len(v) for v in w.values())} windows)")

# 2) full evaluation loop with real classifiers, tiny settings
cfg = dict(methods=["nvg", "hvg", "vrp", "return_shuffle", "block_bootstrap"], seeds=[0, 1],
           classifiers=["catboost", "logreg"], catboost={"iterations": 50, "early_stopping_rounds": 20},
           n_jobs=2, output_dir=f"{OUT}/res", synthetic_dir=f"{OUT}/syn",
           fidelity_max_windows=500, fidelity_graph_max_windows=100)
t = time.time()
df = run_temporal_evaluation(store, cfg)
assert len(df) == 2 * 5 * 2 * (1 + 5 * 2), f"unexpected number of results: {len(df)}"
assert df["auc"].notna().mean() > 0.9, "too many NaN AUCs"
# 3) resume: second call must not refit anything
t2 = time.time()
df2 = run_temporal_evaluation(store, cfg)
assert len(df2) == len(df) and time.time() - t2 < 30, "resume did not skip finished work"
write_report(f"{OUT}/res", f"{OUT}/rep")
print(f"[smoke] evaluation: {len(df)} results in {time.time() - t:.1f}s; tables in {OUT}/rep")
print("SMOKE TEST PASSED")
