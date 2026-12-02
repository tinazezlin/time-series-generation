"""Resumable TSTR / TRTR / mixed evaluation over temporal tasks.

Protocol (per dataset and window size)
--------------------------------------
1. Chronological split of every series: train (earliest 70%), validation
   (next 10%), test (latest 20%) -- see ``windows.chronological_split``.
2. Generators only ever see real *train* windows (to create synthetic train
   data) and real *validation* windows (to create synthetic validation data).
   The real test period is never used for generation, which removes the
   generation/test overlap present when synthetic windows are derived from
   all real windows.
3. For each task, seed and classifier (CatBoost with the paper's
   hyper-parameters; L2 logistic regression as a sensitivity check):
     * real     (TRTR): train on real train, early-stop on real val
     * synthetic(TSTR): train on synthetic train, early-stop on synthetic val
     * mixed          : 50% real + 50% synthetic train/val (same sizes as real)
   Test is always the same real test set; metric = ROC AUC.
4. Generation is re-run per seed for stochastic generators, so the reported
   spread includes generator randomness, split-sampling randomness (mixed)
   and classifier randomness.

Checkpointing: every finished (method, seed) block is appended to
``results.jsonl``; on restart completed keys are skipped, and generated
synthetic windows are cached per (method, seed), so the run can be
interrupted (Ctrl-C / reboot) and resumed at any time.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import tasks as T
from .fidelity import fidelity_metrics
from .generators import generate
from .windows import chronological_split, store_summary

DEFAULT_CATBOOST = dict(depth=5, iterations=1000, early_stopping_rounds=100, l2_leaf_reg=5,
                        learning_rate=0.04, loss_function="Logloss", verbose=0)

T_CRIT_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
              10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045}


def t_crit(df: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except Exception:
        keys = [k for k in sorted(T_CRIT_975) if k <= df]
        return T_CRIT_975[keys[-1]] if keys else 12.706


# --------------------------------------------------------------------------- classifiers

def _fit_predict(clf: str, Xtr, ytr, Xva, yva, Xte, seed: int, catboost_params: dict, thread_count: int):
    if len(np.unique(ytr)) < 2:
        return None
    if clf == "catboost":
        from catboost import CatBoostClassifier
        params = {**DEFAULT_CATBOOST, **(catboost_params or {})}
        model = CatBoostClassifier(**params, random_seed=seed + 42, thread_count=thread_count,
                                   allow_writing_files=False)
        use_val = len(np.unique(yva)) == 2
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)] if use_val else None, use_best_model=use_val)
        return model.predict_proba(Xte)[:, 1]
    if clf == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=seed))
        model.fit(Xtr, ytr)
        return model.predict_proba(Xte)[:, 1]
    raise ValueError(clf)


def _auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    if p is None or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _subsample(X, y, max_rows: Optional[int], rng: np.random.Generator):
    if max_rows and len(y) > max_rows:
        idx = rng.choice(len(y), max_rows, replace=False)
        return X[idx], y[idx]
    return X, y


def _mix(Xr, yr, Xs, ys, rng):
    n = len(yr)
    if len(ys) == 0:
        return Xr, yr
    ir = rng.choice(n, n // 2, replace=False)
    is_ = rng.choice(len(ys), n - n // 2, replace=len(ys) < n - n // 2)
    X = np.vstack([Xr[ir], Xs[is_]])
    y = np.concatenate([yr[ir], ys[is_]])
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


# --------------------------------------------------------------------------- io helpers

def _read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _append_jsonl(path: str, rows: List[dict]):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# --------------------------------------------------------------------------- main runner

def run_temporal_evaluation(store: dict, cfg: dict) -> pd.DataFrame:
    """Evaluate all configured methods/tasks/seeds on one window store.

    ``cfg`` keys (see conf/base/parameters_temporal.yml): methods, tasks,
    seeds, classifiers, train_frac, val_frac, max_train_rows, catboost,
    thread_count, generator_kwargs, n_jobs, output_dir, cache_synthetic,
    fidelity_seeds, fidelity_max_windows.
    Returns the tidy per-run results for this store.
    """
    name = f"{store['name']}_w{store['window_size']}"
    out_dir = os.path.join(cfg.get("output_dir", "data/07_model_output/temporal_eval"), name)
    syn_dir = os.path.join(cfg.get("synthetic_dir", "data/05_synthetic_data/temporal_eval"), name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(syn_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "results.jsonl")
    fid_path = os.path.join(out_dir, "fidelity.jsonl")
    rt_path = os.path.join(out_dir, "runtime.jsonl")

    methods = list(cfg.get("methods", ["nvg", "hvg", "vrp", "return_shuffle", "block_bootstrap"]))
    task_list = list(cfg.get("tasks", T.TASKS))
    seeds = list(cfg.get("seeds", [0, 1, 2, 3, 4]))
    classifiers = list(cfg.get("classifiers", ["catboost", "logreg"]))
    max_rows = cfg.get("max_train_rows")
    threads = int(cfg.get("thread_count", -1))
    gen_kwargs_all = cfg.get("generator_kwargs", {}) or {}
    n_jobs = int(cfg.get("n_jobs", 1))
    fid_seeds = set(cfg.get("fidelity_seeds", [0]))

    split = chronological_split(store, cfg.get("train_frac", 0.7), cfg.get("val_frac", 0.1))
    tr, va, te = (split[k]["windows"] for k in ("train", "val", "test"))
    summary = {k: store_summary(split[k]) for k in split}
    with open(os.path.join(out_dir, "dataset_summary.json"), "w") as f:
        json.dump({"store": store_summary(store), "split": summary, "meta": store.get("meta", {})}, f, indent=2,
                  default=str)
    print(f"\n[temporal_eval] === {name}: " + ", ".join(f"{k}={v['n_windows']}" for k, v in summary.items()))

    thr = T.vol_thresholds_from(tr)
    real = {}
    for task in task_list:
        real[task] = {part: T.build_task_dataset(task, w, thr)[:2] for part, w in (("train", tr), ("val", va), ("test", te))}

    done = {(r["method"], r["seed"], r["task"], r["protocol"], r["classifier"]) for r in _read_jsonl(res_path)}
    done_fid = {(r["method"], r["seed"]) for r in _read_jsonl(fid_path)}

    # Noise floor for the fidelity metrics: real validation windows vs. real
    # training windows (a "perfect" generator cannot be expected to beat this).
    if ("real_val", 0) not in done_fid:
        fm = fidelity_metrics(tr, va, cfg.get("fidelity_max_windows", 3000),
                              cfg.get("fidelity_graph_max_windows", 1000), 0)
        _append_jsonl(fid_path, [{"dataset": store["name"], "window_size": store["window_size"],
                                  "method": "real_val", "seed": 0, **fm}])
        done_fid.add(("real_val", 0))

    def run_block(method: str, seed: int, synth: Optional[dict]):
        rows = []
        for task in task_list:
            (Xtr, ytr), (Xva, yva), (Xte, yte) = (real[task][p] for p in ("train", "val", "test"))
            rng = np.random.default_rng([seed, 17])
            Xtr_s, ytr_s = _subsample(Xtr, ytr, max_rows, rng)
            if synth is not None:
                Xs_tr, ys_tr = T.build_task_dataset(task, synth["train"], thr)[:2]
                Xs_va, ys_va = T.build_task_dataset(task, synth["val"], thr)[:2]
                Xs_tr, ys_tr = _subsample(Xs_tr, ys_tr, max_rows, rng)
                Xm_tr, ym_tr = _mix(Xtr_s, ytr_s, Xs_tr, ys_tr, rng)
                Xm_va, ym_va = _mix(Xva, yva, Xs_va, ys_va, rng)
                protocols = {"synthetic": (Xs_tr, ys_tr, Xs_va, ys_va), "mixed": (Xm_tr, ym_tr, Xm_va, ym_va)}
            else:
                protocols = {"real": (Xtr_s, ytr_s, Xva, yva)}
            for proto, (a, b, c, d) in protocols.items():
                for clf in classifiers:
                    if (method, seed, task, proto, clf) in done:
                        continue
                    t0 = time.time()
                    p = _fit_predict(clf, a, b, c, d, Xte, seed, cfg.get("catboost", {}), threads)
                    rows.append({
                        "dataset": store["name"], "window_size": store["window_size"], "method": method,
                        "seed": seed, "task": task, "protocol": proto, "classifier": clf,
                        "auc": _auc(yte, p), "n_train": int(len(b)), "n_test": int(len(yte)),
                        "pos_rate_train": float(np.mean(b)) if len(b) else float("nan"),
                        "pos_rate_test": float(np.mean(yte)) if len(yte) else float("nan"),
                        "fit_seconds": round(time.time() - t0, 2),
                    })
                    print(f"  {method:16s} seed={seed} {task:15s} {proto:9s} {clf:8s} AUC={rows[-1]['auc']:.4f}")
        if rows:
            _append_jsonl(res_path, rows)
            done.update((r["method"], r["seed"], r["task"], r["protocol"], r["classifier"]) for r in rows)

    for seed in seeds:
        run_block("real", seed, None)
        for method in methods:
            needed = any((method, seed, t, p, c) not in done for t in task_list
                         for p in ("synthetic", "mixed") for c in classifiers)
            needed_fid = seed in fid_seeds and (method, seed) not in done_fid
            if not (needed or needed_fid):
                continue
            cache = os.path.join(syn_dir, f"{method}_seed{seed}.pkl")
            if cfg.get("cache_synthetic", True) and os.path.exists(cache):
                with open(cache, "rb") as f:
                    synth = pickle.load(f)
            else:
                kw = {"n_jobs": n_jobs, **gen_kwargs_all.get(method, {})}
                print(f"[temporal_eval] generating {method} seed={seed} ...")
                s_tr, t_tr = generate(method, tr, seed, **kw)
                s_va, t_va = generate(method, va, seed + 10_000, **kw)
                synth = {"train": s_tr, "val": s_va}
                _append_jsonl(rt_path, [{"method": method, "seed": seed, "seconds_train": round(t_tr, 3),
                                         "seconds_val": round(t_va, 3),
                                         "n_windows": int(sum(len(v) for v in tr.values()) +
                                                          sum(len(v) for v in va.values()))}])
                if cfg.get("cache_synthetic", True):
                    with open(cache, "wb") as f:
                        pickle.dump(synth, f)
            if needed_fid:
                fm = fidelity_metrics(tr, synth["train"], cfg.get("fidelity_max_windows", 3000),
                                      cfg.get("fidelity_graph_max_windows", 1000), seed)
                _append_jsonl(fid_path, [{"dataset": store["name"], "window_size": store["window_size"],
                                          "method": method, "seed": seed, **fm}])
                done_fid.add((method, seed))
            run_block(method, seed, synth)

    df = pd.DataFrame(_read_jsonl(res_path))
    summarize(df).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    paired_vs(df, "vrp").to_csv(os.path.join(out_dir, "paired_vs_vrp.csv"), index=False)
    return df


# --------------------------------------------------------------------------- summaries

def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys = ["dataset", "window_size", "task", "classifier", "protocol", "method"]
    g = df.groupby(keys)["auc"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["ci95_half"] = [t_crit(max(int(n) - 1, 1)) * (s if np.isfinite(s) else 0) / math.sqrt(max(n, 1))
                        for s, n in zip(out["std"], out["count"])]
    return out


def paired_vs(df: pd.DataFrame, reference: str = "vrp", protocol: str = "synthetic") -> pd.DataFrame:
    """Per-seed paired AUC difference (method - reference) with a t-based 95% CI.
    Pairing on seed is valid because, for a given seed, both methods are
    evaluated on the identical real test set with the identical classifier seed."""
    if df.empty:
        return df
    d = df[df["protocol"] == protocol]
    ref = d[d["method"] == reference].set_index(["dataset", "window_size", "task", "classifier", "seed"])["auc"]
    rows = []
    for (ds, w, task, clf, m), grp in d[d["method"] != reference].groupby(
            ["dataset", "window_size", "task", "classifier", "method"]):
        diffs = []
        for _, r in grp.iterrows():
            k = (ds, w, task, clf, r["seed"])
            if k in ref.index:
                diffs.append(r["auc"] - ref.loc[k])
        diffs = np.array([x for x in diffs if np.isfinite(x)])
        if len(diffs) == 0:
            continue
        mean = diffs.mean()
        half = t_crit(len(diffs) - 1) * diffs.std(ddof=1) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
        rows.append({"dataset": ds, "window_size": w, "task": task, "classifier": clf, "method": m,
                     "reference": reference, "mean_diff": mean, "ci_lo": mean - half, "ci_hi": mean + half,
                     "n": len(diffs), "significant": bool(np.isfinite(half) and (mean - half > 0 or mean + half < 0))})
    return pd.DataFrame(rows)
