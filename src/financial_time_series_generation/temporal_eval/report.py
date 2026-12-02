"""Collect all temporal-evaluation runs and emit paper-ready tables."""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from .evaluate import paired_vs, summarize

METHOD_LABELS = {
    "real": "Real", "real_val": "Real (held-out)", "nvg": "NVG (ours)", "hvg": "HVG (ours)", "vrp": "VRP",
    "return_shuffle": "Return shuffle", "block_bootstrap": "Block bootstrap", "sts": "STS", "cgan": "cGAN",
}
TASK_LABELS = {
    "direction": "Direction", "momentum": "Momentum persist.", "acceleration": "Accel./decel.",
    "vol_expansion": "Vol. expansion", "vol_clustering": "Vol. clustering",
}


def _read_all(output_dir: str, fname: str) -> pd.DataFrame:
    rows = []
    for p in glob.glob(os.path.join(output_dir, "*", fname)):
        with open(p) as f:
            rows.extend(json.loads(l) for l in f if l.strip())
    return pd.DataFrame(rows)


def collect(output_dir: str = "data/07_model_output/temporal_eval") -> Dict[str, pd.DataFrame]:
    res = _read_all(output_dir, "results.jsonl")
    fid = _read_all(output_dir, "fidelity.jsonl")
    rt = _read_all(output_dir, "runtime.jsonl")
    return {"results": res, "summary": summarize(res), "paired_vrp": paired_vs(res, "vrp"),
            "paired_return_shuffle": paired_vs(res, "return_shuffle"),
            "paired_block_bootstrap": paired_vs(res, "block_bootstrap"), "fidelity": fid, "runtime": rt}


DATASET_LABELS = {"financials_daily": "Financials (1d)", "futures_1min": "Futures (1min)",
                  "futures_5min": "Futures (5min)"}


def _ds_label(ds: str) -> str:
    return DATASET_LABELS.get(ds, ds.replace("sector_", "") + " (1d)")


def latex_paired_overview(c: Dict[str, pd.DataFrame], classifier: str = "catboost") -> str:
    """Main-text table: paired TSTR AUC differences of NVG/HVG against each simple
    baseline, per dataset/window/task. '*' marks a 95% CI excluding zero."""
    comps = [("nvg", "vrp"), ("hvg", "vrp"), ("nvg", "return_shuffle"), ("hvg", "return_shuffle"),
             ("nvg", "block_bootstrap"), ("hvg", "block_bootstrap")]
    tabs = {"vrp": c["paired_vrp"], "return_shuffle": c["paired_return_shuffle"],
            "block_bootstrap": c["paired_block_bootstrap"]}
    head = " & ".join(f"{METHOD_LABELS[a].split()[0]}$-${'VRP' if b == 'vrp' else ('RS' if b == 'return_shuffle' else 'BB')}"
                      for a, b in comps)
    lines = ["\\begin{tabular}{llc" + "c" * len(comps) + "}", "\\toprule",
             "Dataset & Task & $n$ & " + head + " \\\\", "\\midrule"]
    base = tabs["vrp"]
    if base.empty:
        return "% no paired results yet"
    keys = base[base.classifier == classifier][["dataset", "window_size", "task"]].drop_duplicates()
    keys["t_order"] = keys.task.map({t: i for i, t in enumerate(TASK_LABELS)})
    for (ds, w, task) in keys.sort_values(["dataset", "window_size", "t_order"])[["dataset", "window_size", "task"]].itertuples(index=False):
        cells = []
        for a, b in comps:
            t = tabs[b]
            r = t[(t.dataset == ds) & (t.window_size == w) & (t.task == task) & (t.classifier == classifier) & (t.method == a)] if not t.empty else t
            if len(r) == 0:
                cells.append("--")
            else:
                v, sig = float(r.mean_diff.iloc[0]), bool(r.significant.iloc[0])
                cells.append(f"{v:+.3f}" + ("$^{*}$" if sig else ""))
        lines.append(f"{_ds_label(ds)} & {TASK_LABELS[task]} & {w} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def _fmt(m, h):
    return "--" if not np.isfinite(m) else (f"{m:.3f} $\\pm$ {h:.3f}" if np.isfinite(h) else f"{m:.3f}")


def latex_auc_table(summary: pd.DataFrame, dataset: str, window: int, classifier: str = "catboost",
                    protocol: str = "synthetic", methods: List[str] = None) -> str:
    s = summary[(summary.dataset == dataset) & (summary.window_size == window) & (summary.classifier == classifier)]
    methods = methods or [m for m in METHOD_LABELS if m in set(s.method)]
    tasks = [t for t in TASK_LABELS if t in set(s.task)]
    lines = ["\\begin{tabular}{l" + "c" * len(methods) + "}", "\\toprule",
             "Task & " + " & ".join(METHOD_LABELS[m] for m in methods) + " \\\\", "\\midrule"]
    for t in tasks:
        cells, vals = [], []
        for m in methods:
            proto = "real" if m == "real" else protocol
            r = s[(s.task == t) & (s.method == m) & (s.protocol == proto)]
            mval = float(r["mean"].iloc[0]) if len(r) else np.nan
            hval = float(r["ci95_half"].iloc[0]) if len(r) else np.nan
            vals.append(mval if m != "real" else -np.inf)
            cells.append(_fmt(mval, hval))
        best = int(np.nanargmax(vals)) if np.isfinite(np.nanmax(vals)) else -1
        if best >= 0:
            cells[best] = "\\textbf{" + cells[best] + "}"
        lines.append(TASK_LABELS[t] + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def latex_fidelity_table(fid: pd.DataFrame, dataset: str, window: int) -> str:
    f = fid[(fid.dataset == dataset) & (fid.window_size == window)].groupby("method").mean(numeric_only=True)
    cols = [("w1_returns", "W1(r)"), ("acf1_r_absdiff", "$|\\Delta$ACF$_1(r)|$"),
            ("acf_abs_r_absdiff", "$|\\Delta$ACF$(|r|)|$"), ("momentum_rate_absdiff", "$|\\Delta$mom.$|$"),
            ("nvg_degree_l1", "NVG deg. L1"), ("hvg_degree_l1", "HVG deg. L1")]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Method & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for m in [m for m in METHOD_LABELS if m in f.index]:
        lines.append(METHOD_LABELS[m] + " & " + " & ".join(
            f"{f.loc[m, c]:.4f}" if c in f.columns and np.isfinite(f.loc[m, c]) else "--" for c, _ in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def write_report(output_dir: str = "data/07_model_output/temporal_eval",
                 report_dir: str = "data/08_reporting/temporal_eval") -> pd.DataFrame:
    os.makedirs(report_dir, exist_ok=True)
    c = collect(output_dir)
    for k, v in c.items():
        if isinstance(v, pd.DataFrame) and not v.empty:
            v.to_csv(os.path.join(report_dir, f"{k}.csv"), index=False)
    s = c["summary"]
    if s.empty:
        print("[report] no results yet")
        return s
    for (ds, w) in s[["dataset", "window_size"]].drop_duplicates().itertuples(index=False):
        for clf in s.classifier.unique():
            for proto in ("synthetic", "mixed"):
                tex = latex_auc_table(s, ds, w, clf, proto)
                with open(os.path.join(report_dir, f"auc_{ds}_w{w}_{clf}_{proto}.tex"), "w") as f:
                    f.write(tex)
        if not c["fidelity"].empty:
            with open(os.path.join(report_dir, f"fidelity_{ds}_w{w}.tex"), "w") as f:
                f.write(latex_fidelity_table(c["fidelity"], ds, w))
    for clf in s.classifier.unique():
        with open(os.path.join(report_dir, f"paired_overview_{clf}.tex"), "w") as f:
            f.write(latex_paired_overview(c, clf))
    # compact cross-dataset view: synthetic-only CatBoost AUC per task, method
    piv = s[(s.protocol.isin(["synthetic", "real"])) & (s.classifier == "catboost")].pivot_table(
        index=["dataset", "window_size", "task"], columns="method", values="mean")
    piv.to_csv(os.path.join(report_dir, "overview_synthetic_catboost.csv"))
    print(f"[report] wrote tables to {report_dir}")
    return s
