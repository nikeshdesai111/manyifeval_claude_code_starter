"""E4 of PRESPEC_explain_gain (DRAFT on TRAIN; frozen before TEST): how much of the instruction-specific task
effect does awkwardness explain on its own, and is that confined to the large effects?

Run (TRAIN only until the spec is frozen), from the starter checkout:
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_e4.py
Writes tables/explain_e4_{split}.csv and explain_e4_by_type_{split}.csv. Reuses pilots/awkwardness/code/analysis.py
unchanged (primary awkwardness, per-type stacking; TRAIN out-of-fold, TEST with the saved TRAIN coefficients).

Target: the double-centred task x instruction residual r_obs (as in the awkwardness spec). For predictor p,
  pct_explained = 100 * (1 - sum (r_obs - d_p)^2 / sum r_obs^2)        per k, then averaged over k.
The target includes sampling noise, so the ceiling is below 100; predictors are compared on the same cells.
"Large" cells are defined WITHOUT the model's own outcomes: |mean r_obs of the other two models| >= 0.20.
Pool bootstrap, 2,000 draws, seed 20261203.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
sys.path.insert(0, str(HERE.parent / "awkwardness" / "code"))
import analysis as AN  # noqa: E402

PRED = ["A", "B2c", "H2c", "B2+A", "H2+A"]
CK = ["group_id", "config_id", "task_key", "rule_id"]
B, SEED, THR = 2000, 20261203, 0.20


def pct(D, m):
    """D: frame with k, group_id, r_obs, d_*; m: pool multiplicities (Series by group_id)."""
    w = D.group_id.map(m).values
    out = {}
    den = pd.Series(w * D.r_obs.values ** 2).groupby(D.k.values).sum()
    for p in PRED:
        num = pd.Series(w * (D.r_obs.values - D[f"d_{p}"].values) ** 2).groupby(D.k.values).sum()
        out[p] = float((100 * (1 - num / den)).mean())
    return out


def boot(D, label, rows, extra):
    pools = sorted(D.group_id.unique())
    pt = pct(D, pd.Series(1.0, index=pools))
    # per (pool, k) sums make the bootstrap cheap
    S = {"den": (D.r_obs ** 2).groupby([D.group_id, D.k]).sum().unstack(fill_value=0).reindex(pools).to_numpy()}
    for p in PRED:
        S[p] = ((D.r_obs - D[f"d_{p}"]) ** 2).groupby([D.group_id, D.k]).sum().unstack(fill_value=0).reindex(pools).to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(pools), size=(B, len(pools)))
    M = np.zeros((B, len(pools)))
    np.add.at(M, (np.repeat(np.arange(B), len(pools)), idx.ravel()), 1.0)
    den = M @ S["den"]
    for p in PRED:
        with np.errstate(invalid="ignore", divide="ignore"):
            bt = np.nanmean(100 * (1 - (M @ S[p]) / den), axis=1)
        bt = bt[np.isfinite(bt)]
        rows.append({**extra, "subset": label, "predictor": p, "pct_explained": pt[p], "lo": float(np.quantile(bt, 0.025)),
                     "hi": float(np.quantile(bt, 0.975)), "n_cells": len(D), "n_pools": len(pools)})


def main():
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    cells_tp = AN.cells_from_pairs(matches.load("task_pairs"))
    cells = AN.load_cells(GENS)
    fog = kdata.fold_of_group()
    CO = pd.read_csv(AN.TABLES / "awk_coefs_train.csv") if SPLIT == "test" else None
    frames = {}
    for gen in GENS:
        A = AN.awk_table(cells, gen)
        R = AN.cell_rates(gen, cells_tp)
        D = AN.residual_table(R, A, "primary")
        D = AN.stack_oof(D, fog) if SPLIT == "train" else AN.stack_apply(D, CO, gen, "primary")
        frames[gen] = D[CK + ["k", "type_id", "r_obs"] + [f"d_{p}" for p in PRED]].copy()
        del R, D
        gc.collect()
        print(gen, "cells", len(frames[gen]), flush=True)
    rows, trows = [], []
    for gen in GENS:
        D = frames[gen]
        others = [g for g in GENS if g != gen]
        c = None
        for o in others:
            s = frames[o].set_index(CK).r_obs.reindex(pd.MultiIndex.from_frame(D[CK])).values
            c = s if c is None else c + s
        D = D.assign(consensus=c / len(others))
        D = D[D.consensus.notna()]
        large = D.consensus.abs() >= THR
        extra = {"split": SPLIT, "generator": gen}
        boot(D, "all", rows, extra)
        boot(D[large], "large_by_other_models", rows, {**extra, "share_of_cells": float(large.mean())})
        boot(D[~large], "rest", rows, {**extra, "share_of_cells": float(1 - large.mean())})
        for ty, d in D.groupby("type_id"):
            if (d.r_obs ** 2).sum() > 0:
                boot(d, "all", trows, {**extra, "type_id": ty})
    OUT.mkdir(exist_ok=True)
    R_ = pd.DataFrame(rows)
    R_.to_csv(OUT / f"explain_e4_{SPLIT}.csv", index=False)
    pd.DataFrame(trows).to_csv(OUT / f"explain_e4_by_type_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 220):
        print(R_.pivot_table(index=["subset", "predictor"], columns="generator", values="pct_explained")[list(GENS)].round(1).to_string())


if __name__ == "__main__":
    main()
