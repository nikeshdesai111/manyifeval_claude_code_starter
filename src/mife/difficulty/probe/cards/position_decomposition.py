"""Where and how the probes win on position (exploratory; spec: PRESPEC_position_decomposition.md).

(a) Delta-MSE skill on Evaluation 2 position pairs (k >= 3), split into last-slot pairs (j = k) and other pairs (j < k).
(b) The same after demeaning shifts within (rule type, k, i, j), plus the correlation of predicted vs observed demeaned
    shifts (direction test). Equal weight per k, then pool -> task -> context -> pair; paired pool bootstrap
    (B = 10,000, seed 20261203). Runs on the Mac (needs labels and predictions):

  cd ~/Documents/manyifeval_difficulty   (difficulty build; TEST only after its prespec)
  for s in train test; do MIFE_DPROBE_SPLIT=$s MIFE_DPROBE_GENS=llama,gemma2b,gemma9b PYTHONPATH=src \
      .venv/bin/python -m mife.difficulty.probe.cards.position_decomposition; done

Writes results/difficulty/probe/cards/position_decomposition_{split}.csv and prints a compact summary.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from mife.difficulty.probe.ev import eval2, matches
from mife.difficulty.probe.ev.common import COMPS, GENS, PREDS, data
from mife.difficulty.probe.ev.paths import SPLIT
from mife.difficulty.probe.ev.stats import Boot, estimate, group_table

from mife.difficulty.probe.ev.paths import EVAL_DIR as _EV  # noqa: E402
OUT = _EV / "cards"
LEVELS = ["task_key", "ctx", "pair_id"]


def pairs_table(d):
    x, _ = eval2._rates(d)
    cells = matches.load("position_cells")
    cells = cells[cells.k >= 3]
    key = pd.MultiIndex.from_arrays([cells.prompt_id, cells.rule_id])
    vals = ["p"] + [f"q_{p}" for p in PREDS]
    cells = cells.assign(p=x.p_obs.reindex(key).values, **{f"q_{p}": x[p].reindex(key).values for p in PREDS})
    assert cells[vals].notna().all().all()
    C = cells.groupby(["ctx", "slot"])[vals].mean()
    P = matches.load("position_pairs")
    P = P[P.k >= 3].reset_index(drop=True)
    ci = C.reindex(pd.MultiIndex.from_arrays([P.ctx, P.i]))
    cj = C.reindex(pd.MultiIndex.from_arrays([P.ctx, P.j]))
    P["dobs"] = cj.p.values - ci.p.values
    for p in PREDS:
        P[f"d_{p}"] = cj[f"q_{p}"].values - ci[f"q_{p}"].values
    assert P.dobs.notna().all()
    return P


def demean(P):
    cols = ["dobs"] + [f"d_{p}" for p in PREDS]
    g = P.groupby(["type_id", "k", "i", "j"])[cols].transform("mean")
    Q = P.copy()
    Q[cols] = P[cols].values - g.values
    return Q


def score(P, subset, version, boot, gen):
    rows = []
    D = P.copy()
    for p in PREDS:
        D[f"se_{p}"] = (D[f"d_{p}"] - D.dobs) ** 2
    cols = [f"se_{p}" for p in PREDS]
    if version == "demeaned":
        D["oo"] = D.dobs ** 2
        for p in PREDS:
            D[f"pp_{p}"] = D[f"d_{p}"] ** 2
            D[f"op_{p}"] = D[f"d_{p}"] * D.dobs
        cols += ["dobs", "oo"] + [f"d_{p}" for p in PREDS] + [f"pp_{p}" for p in PREDS] + [f"op_{p}" for p in PREDS]
    tabs = group_table(D, cols, ["k"], LEVELS)

    def corr(m, p):
        cov = m[f"op_{p}"] - m[f"d_{p}"] * m["dobs"]
        vx = m[f"pp_{p}"] - m[f"d_{p}"] ** 2
        vy = m["oo"] - m["dobs"] ** 2
        return cov / np.sqrt(vx * vy)
    for cid, comp, cand, _, prim in COMPS:
        base = dict(split=SPLIT, generator=gen, subset=subset, version=version, comparison=cid, comparator=comp,
                    candidate=cand, primary=prim, n_pairs=len(D), n_pools=D.group_id.nunique())
        r = estimate(tabs, boot, lambda m: 1e3 * (m[f"se_{comp}"] - m[f"se_{cand}"]), with_loo=False)
        rows.append({**base, "metric": "dmse_x1e3", "est": r["est"], "lo": r["lo"], "hi": r["hi"]})
        r = estimate(tabs, boot, lambda m: 100 * (m[f"se_{comp}"] - m[f"se_{cand}"]) / m[f"se_{comp}"], with_loo=False)
        rows.append({**base, "metric": "pct_error_reduction", "est": r["est"], "lo": r["lo"], "hi": r["hi"]})
        if version == "demeaned":
            for name, fn in (("corr_candidate", lambda m: corr(m, cand)), ("corr_comparator", lambda m: corr(m, comp)),
                             ("corr_diff", lambda m: corr(m, cand) - corr(m, comp))):
                r = estimate(tabs, boot, fn, with_loo=False)
                rows.append({**base, "metric": name, "est": r["est"], "lo": r["lo"], "hi": r["hi"]})
    return rows


def run():
    rows = []
    for gen in GENS:
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        P = pairs_table(d)
        del d
        gc.collect()
        for version, X in (("raw", P), ("demeaned", demean(P))):
            for subset, mask in (("all", np.ones(len(X), bool)), ("last", (X.j == X.k).values), ("other", (X.j < X.k).values)):
                rows += score(X[mask], subset, version, boot, gen)
        print(gen, "done", flush=True)
        del P
        gc.collect()
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / f"position_decomposition_{SPLIT}.csv", index=False)
    show = R[R.comparison.isin(["#2", "#3", "#4"]) & R.metric.isin(["dmse_x1e3", "pct_error_reduction", "corr_diff"])]
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(show[["split", "generator", "version", "subset", "comparison", "metric", "est", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
