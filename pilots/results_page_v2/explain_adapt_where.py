"""Where does the probe's context-averaged advantage sit as a function of how the model adapts to the instruction?
TRAIN only, exploratory, no model fitting (cell-level effect and errors exported by explain_g_corrected.py with
MIFE_EXPLAIN_DUMP_CELLS=1; predictors as evaluated, out-of-fold per-type slopes).

Unit: a pool x exact-instruction GROUP (the three tasks of a pool under one instruction) in the adaptation-required subset
(all three tasks naturally satisfy the instruction in at most 5% of the 20 instruction-free responses).
  level   mean single-instruction violation rate over the three tasks (15 responses); natural compliance is ~0, so
          1 - level is the amount of adaptation. Bins fixed from the feature alone: adapts fully (0), mostly (0, 0.2],
          partial (0.2, 0.8), mostly fails [0.8, 1].
  spread  differences in adaptation between the three tasks: noise-free variance of the task deviations
          (products of the 2-response and 3-response halves), and the observed range for binning (0, (0, 0.4], > 0.4).
  outcome per group (means over its three cells, x1e3): context-averaged signal, text error, probe error,
          edge = text error - probe error; viol = mean violation rate in lists of two or more.
Tables: by level and by spread (pooled); type-adjusted contrasts (weighted least squares with instruction-type fixed
effects, optionally adding signal and viol); per-type level slopes. Pool bootstrap, 2,000 draws, seed 20261203.
  MIFE_K10_SPLIT=train [MIFE_EXPLAIN_BASE=table] PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_adapt_where.py
Writes tables/explain_adapt_where_{bins,adjusted,by_type}_train[_tbl].csv
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import explain_base as XB
assert os.environ.get("MIFE_K10_SPLIT", "train") == "train", "TRAIN only"
B, SEED, THR = 2000, 20261203, 0.05
FEAT, OUT = ROOT / "results/k10_paper/explain/features", HERE / "tables"
LEV = [("adapts fully", lambda x: x == 0), ("adapts mostly", lambda x: (x > 0) & (x <= 0.2)), ("partial", lambda x: (x > 0.2) & (x < 0.8)), ("mostly fails", lambda x: x >= 0.8)]
SPR = [("no task difference", lambda x: x == 0), ("small", lambda x: (x > 0) & (x <= 0.4)), ("large", lambda x: x > 0.4)]

def groups(gen):
    C = pd.read_parquet(ROOT / f"results/k10_paper/explain/cells/g_cells_{gen}_train{XB.SUF}.parquet")
    S = pd.read_parquet(FEAT / f"g2_cell_{gen}.parquet")[["task_key", "rule_id", "s_rate", "s_rate_a", "s_rate_b"]]
    N = pd.read_parquet(ROOT / f"pilots/awkwardness/data/scores/{gen}_cells.parquet")[["task_key", "rule_id", "n", "passes"]]
    for d in (C, S, N):
        d["task_key"] = d.task_key.astype(int)
    N["nc"] = N.passes / N.n
    D = C.merge(S, on=["task_key", "rule_id"], validate="one_to_one").merge(N[["task_key", "rule_id", "nc"]], on=["task_key", "rule_id"], validate="one_to_one")
    g = D.groupby(["group_id", "rule_id", "type_id"], sort=False)
    assert (g.size() == 3).all()
    da, db = D.s_rate_a - g.s_rate_a.transform("mean"), D.s_rate_b - g.s_rate_b.transform("mean")
    D["dd"] = da * db
    G = g.agg(sig=("sig", "mean"), eB=("err_B2", "mean"), eH=("err_H2", "mean"), viol=("viol_k2plus", "mean"), level=("s_rate", "mean"),
              rng=("s_rate", lambda x: x.max() - x.min()), spread_nf=("dd", "mean"), ncmax=("nc", "max")).reset_index()
    G = G[G.ncmax <= THR + 1e-12].reset_index(drop=True)
    for c in ("sig", "eB", "eH"):
        G[c] *= 1e3
    G["edge"] = G.eB - G.eH
    G["lev_bin"] = ""
    for nm, f in LEV:
        G.loc[f(G.level), "lev_bin"] = nm
    G["spr_bin"] = ""
    for nm, f in SPR:
        G.loc[f(G.rng), "spr_bin"] = nm
    return G

def boot(G, stat, rng):
    pools = sorted(G.group_id.unique())
    idx = {p: np.where(G.group_id.values == p)[0] for p in pools}
    pt = stat(G)
    draws = []
    for _ in range(B):
        ii = np.concatenate([idx[p] for p in rng.choice(pools, len(pools))])
        try:
            draws.append(stat(G.iloc[ii]))
        except Exception:
            pass
    A = pd.DataFrame(draws)
    return {k: (pt[k], np.nanquantile(A[k], 0.025), np.nanquantile(A[k], 0.975)) for k in pt}

def wls(G, cols):
    X = np.column_stack([pd.get_dummies(G.type_id).values.astype(float)] + [G[c].values.astype(float)[:, None] for c in cols])
    live = X.std(0) + np.abs(X.mean(0)) > 0
    b = np.zeros(X.shape[1])
    b[live] = np.linalg.lstsq(X[:, live], G.edge.values, rcond=None)[0]
    return dict(zip(cols, b[-len(cols):]))

bins, adj, bt = [], [], []
for gen in os.environ.get("MIFE_K10_GENS", "llama,gemma2b,gemma9b").split(","):
    G = groups(gen)
    rng = np.random.default_rng(SEED)
    tot_edge, tot_sig = G.edge.sum(), G.sig.sum()
    for kind, col, defs in (("level", "lev_bin", LEV), ("task spread", "spr_bin", SPR)):
        def stat(g_):
            o = {}
            for nm, _ in defs:
                x = g_[g_[col] == nm]
                o[f"{nm}|n_groups"] = len(x)
                o[f"{nm}|signal"] = x.sig.mean() if len(x) else np.nan
                o[f"{nm}|edge"] = x.edge.mean() if len(x) else np.nan
                o[f"{nm}|text_captured"] = 1 - x.eB.sum() / x.sig.sum() if len(x) else np.nan
                o[f"{nm}|probe_captured"] = 1 - x.eH.sum() / x.sig.sum() if len(x) else np.nan
                o[f"{nm}|edge_per_signal"] = x.edge.sum() / x.sig.sum() if len(x) else np.nan
                o[f"{nm}|share_of_edge"] = x.edge.sum() / g_.edge.sum()
                o[f"{nm}|share_of_signal"] = x.sig.sum() / g_.sig.sum()
                o[f"{nm}|share_of_groups"] = len(x) / len(g_)
                o[f"{nm}|viol"] = x.viol.mean() if len(x) else np.nan
            return o
        for k, (e, lo, hi) in boot(G, stat, rng).items():
            nm, q = k.split("|")
            bins.append(dict(split="train", generator=gen, by=kind, bin=nm, quantity=q, est=e, lo=lo, hi=hi))
    # type-adjusted: edge on level-bin indicators (reference: adapts fully) and noise-free task spread, instruction-type fixed effects
    G["z_spread"] = G.spread_nf / G.spread_nf.std()
    for nm, _ in LEV[1:]:
        G["L:" + nm] = (G.lev_bin == nm).astype(float)
    for model, extra in (("type FE", []), ("type FE + signal + violation rate", ["sig", "viol"])):
        cols = ["L:" + nm for nm, _ in LEV[1:]] + ["z_spread"] + extra
        for k, (e, lo, hi) in boot(G, lambda g_: wls(g_, cols), rng).items():
            adj.append(dict(split="train", generator=gen, model=model, term=k, est=e, lo=lo, hi=hi, n_groups=len(G)))
    # per type: mean edge in groups below / above the type's median level, and with / without task differences
    for ty, d in G.groupby("type_id"):
        if d.group_id.nunique() < 10:
            continue
        def st(g_):
            a, b_ = g_[g_.rng > 0], g_[g_.rng == 0]
            return {"edge_task_diff": a.edge.mean() if len(a) else np.nan, "edge_no_task_diff": b_.edge.mean() if len(b_) else np.nan,
                    "diff": (a.edge.mean() - b_.edge.mean()) if len(a) and len(b_) else np.nan,
                    "signal_task_diff": a.sig.mean() if len(a) else np.nan, "signal_no_task_diff": b_.sig.mean() if len(b_) else np.nan,
                    "n_task_diff": len(a), "n_no_task_diff": len(b_), "mean_level": g_.level.mean()}
        for k, (e, lo, hi) in boot(d, st, rng).items():
            bt.append(dict(split="train", generator=gen, type_id=ty, quantity=k, est=e, lo=lo, hi=hi))
    print(gen, "done", len(G), "groups", flush=True)
for nm, rows in (("bins", bins), ("adjusted", adj), ("by_type", bt)):
    pd.DataFrame(rows).to_csv(OUT / f"explain_adapt_where_{nm}_train{XB.SUF}.csv", index=False)
