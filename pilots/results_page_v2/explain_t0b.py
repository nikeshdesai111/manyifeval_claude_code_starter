"""T0b of the task-explanation plan (DRAFT on TRAIN; frozen before TEST): how much of the task x instruction effect is
the same in every instruction list, and where does the probe's edge sit?

Run (TRAIN only until the spec is frozen), from the starter checkout:
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_t0b.py
Writes tables/explain_t0b_{split}.csv. Saved predictions and stored verifier outcomes only.

Target r_obs: double-centred task x instruction residual within (pool, configuration), as in the awkwardness spec.
A "cell" is a (task, exact instruction) pair; it occurs in many configurations (lists).

Signal variances (no noise model; sampling noise is independent across responses and across prompts):
  S_tot  = mean r_a * r_b        r_a from responses {0,1}, r_b from responses {2,3,4} of the same prompts
  S_ind  = mean r_obs * m_other  m_other = the cell's mean r_obs over configurations in the OTHER random half of lists
  S_spec = S_tot - S_ind         list-specific signal
  (S_ind_k: the same with m_other taken over other-half configurations of the same k.)
Predictors, each stacked per instruction type (TRAIN out-of-fold; TEST would use TRAIN coefficients):
  B2c, H2c          full residual predictions
  mB2, mH2          the cell mean of the prediction over all configurations (list-independent part only)
  A, mH2+A, mB2+A   awkwardness (list-independent by construction)
Edge identity:  MSE(B2c) - MSE(H2c) = [MSE(mB2) - MSE(mH2)] + [(MSE(B2c) - MSE(mB2)) - (MSE(H2c) - MSE(mH2))]
                 total edge          = list-independent edge  + list-specific edge
Every quantity is computed per k and averaged over k; pool bootstrap, 2,000 draws, seed 20261203.
"""
from __future__ import annotations

import gc
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "tables"
sys.path.insert(0, str(HERE.parent / "awkwardness" / "code"))
import analysis as AN  # noqa: E402

B, SEED = 2000, 20261203
CELL = ["group_id", "task_key", "rule_id"]
STACKS = {"B2c": ["r_B2"], "H2c": ["r_H2"], "mB2": ["m_B2"], "mH2": ["m_H2"], "A": ["r_A"],
          "mB2+A": ["m_B2", "r_A"], "mH2+A": ["m_H2", "r_A"], "H2+A": ["r_H2", "r_A"]}


def split_rates(gen: str, split: str) -> pd.DataFrame:
    V = pd.read_parquet(ROOT / "pilots" / "high_k" / "data" / "verification" / f"{gen}_{split}.parquet",
                        columns=["prompt_id", "rule_id", "sample_index", "violated"])
    a = V.sample_index.values < 2
    g = [V.prompt_id, V.rule_id]
    out = pd.DataFrame({"po_a": V.violated[a].groupby([x[a] for x in g]).mean(),
                        "po_b": V.violated[~a].groupby([x[~a] for x in g]).mean()})
    return out


def quantities(S: dict) -> dict:
    """S: name -> array (..., n_k) of per-k weighted means. Returns name -> (...,) averaged over k."""
    m = {k: np.nanmean(v, axis=-1) for k, v in S.items()}
    q = {"S_total_x1e3": 1e3 * m["tot"], "S_tot_signal_x1e3": 1e3 * m["sig"], "S_ind_x1e3": 1e3 * m["ind"],
         "S_ind_samek_x1e3": 1e3 * m["indk"], "S_spec_x1e3": 1e3 * (m["sig"] - m["ind"]),
         "share_signal_list_independent": m["ind"] / m["sig"], "share_signal_list_independent_samek": m["indk"] / m["sig"],
         "share_total_that_is_signal": m["sig"] / m["tot"]}
    for p in STACKS:
        q[f"mse_x1e3_{p}"] = 1e3 * m[f"se_{p}"]
        q[f"gain_x1e3_{p}"] = 1e3 * (m["tot"] - m[f"se_{p}"])
    edge = m["se_B2c"] - m["se_H2c"]
    ind = m["se_mB2"] - m["se_mH2"]
    q["edge_total_x1e3"] = 1e3 * edge
    q["edge_list_independent_x1e3"] = 1e3 * ind
    q["edge_list_specific_x1e3"] = 1e3 * (edge - ind)
    q["share_edge_list_independent"] = ind / edge
    for p in ("mB2", "mH2", "A", "mB2+A", "mH2+A"):
        q[f"captured_of_S_ind_{p}"] = (m["tot"] - m[f"se_{p}"]) / m["ind"]
    for p, mp in (("B2c", "mB2"), ("H2c", "mH2")):
        q[f"captured_of_S_spec_{p}"] = (m[f"se_{mp}"] - m[f"se_{p}"]) / (m["sig"] - m["ind"])
    return q


def main():
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    cells_tp = AN.cells_from_pairs(matches.load("task_pairs"))
    cells = AN.load_cells(GENS)
    fog = kdata.fold_of_group()
    AN.STACKS = STACKS
    rows = []
    for gen in GENS:
        A = AN.awk_table(cells, gen)
        R = AN.cell_rates(gen, cells_tp)
        sr = split_rates(gen, SPLIT)
        key = pd.MultiIndex.from_arrays([R.prompt_id, R.rule_id])
        R["po_a"], R["po_b"] = sr.po_a.reindex(key).values, sr.po_b.reindex(key).values
        del sr
        assert R.po_a.notna().all() and R.po_b.notna().all()
        D = AN.residual_table(R, A, "primary")
        del R
        gc.collect()
        D["r_a"], D["r_b"] = AN.double_center(D, "po_a"), AN.double_center(D, "po_b")
        # list-independent parts
        g = D.groupby(CELL, sort=False)
        D["m_B2"], D["m_H2"] = g.r_B2.transform("mean"), g.r_H2.transform("mean")
        D["half"] = D.config_id.map({c: zlib.crc32(str(c).encode()) & 1 for c in D.config_id.unique()}).values
        for name, keys in (("m_other", CELL), ("m_other_k", CELL + ["k"])):
            s = D.groupby(keys + ["half"], sort=False).r_obs.agg(["sum", "count"]).reset_index()
            s["m"] = s["sum"] / s["count"]
            s["half"] = 1 - s["half"]  # attach the other half's mean
            D = D.merge(s[keys + ["half", "m"]].rename(columns={"m": name}), on=keys + ["half"], how="left")
        if SPLIT == "train":
            D = AN.stack_oof(D, fog)
        else:
            raise SystemExit("TEST needs the frozen spec and saved TRAIN coefficients; not implemented before the freeze")
        prod = {"tot": D.r_obs ** 2, "sig": D.r_a * D.r_b, "ind": D.r_obs * D.m_other, "indk": D.r_obs * D.m_other_k}
        for p in STACKS:
            prod[f"se_{p}"] = (D.r_obs - D[f"d_{p}"]) ** 2
        pools = sorted(D.group_id.unique())
        ks = sorted(D.k.unique())
        SUM, CNT = {}, {}
        for n, v in prod.items():
            ok = v.notna()
            SUM[n] = v[ok].groupby([D.group_id[ok], D.k[ok]]).sum().unstack(fill_value=0).reindex(index=pools, columns=ks, fill_value=0).to_numpy()
            CNT[n] = ok[ok].groupby([D.group_id[ok], D.k[ok]]).sum().unstack(fill_value=0).reindex(index=pools, columns=ks, fill_value=0).to_numpy()
        one = np.ones((1, len(pools)))
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(pools), size=(B, len(pools)))
        M = np.zeros((B, len(pools)))
        np.add.at(M, (np.repeat(np.arange(B), len(pools)), idx.ravel()), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pt = quantities({n: (one @ SUM[n]) / (one @ CNT[n]) for n in prod})
            bt = quantities({n: (M @ SUM[n]) / (M @ CNT[n]) for n in prod})
        for qn in pt:
            b = bt[qn][np.isfinite(bt[qn])]
            rows.append({"split": SPLIT, "generator": gen, "quantity": qn, "est": float(pt[qn][0]),
                         "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975)),
                         "n_rows": len(D), "n_cells": int(g.ngroups), "n_pools": len(pools),
                         "rows_without_other_half": int(D.m_other.isna().sum())})
        print(gen, "done", flush=True)
        del D
        gc.collect()
        R_ = pd.DataFrame(rows)
        R_.to_csv(OUT / f"explain_t0b_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(R_.pivot_table(index="quantity", columns="generator", values="est", sort=False)[list(GENS)].round(3).to_string())


if __name__ == "__main__":
    main()
