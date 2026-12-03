"""Secondary difficulty analyses (draft difficulty TEST prespec, section 8), TRAIN only; pointwise (no Holm).

  D-S1   probe advantage (#2 NLL reduction, equal per k then pool) at s20 minus at s02
  D-S3   dose-response in predictions: beta_hard of predicted risk (D1 fit, B2 / H2) against the observed beta_hard
  D-S4   step effect in predictions: mean predicted s20 - s02 shift (D2 weights) vs observed; calibration slope of observed
         matched shifts on predicted shifts (weighted least squares with intercept)
  D-S8a  crowding by rule level: each rule's k = 10 rate minus its k = 1 rate, by level, and beta_hard (D1 fit)
  D-S9   last - middle by rule level (position cells, k = 3..10, pool -> k -> context)
  D-S11  s12 - s02 and s20 - s12 (D2 construction), and D3 on the s12 - s02 shifts
  D-S12  violation by type x level x step level (descriptive)
  D-S14  output length and 2,048-token truncation by rule level and step level (descriptive, per response x rule check)
Not here (need hidden-state decoding or extra designs; listed in RESULTS): D-S2, D-S5, D-S7, D-S8b, D-S10, D-S15.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import difficulty_tests as DT
from .difficulty_robust import responses

PP = 100.0


def nll_rows(d, p):
    p = np.clip(d[p].to_numpy(), DT.EPS, 1 - DT.EPS)
    v, n = d.v.to_numpy(float), d.n.to_numpy(float)
    return -(v * np.log(p) + (n - v) * np.log1p(-p))


def ds1(d, R):
    x = d.assign(l=nll_rows(d, "B2") - nll_rows(d, "H2"))
    t = x.groupby(["group_id", "task_level", "k"]).agg(l=("l", "sum"), n=("n", "sum"))
    per = (t.l / t.n).unstack("k").mean(axis=1).unstack("task_level").reindex(R.groups)
    diff = (per["s20"] - per["s02"]).to_numpy()
    out = {"s20_minus_s02_x1e3": DT.run_stat(lambda W: 1e3 * (W @ diff) / W.sum(1), R, False)}
    for s in ("s02", "s12", "s20"):
        v = per[s].to_numpy()
        out[f"nll_reduction_{s}_x1e3"] = DT.run_stat(lambda W, v=v: 1e3 * (W @ v) / W.sum(1), R, True)
    return out


def ds3(d, R):
    out = {}
    for col, lab in (("p_obs", "observed"), ("B2", "B2"), ("H2", "H2")):
        rt = DT.rule_table(d.assign(y=PP * d[col]), "y")
        out[f"beta_hard_{lab}_pts"] = DT.fe_test(rt, "y", ["group_id"], R, True)["beta_hard"]
    for p in ("B2", "H2"):
        rt = DT.rule_table(d.assign(y=PP * (d[p] - d.p_obs)), "y")
        out[f"beta_hard_{p}_minus_observed_pts"] = DT.fe_test(rt, "y", ["group_id"], R, False)["beta_hard"]
    return out


def ds4(t, R):
    w = DT.hier_weights(t, ["k", "config_id", "rule_id"], stratum=None)
    gi = R.gi(t.group_id)
    s = lambda c: np.bincount(gi, weights=w * c, minlength=R.G)
    den = s(np.ones(len(t)))
    out = {}
    for p in ("obs", "B2", "H2"):
        col = t.dobs if p == "obs" else t[f"d_{p}"]
        v = s(PP * col.to_numpy())
        out[f"mean_shift_{p}_pts"] = DT.run_stat(lambda W, v=v: (W @ v) / (W @ den), R, False)
    y = t.dobs.to_numpy()
    for p in ("B2", "H2"):
        x = t[f"d_{p}"].to_numpy()
        S = np.stack([s(np.ones(len(t))), s(x), s(y), s(x * x), s(x * y)], 1)

        def slope(W, S=S):
            T = W @ S
            n, sx, sy, sxx, sxy = T.T
            return (sxy - sx * sy / n) / (sxx - sx * sx / n)
        out[f"calibration_slope_{p}"] = DT.run_stat(slope, R, False)
    return out


def ds8a(d, R):
    r = d.groupby(["group_id", "rule_id", "type_id", "level", "k"]).p_obs.mean().unstack("k")
    ch = (PP * (r[10] - r[1])).rename("y").reset_index()
    out = {"beta_hard_pts": DT.fe_test(ch, "y", ["group_id"], R, False)["beta_hard"]}
    for lv in DT.LEVELS:
        v = ch[ch.level == lv].groupby("group_id").y.mean().reindex(R.groups).to_numpy()
        out[f"k10_minus_k1_{lv}_pts"] = DT.run_stat(lambda W, v=v: (W @ v) / W.sum(1), R, False)
    return out


def ds9(d, R):
    from .matches import load
    c = load("position_cells")
    c = c[c.k >= 3]
    x = d.set_index(["prompt_id", "rule_id"])
    key = pd.MultiIndex.from_arrays([c.prompt_id, c.rule_id])
    c = c.assign(p=c.a * x.p_obs.reindex(key).values, level=x.level.reindex(key).values)
    assert c.p.notna().all()
    s = c.groupby(["group_id", "ctx", "k", "level", "slot"]).p.sum().reset_index()
    last = s[s.slot == s.k].set_index(["group_id", "ctx", "k", "level"]).p
    mid = s[(s.slot > 1) & (s.slot < s.k)].groupby(["group_id", "ctx", "k", "level"]).p.mean()
    lm = (last - mid).rename("lm").reset_index()
    out = {}
    for lv in list(DT.LEVELS) + ["all"]:
        z = lm if lv == "all" else lm[lm.level == lv]
        v = z.groupby(["group_id", "k"]).lm.mean().unstack("k").mean(axis=1).reindex(R.groups).to_numpy()
        out[f"last_minus_middle_{lv}_pts"] = DT.run_stat(lambda W, v=v: PP * (W @ v) / W.sum(1), R, True)
    return out


def ds11(d, R):
    out = {}
    for lo, hi in (("s02", "s12"), ("s12", "s20")):
        orig = (DT.STEP_LO, DT.STEP_HI)
        DT.STEP_LO, DT.STEP_HI = lo, hi
        try:
            t = DT.step_pairs(d)
        finally:
            DT.STEP_LO, DT.STEP_HI = orig
        out[f"{hi}_minus_{lo}_pts"] = DT.d2(t, R)["s20_minus_s02"]
        if lo == "s02":
            out["D3_at_s12_beta_hard_pts"] = DT.d3(t, R)["beta_hard"]
    return out


def ds12(d, gen):
    r = d.groupby(["type_id", "level", "task_level"]).agg(v=("v", "sum"), n=("n", "sum"), pools=("group_id", "nunique")).reset_index()
    return r.assign(rate_pct=PP * r.v / r.n, generator=gen)


def ds14(V, d, gen):
    lv = d.drop_duplicates(["prompt_id", "rule_id"]).set_index(["prompt_id", "rule_id"])[["level", "task_level"]]
    x = V.join(lv, on=["prompt_id", "rule_id"])
    r = x.groupby(["level", "task_level"]).agg(mean_output_tokens=("n_output_tokens", "mean"),
                                                truncated_share=("hit_max_tokens", "mean"), checks=("passed", "size")).reset_index()
    return r.assign(generator=gen)


def run(gens=None, T=None):
    from .common import GENS
    from .paths import EVAL_DIR, SPLIT
    assert SPLIT == "train"
    gens = gens or GENS
    T = T or (EVAL_DIR / "tables")
    rows, g12, g14 = [], [], []
    for gen in gens:
        d = DT.load(gen)
        R = DT.Resampler(d.group_id.unique())
        t = DT.step_pairs(d)
        for name, block in (("D-S1", ds1(d, R)), ("D-S3", ds3(d, R)), ("D-S4", ds4(t, R)), ("D-S8a", ds8a(d, R)),
                            ("D-S9", ds9(d, R)), ("D-S11", ds11(d, R))):
            for k, v in block.items():
                rows.append({"generator": gen, "analysis": name, "row": k, **v})
        g12.append(ds12(d, gen))
        g14.append(ds14(responses(gen), d, gen))
        print(gen, "secondary done", flush=True)
    pd.DataFrame(rows).to_csv(T / f"dsec_{SPLIT}.csv", index=False)
    pd.concat(g12).to_csv(T / f"dsec_S12_rates_{SPLIT}.csv", index=False)
    pd.concat(g14).to_csv(T / f"dsec_S14_length_{SPLIT}.csv", index=False)


if __name__ == "__main__":
    import os
    g = os.environ.get("MIFE_DPROBE_GENS")
    run(g.split(",") if g else None)
