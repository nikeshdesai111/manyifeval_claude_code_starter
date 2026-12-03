"""One frozen shape test for the append curve (spec PRESPEC_append_trend.md). Primary measure: subset append,
middle slots. Run: MIFE_K10_SPLIT={train,test} MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/results_page_v2 \
  .venv/bin/python pilots/results_page_v2/append_trend.py [--selftest]
Writes tables/append_trend_{steps,shape}_{split}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "tables"
XS = np.arange(3, 10, dtype=float)
P1 = XS - 6
P2 = (XS - 6) ** 2 - 4


def shape(Mx):
    """Mx: (R, 7) per-step means for x = 3..9. Returns a, b, c (R,)."""
    a = Mx.mean(1)
    b = Mx @ P1 / (P1 @ P1)
    c = Mx @ P2 / (P2 @ P2)
    return a, b, c


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    n = len(p)
    adj = np.maximum.accumulate((n - np.arange(n)) * p[o])
    out = np.empty(n)
    out[o] = np.minimum(adj, 1)
    return out


def selftest():
    a0, b0, c0 = 2.0, 0.2, -0.05
    m = a0 + b0 * P1 + c0 * P2
    a, b, c = shape(m[None])
    assert np.allclose([a[0], b[0], c[0]], [a0, b0, c0])
    a, b, c = shape(np.full((1, 7), 2.5))
    assert np.allclose([b[0], c[0]], 0)
    assert np.isclose(P1 @ P2, 0)
    print("selftest ok")


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    from mife.k10paper import kdata
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.matches import manifest
    from mife.k10paper.ev.paths import SPLIT
    from mife.k10paper.ev.stats import Boot, group_table
    from subset_append import subset_pairs
    P, _ = manifest()
    steps, shp = [], []
    for gen in GENS:
        Lr = kdata.labels_prompt_rule(gen, SPLIT)
        L = pd.DataFrame({"prompt_id": Lr.prompt_id.values, "rule_id": Lr.rule_id.values, "p": (Lr.v / Lr.n).values})
        D = subset_pairs(P, L, middle_only=True)
        boot = Boot(sorted(D.group_id.unique()))
        tabs = group_table(D, ["dobs"], ["transition"], ["task_key", "pair_id"])
        trs = sorted(tabs["dobs"].index, key=lambda s: int(s.split("->")[0]))
        assert [int(t.split("->")[0]) for t in trs] == list(range(3, 10)), trs
        X = tabs["dobs"].reindex(index=trs, columns=boot.groups).to_numpy(float)
        S = ~np.isnan(X)
        pt = 100 * (boot.one @ np.nan_to_num(X).T) / (boot.one @ S.T.astype(float))
        bt = 100 * (boot.M @ np.nan_to_num(X).T) / (boot.M @ S.T.astype(float))
        ok = np.isfinite(bt).all(1)
        bt = bt[ok]
        for j, t in enumerate(trs):
            steps.append(dict(split=SPLIT, generator=gen, transition=t, effect_pp=pt[0, j], lo=np.quantile(bt[:, j], .025),
                              hi=np.quantile(bt[:, j], .975)))
        for name, e, b in zip(("mean_cost_a", "linear_b", "curvature_c"), shape(pt), shape(bt)):
            p = max(2 / (len(b) + 1), 2 * min((b <= 0).mean(), (b >= 0).mean()))
            shp.append(dict(split=SPLIT, generator=gen, quantity=name, est=e[0], lo=np.quantile(b, .025), hi=np.quantile(b, .975),
                            p_boot=min(p, 1.0), n_boot=len(b)))
        print(gen, "done", flush=True)
    St, Sh = pd.DataFrame(steps), pd.DataFrame(shp)
    m = Sh.quantity.isin(["linear_b", "curvature_c"])
    Sh["p_holm"] = np.nan
    Sh.loc[m, "p_holm"] = holm(Sh.loc[m, "p_boot"].values)
    St.to_csv(OUT / f"append_trend_steps_{SPLIT}.csv", index=False)
    Sh.to_csv(OUT / f"append_trend_shape_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 200):
        print(St.round(3).to_string(index=False))
        print(Sh.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
