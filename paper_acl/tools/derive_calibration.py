#!/usr/bin/env python3
"""Calibration intercept and slope of the saved held-out predictions (POST HOC, descriptive; no predictor is refitted).

For each model and predictor (B2, H2 from the registered refits; B2+T, H2+T from the table-augmented refits), fit the
two-parameter logistic recalibration  logit P(violation) = a + b * logit(p_hat)  to the held-out outcomes (binomial
counts v of n responses per prompt and instruction). b = 1 and a = 0 is perfect calibration-in-the-large and
calibration slope; b < 1 means predictions are too extreme. Also the weak calibration intercept a | b = 1.
Uncertainty: 2,000 pool-bootstrap resamples (seed 20261207); to make refitting per resample cheap, each pool's rows
are compressed into 400 quantile bins of logit(p_hat) (bin mean logit, successes, trials), which changes the estimates
only in the fourth decimal (checked against the uncompressed point estimate, printed).
  MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/results_page_v2 .venv/bin/python paper_acl/tools/derive_calibration.py
Writes paper_acl/derived/tables/calibration_slope_test.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
import explain_nested as NS
from mife.k10paper.ev import common
ROOT = Path(__file__).resolve().parents[2]
B, SEED, NB = 2000, 20261207, 400
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def fit(x, v, n, slope=True, it=30):
    """Binomial logistic regression of v/n on (1, x) by Newton; with slope=False the slope is fixed at 1 (offset x)."""
    a, b = 0.0, 1.0
    for _ in range(it):
        mu = 1 / (1 + np.exp(-(a + b * x)))
        w = n * mu * (1 - mu); r = v - n * mu
        if slope:
            H = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]]); g = np.array([r.sum(), (r * x).sum()])
            d = np.linalg.solve(H, g); a, b = a + d[0], b + d[1]
        else:
            d = r.sum() / w.sum(); a += d; d = np.array([d])
        if np.abs(d).max() < 1e-10:
            break
    return a, b


rows = []
for gen in common.GENS:
    d = NS.load_preds(gen, ["B2+T", "H2+T"])
    pools = sorted(d.group_id.unique()); pi = d.group_id.map({g: i for i, g in enumerate(pools)}).values
    rng = np.random.default_rng(SEED); idx = rng.integers(0, len(pools), size=(B, len(pools)))
    for p in ("B2", "H2", "B2+T", "H2+T"):
        x, v, n = lg(d[p].values), d.v.values.astype(float), d.n.values.astype(float)
        full = fit(x, v, n); full0 = fit(x, v, n, slope=False)
        comp = []
        for g in range(len(pools)):
            m = pi == g
            q = pd.qcut(x[m], NB, labels=False, duplicates="drop")
            t = pd.DataFrame({"q": q, "x": x[m] * n[m], "v": v[m], "n": n[m]}).groupby("q").sum()
            comp.append((t.x.values / t.n.values, t.v.values, t.n.values))
        cat = lambda ids: tuple(np.concatenate([comp[i][j] for i in ids]) for j in range(3))
        c = fit(*cat(range(len(pools)))); c0 = fit(*cat(range(len(pools))), slope=False)
        bs = np.array([fit(*cat(ids)) + fit(*cat(ids), slope=False)[:1] for ids in idx])
        print(gen, p, "uncompressed a,b", np.round(full, 4), "a|b=1", round(full0[0], 4), "compressed", np.round(c, 4), round(c0[0], 4), flush=True)
        for name, est, col in (("slope", full[1], 1), ("intercept", full[0], 0), ("intercept_slope1", full0[0], 2)):
            rows.append(dict(split="test", generator=gen, predictor=p, quantity=name, est=est, lo=np.quantile(bs[:, col], .025), hi=np.quantile(bs[:, col], .975),
                             compressed_est=(c[1], c[0], c0[0])[col]))
        pd.DataFrame(rows).to_csv(ROOT / "paper_acl/derived/tables/calibration_slope_test.csv", index=False)
