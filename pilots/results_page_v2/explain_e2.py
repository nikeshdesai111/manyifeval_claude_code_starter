"""E2 of PRESPEC_explain_gain (DRAFT on TRAIN; frozen before TEST): are the real shifts shared across models,
and does the probe's extra signal (H2 - B2 predicted shift) also predict the other models' shifts?

Run (TRAIN only until the spec is frozen):
  MIFE_K10_SPLIT=train PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_e2.py
Writes tables/explain_e2_{split}.csv. Saved outcomes and predictions only; nothing is fitted.

Within `type` cells (the encompassing spec's cells), with the frozen Evaluation 2 weights:
  agreement(A, B) = cov(y_A, y_B) / sqrt((var y_A - Vin_A)(var y_B - Vin_B))      noise independent across models
  shared_share(A) = cov(d_A, c_A) / cov(d_A, y_A),  d_A = x_H2 - x_B2 of model A,  c_A = mean y of the other two
Paired pool bootstrap, 10,000 draws, seed 20261203; cell means are re-estimated in every replicate.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encompassing as ENC  # noqa: E402

OUT = Path(__file__).resolve().parent / "tables"
GENS = ["llama", "gemma2b", "gemma9b"]
B, SEED = 10_000, 20261203


class Within:
    """Weighted within-cell cross products with exact re-demeaning under a pool bootstrap."""

    def __init__(self, D, cell_cols, groups, variables, pairs, noise):
        self.G = len(groups)
        gi = D.group_id.map({g: i for i, g in enumerate(groups)}).values
        ci = pd.factorize(pd.MultiIndex.from_frame(D[cell_cols].astype(str)))[0]
        w = D.w.values
        cols = {"w": w}
        for v in variables:
            cols[f"s_{v}"] = w * D[v].values
        for a, b in pairs:
            cols[f"p_{a}|{b}"] = w * D[a].values * D[b].values
        for v in noise:  # V columns
            cols[f"wV_{v}"] = w * D[v].values
            cols[f"w2V_{v}"] = w * w * D[v].values
        self.names = list(cols)
        self.k = {n: i for i, n in enumerate(self.names)}
        self.pairs, self.noise = pairs, noise
        agg = pd.DataFrame(cols).groupby([gi, ci]).sum()
        g = agg.index.get_level_values(0).values
        c = agg.index.get_level_values(1).values
        cu, cinv = np.unique(c, return_inverse=True)
        self.M = np.zeros((self.G, len(cu), len(self.names)))
        self.M[g, cinv, :] = agg.to_numpy()

    def solve(self, m):
        T = np.einsum("rg,gcs->rcs", m, self.M)
        Tw = T[:, :, self.k["w"]]
        W = Tw.sum(1)
        ok = Tw > 0
        out = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for a, b in self.pairs:
                raw = T[:, :, self.k[f"p_{a}|{b}"]].sum(1)
                sub = np.where(ok, T[:, :, self.k[f"s_{a}"]] * T[:, :, self.k[f"s_{b}"]] / Tw, 0).sum(1)
                out[(a, b)] = (raw - sub) / W
            T2 = {v: np.einsum("rg,gc->rc", m ** 2, self.M[:, :, self.k[f"w2V_{v}"]]) for v in self.noise}
            for v in self.noise:
                out[("Vin", v)] = (T[:, :, self.k[f"wV_{v}"]].sum(1) - np.where(ok, T2[v] / Tw, 0).sum(1)) / W
        return out


def quantities(s):
    q = {}
    for a, b in combinations(GENS, 2):
        den = np.sqrt((s[(f"y_{a}", f"y_{a}")] - s[("Vin", f"V_{a}")]) * (s[(f"y_{b}", f"y_{b}")] - s[("Vin", f"V_{b}")]))
        q[f"agreement_{a}_{b}"] = s[(f"y_{a}", f"y_{b}")] / den
    for a in GENS:
        q[f"reliability_{a}"] = 1 - s[("Vin", f"V_{a}")] / s[(f"y_{a}", f"y_{a}")]
        q[f"cov_d_y_{a}"] = s[(f"d_{a}", f"y_{a}")]
        q[f"cov_d_c_{a}"] = s[(f"d_{a}", f"c_{a}")]
        q[f"shared_share_{a}"] = s[(f"d_{a}", f"c_{a}")] / s[(f"d_{a}", f"y_{a}")]
    return q


def main():
    from mife.k10paper.ev.paths import SPLIT
    F = {g: ENC.build(g) for g in GENS}
    rows = []
    for factor in F[GENS[0]]:
        D0, ctl = F[GENS[0]][factor]
        D = D0[["group_id", "w"] + ctl["type"]].copy().reset_index(drop=True)
        for g in GENS:
            Dg = F[g][factor][0].reset_index(drop=True)
            assert len(Dg) == len(D) and np.allclose(Dg.w.values, D.w.values) and (Dg.group_id.values == D.group_id.values).all(), (factor, g)
            D[f"y_{g}"], D[f"V_{g}"] = Dg.y.values, Dg.V.values
            D[f"d_{g}"] = Dg.x_H2.values - Dg.x_B2.values
        for g in GENS:
            others = [o for o in GENS if o != g]
            D[f"c_{g}"] = (D[f"y_{others[0]}"] + D[f"y_{others[1]}"]) / 2
        pairs = [(f"y_{g}", f"y_{g}") for g in GENS] + [(f"y_{a}", f"y_{b}") for a, b in combinations(GENS, 2)]
        pairs += [(f"d_{g}", f"y_{g}") for g in GENS] + [(f"d_{g}", f"c_{g}") for g in GENS]
        variables = [f"{p}_{g}" for g in GENS for p in ("y", "d", "c")]
        groups = sorted(D.group_id.unique())
        eng = Within(D, ctl["type"], groups, variables, pairs, [f"V_{g}" for g in GENS])
        G = len(groups)
        pt = quantities(eng.solve(np.ones((1, G))))
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, G, size=(B, G))
        M = np.zeros((B, G))
        np.add.at(M, (np.repeat(np.arange(B), G), idx.ravel()), 1.0)
        bs = {k: [] for k in pt}
        step = max(1, int(1.5e8 / (eng.M.shape[1] * eng.M.shape[2] * 8)))
        for s0 in range(0, B, step):
            r = quantities(eng.solve(M[s0:s0 + step]))
            for k, v in r.items():
                bs[k].append(v)
        for k, v in pt.items():
            bt = np.concatenate(bs[k])
            bt = bt[np.isfinite(bt)]
            rows.append({"split": SPLIT, "factor": factor, "control": "type", "quantity": k, "est": float(v[0]),
                         "lo": float(np.quantile(bt, 0.025)), "hi": float(np.quantile(bt, 0.975)), "n_rows": len(D), "n_pools": G})
        t = pd.DataFrame([r for r in rows if r["factor"] == factor]).set_index("quantity")
        print(factor, {k: round(t.loc[k, "est"], 3) for k in t.index if k.startswith(("agreement", "shared"))}, flush=True)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"explain_e2_{SPLIT}.csv", index=False)


if __name__ == "__main__":
    main()
