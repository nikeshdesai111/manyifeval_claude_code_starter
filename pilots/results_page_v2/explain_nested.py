"""Shared machinery for the locator analyses L1 / L2 of PLAN_position_companions_2026-12-05 (TRAIN, no fitting).

Everything is a weighted sum of squares of z in {y, y - x_p} over nested or crossed cell structures:
  E_C[z] = sum over cells c of (sum w z)^2 / W_c        (uncentred between-cell sum of squares)
  N_C    = sum over cells c of (sum w^2 V) / W_c        (its expected sampling noise; rows independent)
  raw:  E[z] = sum w z^2,  N = sum w V
For cells that lie inside one pool these are sums over pools, so a pool-bootstrap replicate with multiplicities m is
m @ (per-pool statistic): the cell means are re-solved exactly in every replicate (same idea as encompassing.Engine).
Cells that span pools (type combinations) are handled by `Multi`.

Three tasks per pool. With y_j = g + s_j for the three tasks of a triplet (s_j the task-specific part, mean zero,
independent across tasks), the three-task mean is g + mean(s): the task-averaged sum of squares contains a third of
the task-specific variance and the task-dependent one only two thirds of it. Unbiased components:
  task-specific = 1.5 x task-dependent,   task-general = task-averaged - 0.5 x task-dependent     (sum unchanged).
The same holds for each predictor's error and therefore for the advantage.
"""
import numpy as np, pandas as pd
B, SEED = 10_000, 20261203


def boot_m(G, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(b, G))
    M = np.zeros((b, G))
    np.add.at(M, (np.repeat(np.arange(b), G), idx.ravel()), 1.0)
    return np.vstack([np.ones((1, G)), M])          # row 0 = point estimate


def jack_m(G):
    """Delete-one-pool multiplicities (G rows)."""
    return np.ones((G, G)) - np.eye(G)


def zcols(D, preds):
    y = D.y.values
    return {"y": y, **{p: y - D[f"x_{p}"].values for p in preds}}


class Lin:
    """Per-pool statistics for raw sums and for within-pool cell structures. get(m) -> dict of (R,) arrays:
       'W', ('raw','N'), ('raw',z), (C,'N'), (C,z)."""
    def __init__(self, D, preds, structs, groups):
        G = len(groups)
        gi = D.group_id.map({g: i for i, g in enumerate(groups)}).values
        w, V = D.w.values, D.V.values
        Z = zcols(D, preds)
        self.S = {"W": np.bincount(gi, w, G), ("raw", "N"): np.bincount(gi, w * V, G)}
        for n, z in Z.items():
            self.S[("raw", n)] = np.bincount(gi, w * z * z, G)
        for C, lab in structs.items():
            ci, u = pd.factorize(lab)
            nc = len(u)
            cg = np.zeros(nc, dtype=int); cg[ci] = gi
            chk = np.zeros(nc, dtype=int) - 1
            assert (np.maximum.reduceat(gi[np.argsort(ci, kind="stable")], np.r_[0, np.cumsum(np.bincount(ci, minlength=nc))[:-1]]) ==
                    np.minimum.reduceat(gi[np.argsort(ci, kind="stable")], np.r_[0, np.cumsum(np.bincount(ci, minlength=nc))[:-1]])).all(), f"{C}: a cell spans pools"
            Wc = np.bincount(ci, w, nc)
            self.S[(C, "N")] = np.bincount(cg, np.bincount(ci, w * w * V, nc) / Wc, G)
            for n, z in Z.items():
                self.S[(C, n)] = np.bincount(cg, np.bincount(ci, w * z, nc) ** 2 / Wc, G)

    def get(self, m):
        return {k: m @ v for k, v in self.S.items()}


class Multi:
    """Cells that span pools. get(m) -> dict: (name,'naive',z) = sum_c Z_c^2 / W_c, (name,'N') its noise, and
       (name,'cross',z) = sum_c W_c (Z_c^2 - sum_g m_g^2 Z_gc^2) / (W_c^2 - sum_g m_g^2 W_gc^2): products across DIFFERENT
       pools only, which is unbiased for sum_c W_c mu_c^2 (mu_c = the cell's mean across pools) and carries no noise;
       cells present in one pool of the replicate contribute 0. 'w_single' = weight in such cells."""
    def __init__(self, D, preds, lab, groups, name="C1"):
        self.name, G = name, len(groups)
        gi = D.group_id.map({g: i for i, g in enumerate(groups)}).values
        ci, u = pd.factorize(lab)
        nc = len(u)
        w, V = D.w.values, D.V.values
        dense = lambda v: np.bincount(gi * nc + ci, v, G * nc).reshape(G, nc)
        self.W = dense(w)
        self.N = dense(w * w * V)
        self.Z = {n: dense(w * z) for n, z in zcols(D, preds).items()}

    def get(self, m, batch=250):
        out = {}
        for s in range(0, len(m), batch):
            mm = m[s:s + batch]; m2 = mm ** 2
            Wc = mm @ self.W; W2 = m2 @ (self.W ** 2)
            den = Wc ** 2 - W2
            ok = den > 1e-18 * np.maximum(Wc, 1e-300) ** 2
            pos = Wc > 0
            r = {(self.name, "N"): np.where(pos, (mm @ self.N) / np.where(pos, Wc, 1), 0).sum(1),
                 (self.name, "w_single"): np.where(pos & ~ok, Wc, 0).sum(1)}
            for n, Zg in self.Z.items():
                Zc = mm @ Zg
                r[(self.name, "naive", n)] = np.where(pos, Zc ** 2 / np.where(pos, Wc, 1), 0).sum(1)
                r[(self.name, "cross", n)] = np.where(ok, Wc * (Zc ** 2 - m2 @ (Zg ** 2)) / np.where(ok, den, 1), 0).sum(1)
            for k, v in r.items():
                out.setdefault(k, []).append(v)
        return {k: np.concatenate(v) for k, v in out.items()}


def summarise(q, jk=None):
    """q: name -> (R,) array with row 0 the point estimate -> long DataFrame (est, lo, hi, and the one-sided bootstrap
    p-value p_le0 = share of replicates at or below zero)."""
    rows = []
    for k, v in q.items():
        bt = v[1:][np.isfinite(v[1:])]
        rows.append(dict(quantity=k, est=float(v[0]), lo=float(np.quantile(bt, 0.025)) if len(bt) else np.nan,
                         hi=float(np.quantile(bt, 0.975)) if len(bt) else np.nan,
                         p_le0=float(((bt <= 0).sum() + 1) / (len(bt) + 1)) if len(bt) else np.nan))
        if jk is not None:        # delete-one-pool jackknife standard error
            j = jk[k]; n = len(j)
            rows[-1]["jk_se"] = float(np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum()))
    return pd.DataFrame(rows)


def load_preds(gen, names):
    """common.data(gen) with the table-augmented predictions merged in."""
    from mife.k10paper.ev import common
    from mife.k10paper.ev.paths import SPLIT
    from mife.k10paper.paths import OUT as KOUT
    d = common.data(gen)
    pdir = "predictions" if SPLIT == "train" else "predictions_test"      # held-out: heads fitted on all TRAIN pools
    for n in names:
        if n not in d.columns:
            x = pd.read_parquet(KOUT / "explain" / pdir / gen / f"{n}.parquet", columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": n})
            d = d.merge(x, on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")
            assert d[n].notna().all()
    return d
