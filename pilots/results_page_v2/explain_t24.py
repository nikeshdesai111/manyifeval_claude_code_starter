"""T2 and T4 of the task-explanation plan (DRAFT on TRAIN; frozen before TEST), using the task-only representations
from explain_taskonly.py: P_T = BGE-M3 embedding of the task text, H_T = the generating model's final-token state for the
task-only prompt at the model's already-selected H2 layer (16 / 27 / 21; no layer search).

Run (TRAIN only until the spec is frozen), from the starter checkout:
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_t24.py
Writes tables/explain_t2_{split}.csv and tables/explain_t4_{split}.csv.

Both representations are reduced the same way: centred and projected on the first q principal components of the 150
TRAIN tasks (no outcome used; fitted once on TRAIN tasks, not per fold), each component scaled to unit variance.
q = 10 is primary; 5 and 20 are the declared sensitivity.

T2 (unit = task, 5 K10 folds by pool, ridge with penalty 1.0 on unit-variance components):
  targets L, F1, F2, F3 (task level) and N per instruction type (centred within the exact instruction over its 3 tasks).
  Reported: out-of-fold R2 across tasks, and R2 of within-pool differences, for P_T and H_T, and H_T minus P_T
  (pool bootstrap, 2,000 draws).
T4 (rows = the T0 residual cells; same joint ridge as explain_t3.py, block penalty 0.1 * sum x^2):
  block P_T / H_T = (q components) x instruction type, double-centred within (pool, configuration).
  Stacks: PT, HT alone; B2c, B2+PT, B2+HT, B2+PT+HT; H2c, H2+PT, H2+HT. MSE per k then averaged over k.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "tables"
FEAT = ROOT / "results" / "k10_paper" / "explain" / "features"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "awkwardness" / "code"))
import analysis as AN  # noqa: E402
from explain_t3 import Centre  # noqa: E402

B, SEED, SHRINK = 2000, 20261203, 0.1
QS, QP = (5, 10, 20), 10
GENS_ALL = ("llama", "gemma2b", "gemma9b")


def selected_row(model):
    from mife.k10paper import cv
    return json.loads((cv.RESULTS_V2 / "cv" / model / "obj1" / "selection.json").read_text())["selected"]["H2"]["hidden_row"]


def pcs(M: np.ndarray, train: np.ndarray, q: int) -> np.ndarray:
    mu = M[train].mean(0)
    X = M - mu
    _, s, vt = np.linalg.svd(X[train], full_matrices=False)
    Z = X @ vt[:q].T
    return Z / Z[train].std(0)


def boot_matrix(n):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))
    M = np.zeros((B, n))
    np.add.at(M, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
    return np.vstack([np.ones((1, n)), M])


def ridge_oof(Z, y, fold, lam=1.0):
    p = np.zeros(len(y))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        mu = y[tr].mean()
        A = Z[tr].T @ Z[tr] + lam * np.eye(Z.shape[1])
        p[te] = mu + Z[te] @ np.linalg.solve(A, Z[tr].T @ (y[tr] - mu))
    return p


def t2(gen, K, reps, fog, rows):
    """K: task keys frame (train rows only, ordered); reps: {name: {q: Z}}."""
    TK = pd.read_parquet(FEAT / f"t1_task_{gen}.parquet").set_index("task_key").loc[K.task_key]
    CK = pd.read_parquet(FEAT / f"t1_cell_{gen}.parquet")
    CK = CK[(CK.split == "train") & CK.N.notna()].copy()
    CK["Nc"] = CK.N - CK.groupby("rule_id").N.transform("mean")
    pools = sorted(K.group_id.unique())
    pidx = {g: i for i, g in enumerate(pools)}
    tfold = K.group_id.map(fog).values
    tpos = {t: i for i, t in enumerate(K.task_key)}
    M = boot_matrix(len(pools))

    def r2(pool_i, y, ps):
        """pool-level sums -> R2 = 1 - SSE/SST (SST about 0 for centred targets is supplied by caller)."""
        out = {}
        sst = np.bincount(pool_i, y ** 2, minlength=len(pools))
        for n, p in ps.items():
            sse = np.bincount(pool_i, (y - p) ** 2, minlength=len(pools))
            out[n] = 1 - (M @ sse) / (M @ sst)
        return out

    def put(target, scope, q, res, n_units):
        res = dict(res)
        res["HT_minus_PT"] = res["HT"] - res["PT"]
        for n, a in res.items():
            rows.append({"split": "train", "generator": gen, "target": target, "scope": scope, "q": q, "predictor": n,
                         "r2": float(a[0]), "lo": float(np.quantile(a[1:], 0.025)), "hi": float(np.quantile(a[1:], 0.975)),
                         "n_units": n_units, "n_pools": len(pools)})

    gi = K.group_id.map(pidx).values
    for q in QS:
        for f in ("L", "F1", "F2", "F3"):
            y = TK[f].values.astype(float)
            ps = {n: ridge_oof(reps[n][q], y, tfold) for n in ("PT", "HT")}
            yc = y - np.array([y[tfold != tfold[i]].mean() for i in range(len(y))])  # about the fitting-fold mean
            put(f, "across_tasks", q, r2(gi, yc, {n: p - (y - yc) for n, p in ps.items()}), len(y))
            g = pd.Series(y).groupby(gi)
            yw = y - g.transform("mean").values
            pw = {n: p - pd.Series(p).groupby(gi).transform("mean").values for n, p in ps.items()}
            put(f, "within_pool", q, r2(gi, yw, pw), len(y))
        # N per type: within-instruction task contrasts, pooled over types
        acc = {n: [] for n in ("PT", "HT")}
        ys, gs, tys = [], [], []
        for ty, d in CK.groupby("type_id"):
            ti = d.task_key.map(tpos).values
            y = d.Nc.values / (d.Nc.std() or 1.0)
            cf = tfold[ti]
            for n in ("PT", "HT"):
                p = ridge_oof(reps[n][q][ti], y, cf)
                p = p - pd.Series(p).groupby(d.rule_id.values).transform("mean").values
                acc[n].append(p)
            ys.append(y); gs.append(gi[ti]); tys.append(np.full(len(y), ty))
            put(f"N|{ty}", "within_instruction", q, r2(gi[ti], y, {n: acc[n][-1] for n in acc}), len(y))
        put("N|ALL", "within_instruction", q, r2(np.concatenate(gs), np.concatenate(ys), {n: np.concatenate(v) for n, v in acc.items()}),
            int(sum(map(len, ys))))


def t4(gen, K_all, reps_all, fog, rows, cells_tp, cells):
    A = AN.awk_table(cells, gen)
    R = AN.cell_rates(gen, cells_tp)
    D = AN.residual_table(R, A, "primary").reset_index(drop=True)
    del R
    gc.collect()
    ce = Centre(D)
    types = sorted(D.type_id.unique())
    y = D.r_obs.values.astype(np.float64)
    pools = sorted(D.group_id.unique())
    pi = D.group_id.map({g: i for i, g in enumerate(pools)}).values
    fold = np.array([fog[g] for g in pools])
    order = np.argsort(pi, kind="stable")
    bounds = np.searchsorted(pi[order], np.arange(len(pools) + 1))
    tpos = D.task_key.map({t: i for i, t in enumerate(K_all.task_key)}).values
    ks = sorted(D.k.unique())
    ki = D.k.map({k: i for i, k in enumerate(ks)}).values
    CNT = np.bincount(pi * len(ks) + ki, minlength=len(pools) * len(ks)).reshape(len(pools), len(ks)).astype(float)
    M = boot_matrix(len(pools))
    tmask = {ty: (D.type_id == ty).values for ty in types}
    base = {b: np.stack([D[f"r_{b}"].values * tmask[ty] for ty in types], axis=1) for b in ("B2", "H2")}
    for q in QS:
        blocks = dict(base)
        for n in ("PT", "HT"):
            Z = reps_all[n][q][tpos]
            blocks[n] = np.stack([ce(Z[:, j] * tmask[ty]) for ty in types for j in range(q)], axis=1)
        stacks = {"0": [], "PT": ["PT"], "HT": ["HT"], "B2c": ["B2"], "B2+PT": ["B2", "PT"], "B2+HT": ["B2", "HT"],
                  "B2+PT+HT": ["B2", "PT", "HT"], "H2c": ["H2"], "H2+PT": ["H2", "PT"], "H2+HT": ["H2", "HT"]}
        X = np.concatenate([blocks[b] for b in ("B2", "H2", "PT", "HT")], axis=1)
        blk = np.concatenate([np.full(blocks[b].shape[1], b) for b in ("B2", "H2", "PT", "HT")])
        del blocks
        G = np.zeros((len(pools), X.shape[1], X.shape[1]))
        c = np.zeros((len(pools), X.shape[1]))
        for p in range(len(pools)):
            r = order[bounds[p]:bounds[p + 1]]
            G[p], c[p] = X[r].T @ X[r], X[r].T @ y[r]
        mse = {}
        for sn, bl in stacks.items():
            p_ = np.zeros(len(D))
            sel = np.isin(blk, bl)
            if sel.any():
                pen = ~np.isin(blk[sel], ["B2", "H2"])
                for f in np.unique(fold):
                    Gs, cs = G[fold != f].sum(0)[np.ix_(sel, sel)], c[fold != f].sum(0)[sel]
                    dg = np.diag(Gs).copy()
                    live = dg > 1e-9
                    beta = np.zeros(sel.sum())
                    beta[live] = np.linalg.solve(Gs[np.ix_(live, live)] + np.diag(np.where(pen, SHRINK * dg, 0.0)[live]), cs[live])
                    r = np.where(np.isin(pi, np.where(fold == f)[0]))[0]
                    p_[r] = X[r][:, sel] @ beta
            se = np.bincount(pi * len(ks) + ki, (y - p_) ** 2, minlength=len(pools) * len(ks)).reshape(len(pools), len(ks))
            with np.errstate(invalid="ignore", divide="ignore"):
                mse[sn] = np.nanmean((M @ se) / (M @ CNT), axis=1)
        del X, G
        gc.collect()

        def put(name, a):
            rows.append({"split": "train", "generator": gen, "q": q, "quantity": name, "est_x1e3": float(1e3 * a[0]),
                         "lo_x1e3": float(1e3 * np.quantile(a[1:], 0.025)), "hi_x1e3": float(1e3 * np.quantile(a[1:], 0.975)),
                         "n_rows": len(D), "n_pools": len(pools)})
        for sn in stacks:
            put(f"mse_{sn}", mse[sn])
        for name, a, b in [("gain_PT_alone", "0", "PT"), ("gain_HT_alone", "0", "HT"), ("HT_alone_minus_PT_alone", "PT", "HT"),
                           ("gain_B2_from_PT", "B2c", "B2+PT"), ("gain_B2_from_HT", "B2c", "B2+HT"),
                           ("gain_B2PT_from_HT", "B2+PT", "B2+PT+HT"), ("edge_H2c_over_B2c", "B2c", "H2c"),
                           ("edge_H2c_over_B2+HT", "B2+HT", "H2c"), ("edge_H2c_over_B2+PT+HT", "B2+PT+HT", "H2c"),
                           ("gain_H2_from_HT", "H2c", "H2+HT"), ("gain_H2_from_PT", "H2c", "H2+PT")]:
            put(name, mse[a] - mse[b])
        with np.errstate(invalid="ignore", divide="ignore"):
            a = (mse["B2c"] - mse["B2+HT"]) / (mse["B2c"] - mse["H2c"])
        rows.append({"split": "train", "generator": gen, "q": q, "quantity": "share_of_edge_recovered_by_B2+HT",
                     "est_x1e3": float(a[0]), "lo_x1e3": float(np.nanquantile(a[1:], 0.025)), "hi_x1e3": float(np.nanquantile(a[1:], 0.975)),
                     "n_rows": len(D), "n_pools": len(pools)})
        print(gen, "T4 q", q, "done", flush=True)


def main():
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    assert SPLIT == "train"
    K = pd.read_parquet(FEAT / "taskonly_keys.parquet")
    train = (K.split == "train").values
    PT = np.load(FEAT / "taskonly_PT.npy").astype(np.float64)
    fog = kdata.fold_of_group()
    cells_tp = AN.cells_from_pairs(matches.load("task_pairs"))
    cells = AN.load_cells(GENS)
    r2rows, r4rows = [], []
    for gen in GENS:
        f = FEAT / f"taskonly_H_{gen}.npy"
        if not f.exists():
            print(gen, "no task-only state yet; skipped", flush=True)
            continue
        HT = np.load(f)[:, selected_row(gen), :].astype(np.float64)
        reps_all = {"PT": {q: pcs(PT, train, q) for q in QS}, "HT": {q: pcs(HT, train, q) for q in QS}}
        Ktr = K[train].reset_index(drop=True)
        t2(gen, Ktr, {n: {q: z[train] for q, z in d.items()} for n, d in reps_all.items()}, fog, r2rows)
        pd.DataFrame(r2rows).to_csv(OUT / f"explain_t2_{SPLIT}.csv", index=False)
        print(gen, "T2 done", flush=True)
        t4(gen, K, reps_all, fog, r4rows, cells_tp, cells)
        pd.DataFrame(r4rows).to_csv(OUT / f"explain_t4_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        x = pd.DataFrame(r2rows)
        if len(x):
            x = x[(x.q == QP) & ~x.target.str.startswith("N|") | (x.target == "N|ALL") & (x.q == QP)]
            print(x.pivot_table(index=["target", "scope"], columns=["generator", "predictor"], values="r2", sort=False).round(2).to_string())
        y = pd.DataFrame(r4rows)
        if len(y):
            print(y[y.q == QP].pivot_table(index="quantity", columns="generator", values="est_x1e3", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
