"""T3 of the task-explanation plan (DRAFT on TRAIN; frozen before TEST): do length (L), natural propensity (N) and
organisation (F) of the rule-free responses account for the probe's edge on the task x instruction effect?

Run (TRAIN only until the spec is frozen), from the starter checkout, after explain_t1.py:
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_t3.py
Writes tables/explain_t3_{split}.csv (all types; types with an N measure) and explain_t3_by_type_{split}.csv.

Target: r_obs, the double-centred task x instruction residual within (pool, configuration) (awkwardness spec).
A block is a function f(task, instruction) = coefficient[type] * feature, written as one column per instruction type and
double-centred within (pool, configuration) exactly as the target is, so a task-level feature can act differently on
different instruction types (a single task-level scalar would be removed by the centring).
  L  dir * z(L)                      15 columns
  N  dir * z(N) within type          12 columns (none for number_words, title, quotation; a (model, type) cell that
                                     failed the reliability gate is zeroed)
  F  z(F1), z(F2), z(F3)             44 columns (F3 not used for number_sentences)
  W  the awkwardness spec's primary A (z-scored within type), same construction      15 columns
Base: the predictor's own residual with one slope per type (B2c, H2c), unpenalised.
Fit: one joint ridge regression per stack. Penalty on block column j = 0.1 * sum of x_j^2 over the fitting rows (fixed;
no search); z-score constants from TRAIN tasks / cells. TRAIN: 5 K10 folds, every pool scored by a fit without its fold.
Reported per block Z, per k then averaged over k, pool bootstrap 2,000 draws seed 20261203:
  alone = MSE(0) - MSE(Z); gain_B2 = MSE(B2c) - MSE(B2+Z); gain_H2 = MSE(H2c) - MSE(H2+Z);
  G0 = MSE(B2c) - MSE(H2c); GZ = MSE(B2+Z) - MSE(H2+Z); reduction = G0 - GZ = gain_B2 - gain_H2; share = reduction / G0.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "tables"
FEAT = ROOT / "results" / "k10_paper" / "explain" / "features"
sys.path.insert(0, str(HERE.parent / "awkwardness" / "code"))
import analysis as AN  # noqa: E402

B, SEED, SHRINK = 2000, 20261203, 0.1
BLOCKS = {"L": ["L"], "N": ["N"], "F": ["F"], "L+N": ["L", "N"], "L+F+N": ["L", "F", "N"], "W": ["W"]}
NO_N = {"length_constraints:number_words", "detectable_format:title", "startend:quotation"}


def z(x: pd.Series, ref: pd.Series) -> pd.Series:
    sd = ref.std()
    return (x - ref.mean()) / sd if sd > 0 else x * 0.0


class Centre:
    def __init__(self, D):
        self.t = D.groupby(["group_id", "config_id", "task_key"], sort=False).ngroup().values
        self.r = D.groupby(["group_id", "config_id", "rule_id"], sort=False).ngroup().values
        self.c = D.groupby(["group_id", "config_id"], sort=False).ngroup().values
        self.nt, self.nr, self.nc = (np.bincount(a).astype(float) for a in (self.t, self.r, self.c))

    def __call__(self, v):
        v = np.asarray(v, dtype=np.float64)
        return (v - (np.bincount(self.t, v) / self.nt)[self.t] - (np.bincount(self.r, v) / self.nr)[self.r]
                + (np.bincount(self.c, v) / self.nc)[self.c])


def design(D, gen, failed):
    """Returns X (rows x columns, float32), names, block label per column."""
    TK = pd.read_parquet(FEAT / f"t1_task_{gen}.parquet")
    CK = pd.read_parquet(FEAT / f"t1_cell_{gen}.parquet")
    tr = TK[TK.split == "train"]
    for f in ("L", "F1", "F2", "F3"):
        TK[f"z{f}"] = z(TK[f], tr[f])
    CK["zN"] = 0.0
    for ty, idx in CK.groupby("type_id").indices.items():
        d = CK.iloc[idx]
        if ty in NO_N or ty in failed or d.N.isna().all():
            continue
        CK.iloc[idx, CK.columns.get_loc("zN")] = z(d.N, d.N[d.split == "train"]).fillna(0.0).values
    D = D.merge(TK[["task_key", "zL", "zF1", "zF2", "zF3"]], on="task_key", how="left", validate="many_to_one")
    D = D.merge(CK[["task_key", "rule_id", "dir", "zN"]], on=["task_key", "rule_id"], how="left", validate="many_to_one")
    assert D.zL.notna().all() and D.zN.notna().all()
    ce = Centre(D)
    types = sorted(D.type_id.unique())
    cols, names, blocks = [], [], []
    for ty in types:
        m = (D.type_id == ty).values.astype(float)
        for b, v in (("B2", D.r_B2.values * m), ("H2", D.r_H2.values * m)):
            cols.append(v); names.append(f"{b}|{ty}"); blocks.append(b)
        cand = [("L", D.dir.values * D.zL.values), ("W", D.A.values), ("F", D.zF1.values), ("F", D.zF2.values)]
        if ty != "length_constraints:number_sentences":
            cand.append(("F", D.zF3.values))
        if ty not in NO_N and ty not in failed:
            cand.append(("N", D.dir.values * D.zN.values))
        for i, (b, v) in enumerate(cand):
            cols.append(ce(v * m)); names.append(f"{b}{i}|{ty}"); blocks.append(b)
    X = np.stack(cols, axis=1).astype(np.float32)
    return D, X, names, np.array(blocks)


def main():
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    assert SPLIT == "train", "TEST needs the frozen spec and saved TRAIN coefficients"
    REL = pd.read_csv(OUT / "task_feature_reliability.csv")
    cells_tp = AN.cells_from_pairs(matches.load("task_pairs"))
    cells = AN.load_cells(GENS)
    fog = kdata.fold_of_group()
    rows, trows = [], []
    for gen in GENS:
        failed = set(REL[(REL.model == gen) & (REL.block == "N") & (REL.verdict == "fail")].type_id)
        A = AN.awk_table(cells, gen)
        R = AN.cell_rates(gen, cells_tp)
        D = AN.residual_table(R, A, "primary").reset_index(drop=True)
        del R
        gc.collect()
        D, X, names, blk = design(D, gen, failed)
        y = D.r_obs.values.astype(np.float64)
        pools = sorted(D.group_id.unique())
        pi = D.group_id.map({g: i for i, g in enumerate(pools)}).values
        fold = np.array([fog[g] for g in pools])
        order = np.argsort(pi, kind="stable")
        bounds = np.searchsorted(pi[order], np.arange(len(pools) + 1))
        G = np.zeros((len(pools), X.shape[1], X.shape[1]))
        c = np.zeros((len(pools), X.shape[1]))
        for p in range(len(pools)):
            r = order[bounds[p]:bounds[p + 1]]
            xp = X[r].astype(np.float64)
            G[p], c[p] = xp.T @ xp, xp.T @ y[r]
        stacks = {"0": []}
        for base in ("", "B2", "H2"):
            if base:
                stacks[f"{base}c"] = [base]
            for bn, bl in BLOCKS.items():
                stacks[f"{base}+{bn}" if base else bn] = ([base] if base else []) + bl
        pred = {}
        for sn, bl in stacks.items():
            p_ = np.zeros(len(D))
            sel = np.isin(blk, bl)
            if sel.any():
                pen = ~np.isin(blk[sel], ["B2", "H2"])
                for f in np.unique(fold):
                    trp, tep = fold != f, fold == f
                    Gs, cs = G[trp].sum(0)[np.ix_(sel, sel)], c[trp].sum(0)[sel]
                    dg = np.diag(Gs).copy()
                    live = dg > 1e-9
                    lam = np.where(pen, SHRINK * dg, 0.0)
                    beta = np.zeros(sel.sum())
                    beta[live] = np.linalg.solve(Gs[np.ix_(live, live)] + np.diag(lam[live]), cs[live])
                    r = np.where(np.isin(pi, np.where(tep)[0]))[0]
                    p_[r] = X[r][:, sel].astype(np.float64) @ beta
            pred[sn] = (y - p_) ** 2
        del X, G
        gc.collect()
        ks = sorted(D.k.unique())
        types = sorted(D.type_id.unique())
        ki = D.k.map({k: i for i, k in enumerate(ks)}).values
        ti = D.type_id.map({t: i for i, t in enumerate(types)}).values
        flat = (pi * len(ks) + ki) * len(types) + ti
        shape = (len(pools), len(ks), len(types))
        CNT = np.bincount(flat, minlength=np.prod(shape)).reshape(shape).astype(float)
        SE = {sn: np.bincount(flat, v, minlength=np.prod(shape)).reshape(shape) for sn, v in pred.items()}
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(pools), size=(B, len(pools)))
        M = np.zeros((B, len(pools)))
        np.add.at(M, (np.repeat(np.arange(B), len(pools)), idx.ravel()), 1.0)
        M = np.vstack([np.ones((1, len(pools))), M])  # row 0 = point estimate

        def emit(tmask, label, sink, extra):
            n = np.einsum("bp,pk->bk", M, CNT[:, :, tmask].sum(-1))
            with np.errstate(invalid="ignore", divide="ignore"):
                m = {sn: np.nanmean(np.einsum("bp,pk->bk", M, v[:, :, tmask].sum(-1)) / n, axis=1) for sn, v in SE.items()}
            def put(block, q, a):
                bt = a[1:][np.isfinite(a[1:])]
                sink.append({"split": SPLIT, "generator": gen, **extra, "support": label, "block": block, "quantity": q,
                             "est": float(a[0]), "lo": float(np.quantile(bt, 0.025)), "hi": float(np.quantile(bt, 0.975)),
                             "n_rows": int(CNT[:, :, tmask].sum()), "n_pools": len(pools)})
            g0 = m["B2c"] - m["H2c"]
            for sn in ("0", "B2c", "H2c"):
                put("none", f"mse_x1e3_{sn}", 1e3 * m[sn])
            put("none", "G0_x1e3", 1e3 * g0)
            for bn in BLOCKS:
                gz = m[f"B2+{bn}"] - m[f"H2+{bn}"]
                put(bn, "mse_x1e3_alone", 1e3 * m[bn])
                put(bn, "mse_x1e3_B2+Z", 1e3 * m[f"B2+{bn}"])
                put(bn, "mse_x1e3_H2+Z", 1e3 * m[f"H2+{bn}"])
                put(bn, "alone_gain_x1e3", 1e3 * (m["0"] - m[bn]))
                put(bn, "gain_B2_x1e3", 1e3 * (m["B2c"] - m[f"B2+{bn}"]))
                put(bn, "gain_H2_x1e3", 1e3 * (m["H2c"] - m[f"H2+{bn}"]))
                put(bn, "GZ_x1e3", 1e3 * gz)
                put(bn, "reduction_x1e3", 1e3 * (g0 - gz))
                with np.errstate(invalid="ignore", divide="ignore"):
                    put(bn, "share", (g0 - gz) / g0)
                put(bn, "alone_minus_B2c_x1e3", 1e3 * (m["B2c"] - m[bn]))
                put(bn, "alone_minus_H2c_x1e3", 1e3 * (m["H2c"] - m[bn]))

        allm = np.ones(len(types), bool)
        emit(allm, "all_types", rows, {})
        emit(np.array([t not in NO_N and t not in failed for t in types]), "types_with_N", rows, {})
        for i, t in enumerate(types):
            emit(np.arange(len(types)) == i, "one_type", trows, {"type_id": t})
        print(gen, "done; N zeroed for", sorted(failed), flush=True)
        del D, pred, SE
        gc.collect()
        pd.DataFrame(rows).to_csv(OUT / f"explain_t3_{SPLIT}.csv", index=False)
        pd.DataFrame(trows).to_csv(OUT / f"explain_t3_by_type_{SPLIT}.csv", index=False)
    R_ = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        x = R_[R_.support == "all_types"]
        print(x.pivot_table(index=["block", "quantity"], columns="generator", values="est", sort=False)[list(GENS)].round(3).to_string())


if __name__ == "__main__":
    main()
