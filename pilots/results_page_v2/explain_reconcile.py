"""Reconciliation of the ceiling test (explain_t0b.py) with the joint decomposition (explain_b2.py). TRAIN only,
exploratory, saved predictions and outcomes only. One table that moves from one definition to the other one step at a time.

"List-independent" share of the real task x instruction effect (signal) and of the probe's edge (B2 minus H2), k >= 2:
  cell mean weighting   row = every list of the cell counts once (long lists dominate); kequal = each count k weighs the same
  population            crosshalf = covariance of a list's effect with the cell mean of the OTHER random half of lists
                        design    = the cell mean over the design's own lists, noise removed by the response split
  scope                 allk = one mean per cell; samek = one mean per cell and count
Edge variants use one fixed out-of-fold slope per type (as explain_b2.py); the ceiling test refitted a slope for the
cell-mean predictor, so its own row (from explain_t0b_train.csv, k = 1 included) differs by that refit as well.
Per k then averaged over k (2..10); pool bootstrap 2,000 draws, seed 20261203. Writes tables/explain_reconcile_train.csv.
"""
import gc, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_t0b as T0  # noqa: E402
AN, OUT = T0.AN, T0.OUT
B, SEED = 2000, 20261203

def main():
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    assert SPLIT == "train"
    cells_tp = AN.cells_from_pairs(matches.load("task_pairs"))
    cells = AN.load_cells(GENS)
    fog = kdata.fold_of_group()
    rows = []
    for gen in GENS:
        A = AN.awk_table(cells, gen)
        R = AN.cell_rates(gen, cells_tp)
        sr = T0.split_rates(gen, SPLIT)
        key = pd.MultiIndex.from_arrays([R.prompt_id, R.rule_id])
        R["po_a"], R["po_b"] = sr.po_a.reindex(key).values, sr.po_b.reindex(key).values
        D = AN.residual_table(R, A, "primary").reset_index(drop=True)
        del R, sr; gc.collect()
        D["r_a"], D["r_b"] = AN.double_center(D, "po_a").values, AN.double_center(D, "po_b").values
        D = D[D.k >= 2].reset_index(drop=True)
        pools, types = sorted(D.group_id.unique()), sorted(D.type_id.unique())
        P, Tn = len(pools), len(types)
        pi = D.group_id.map({g: i for i, g in enumerate(pools)}).values
        ti = D.type_id.map({t: i for i, t in enumerate(types)}).values
        fold = np.array([fog[g] for g in pools])
        for p in ("B2", "H2"):
            x, y = D[f"r_{p}"].values, D.r_obs.values
            sxy = np.bincount(pi * Tn + ti, x * y, minlength=P * Tn).reshape(P, Tn)
            sxx = np.bincount(pi * Tn + ti, x * x, minlength=P * Tn).reshape(P, Tn)
            beta = np.zeros((P, Tn))
            for f in np.unique(fold):
                beta[fold == f] = sxy[fold != f].sum(0) / sxx[fold != f].sum(0)
            D[f"p_{p}"] = beta[pi, ti] * x
        half = D.config_id.map({c: zlib.crc32(str(c).encode()) & 1 for c in D.config_id.unique()}).values
        cell = D.groupby(["task_key", "rule_id"], sort=False).ngroup().values
        ck = D.groupby(["task_key", "rule_id", "k"], sort=False).ngroup().values
        nc, nck = cell.max() + 1, ck.max() + 1
        ck_cell = np.zeros(nck, int); ck_cell[ck] = cell
        def means(v, mask=None):
            """row-weighted cell mean, k-equal cell mean, cell x k mean (each mapped to rows); NaN where the mask leaves nothing"""
            w = np.ones(len(v)) if mask is None else mask.astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                row = np.bincount(cell, v * w, minlength=nc) / np.bincount(cell, w, minlength=nc)
                mk = np.bincount(ck, v * w, minlength=nck) / np.bincount(ck, w, minlength=nck)
                ok = np.isfinite(mk)
                keq = np.bincount(ck_cell[ok], mk[ok], minlength=nc) / np.bincount(ck_cell[ok], minlength=nc)
            return row[cell], keq[cell], mk[ck]
        y, ya, yb = D.r_obs.values, D.r_a.values, D.r_b.values
        prod = {"sig": ya * yb}
        # design means (response split)
        ma, mb = means(ya), means(yb)
        for nm, i in (("design_row_allk", 0), ("design_kequal_allk", 1), ("design_samek", 2)):
            prod["S_" + nm] = ma[i] * mb[i]
        # cross-half: the other half's mean of r_obs
        o0, o1 = means(y, half == 0), means(y, half == 1)
        for nm, i in (("crosshalf_row_allk", 0), ("crosshalf_kequal_allk", 1), ("crosshalf_samek", 2)):
            prod["S_" + nm] = y * np.where(half == 1, o0[i], o1[i])
        mp = {p: means(D[f"p_{p}"].values) for p in ("B2", "H2")}
        prod["E_total"] = (y - D.p_B2.values) ** 2 - (y - D.p_H2.values) ** 2
        for nm, i in (("row_allk", 0), ("kequal_allk", 1), ("samek", 2)):
            prod["E_" + nm] = (y - mp["B2"][i]) ** 2 - (y - mp["H2"][i]) ** 2
        ki = D.k.values - 2
        SUM, CNT = {}, {}
        for n, v in prod.items():
            ok = np.isfinite(v)
            SUM[n] = np.bincount((pi * 9 + ki)[ok], v[ok], minlength=P * 9).reshape(P, 9)
            CNT[n] = np.bincount((pi * 9 + ki)[ok], minlength=P * 9).reshape(P, 9).astype(float)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, P, size=(B, P))
        M = np.zeros((B, P)); np.add.at(M, (np.repeat(np.arange(B), P), idx.ravel()), 1.0)
        M = np.vstack([np.ones((1, P)), M])
        m = {n: np.nanmean((M @ SUM[n]) / (M @ CNT[n]), 1) for n in prod}
        def put(q, a, note):
            bt = a[1:][np.isfinite(a[1:])]
            rows.append({"split": SPLIT, "generator": gen, "quantity": q, "est": float(a[0]), "lo": float(np.quantile(bt, 0.025)),
                         "hi": float(np.quantile(bt, 0.975)), "support": "k>=2", "note": note})
        for n in prod:
            if n.startswith("S_"):
                put("share_signal_" + n[2:], m[n] / m["sig"], "share of the real effect")
            elif n.startswith("E_") and n != "E_total":
                put("share_edge_" + n[2:], m[n] / m["E_total"], "share of the probe's edge, fixed slopes")
        put("signal_x1e3", 1e3 * m["sig"], ""); put("edge_total_x1e3", 1e3 * m["E_total"], "")
        print(gen, "done", flush=True)
        del D; gc.collect()
    R_ = pd.DataFrame(rows)
    T = pd.read_csv(OUT / "explain_t0b_train.csv")
    for q_old, q_new in (("share_signal_list_independent", "share_signal_ceiling_test_original"),
                         ("share_signal_list_independent_samek", "share_signal_ceiling_test_original_samek"),
                         ("share_edge_list_independent", "share_edge_ceiling_test_original")):
        t = T[T.quantity == q_old]
        R_ = pd.concat([R_, t[["split", "generator", "est", "lo", "hi"]].assign(quantity=q_new, support="k>=1 (k = 1 rows are zero)",
                                                                                 note="explain_t0b_train.csv; cell-mean predictor with its own refitted slope")])
    R_.to_csv(OUT / "explain_reconcile_train.csv", index=False)
    R_["s"] = R_.est.round(3).astype(str) + " [" + R_.lo.round(3).astype(str) + "," + R_.hi.round(3).astype(str) + "]"
    with pd.option_context("display.width", 220):
        print(R_.pivot_table(index="quantity", columns="generator", values="s", aggfunc="first", sort=False)[list(GENS)].to_string())

if __name__ == "__main__":
    main()
