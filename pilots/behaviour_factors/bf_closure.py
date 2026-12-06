"""Block closure on the REGISTERED contrasts with the REGISTERED weights and the three-task correction (TRAIN, exploratory).

Blocks of the existing structure table (nothing added):
  O  ordered companions: each companion type before / after the target      Bd boundary: first, last
  N  neighbours: previous / next instruction's type                          C  controls: slot-by-count, last-slot type
Residual augmentation: per target instruction type, out of fold by pool, the task-averaged residual of a predictor's
shift (observed - predicted) is regressed on the change in the block's columns; gain = sum W [r^2 - (r - c)^2] / sum W.\nRidge strength per block set: the grid value with the largest summed out-of-fold gain of the two predictors.
Table columns are identical for the three tasks of a triplet, so only the task-averaged error changes and the gain is a
gain in the task-GENERAL error. closure(block) = gain(text B2) - gain(probe H2).
Outputs (tables/): closure_train.csv (every set, both predictors' gains, closure, shares, conditional contributions),
closure_verify_train.csv (augmentation against full refits), closure_specificity_train.csv, coefs/ (all-pool fits).
  PYTHONPATH=src .venv/bin/python pilots/behaviour_factors/bf_closure.py
"""
import numpy as np, pandas as pd
import bf_lib as L
import sys
sys.path.insert(0, str(L.HERE.parent / "results_page_v2"))
import explain_fit as EF
COLS = EF.t_columns()
pick = lambda *pre: [i for i, c in enumerate(COLS) if c.split(":")[0] in pre or c in pre or (pre[0] == "slot" and c.startswith("slot"))]
BL = {"O": pick("before", "after"), "Bd": pick("is_first", "is_last"), "N": pick("prev_type", "next_type"),
      "C": [i for i, c in enumerate(COLS) if c.startswith("slot") or c.startswith("last_type")]}
assert sum(len(v) for v in BL.values()) == len(COLS)
SETS = {"O": "O", "Bd": "Bd", "N": "N", "C": "C", "O+Bd": "O Bd", "O+N": "O N", "Bd+N": "Bd N", "O+Bd+N": "O Bd N",
        "ALL": "O Bd N C", "ALL-O": "Bd N C", "ALL-Bd": "O N C", "ALL-N": "O Bd C", "ALL-C": "O Bd N"}
REFIT = {"ALL": ("B2+T", "H2+T"), "Bd": ("B2+Tb", "H2+Bd"), "O": ("B2+O", "H2+O"), "N": ("B2+N", "H2+N"), "O+Bd+N": ("B2+OBN", "H2+OBN")}
BOOT = 5000
RIDGES = (1e-3, 0.03, 0.3, 3.0, 30.0)
chosen = {}
(L.TB / "coefs").mkdir(exist_ok=True)


def fit_all(X, Y, w, grp, ridge=1e-3):
    out = {}
    for g in np.unique(grp):
        ig = grp == g
        Xt = X[ig]; XtW = (Xt * w[ig][:, None]).T
        A = XtW @ Xt
        out[int(g)] = np.linalg.solve(A + ridge * (np.trace(A) / A.shape[0] + 1e-12) * np.eye(A.shape[0]), XtW @ Y[ig])
    return out


res, ver, spec = [], [], []
for gen in L.GENS:
    for factor in ("position", "append", "companion"):
        z = np.load(L.CACHE / f"reg_{gen}_{factor}.npz", allow_pickle=True)
        W, y, fold, typ = z["W"], z["ybar"], z["fold"], z["type"]
        pool = pd.factorize(z["pool_id"], sort=True)[0]
        preds = list(z["preds"])
        dF = z["dF"].astype(np.float64)
        Wt = W.sum()
        w = W / Wt
        S = lambda x: np.bincount(pool, weights=w * x, minlength=50)
        cols = {"sig_avg": S(y * y) - np.bincount(pool, z["w2V_over_W"], 50) / Wt,
                "sig_dep": (np.bincount(pool, z["wyy_dep"], 50) - np.bincount(pool, z["wV"], 50) + np.bincount(pool, z["w2V_over_W"], 50)) / Wt}
        for p in preds:
            cols[f"eavg|{p}"] = S((y - z[f"xbar|{p}"]) ** 2)
            cols[f"edep|{p}"] = np.bincount(pool, z[f"edep|{p}"], 50) / Wt
        R = np.c_[y, y - z["xbar|B2"], y - z["xbar|H2"]]
        cbeh = {}
        for s, bl in SETS.items():
            ix = sum((BL[b] for b in bl.split()), [])
            X = dF[:, ix]
            best = None
            for rg in RIDGES:   # shrinkage chosen per set by the summed out-of-fold gain of the two predictors (symmetric)
                C_ = L.oof_fit(X, R, w, fold, typ, ridge=rg)
                G_ = 2 * R * C_ - C_ * C_
                sc = (w[:, None] * G_[:, 1:]).sum()
                if best is None or sc > best[0]:
                    best = (sc, rg, C_, G_)
            _, rg, C, G = best
            chosen[(gen, factor, s)] = rg
            cols[f"g|{s}|beh"], cols[f"g|{s}|B2"], cols[f"g|{s}|H2"] = S(G[:, 0]), S(G[:, 1]), S(G[:, 2])
            cbeh[s] = C[:, 0]
            if s in ("O", "Bd", "N", "O+Bd+N", "ALL"):
                co = fit_all(X, R, w, typ, ridge=rg)   # columns: behaviour, B2 residual, H2 residual
                np.savez(L.TB / "coefs" / f"aug_{gen}_{factor}_{s}.npz", columns=np.array([COLS[i] for i in ix]), **{f"type{g}": v for g, v in co.items()})
        # specificity: contrasts where the ordered-companion behaviour is large vs small (component from other pools)
        for s in ("O", "Bd", "N"):
            c2 = cbeh[s] ** 2
            o = np.argsort(c2); cut = c2[o][np.searchsorted(np.cumsum(w[o]), 0.5)]
            for nm, m in (("hi", c2 > cut), ("lo", c2 <= cut)):
                mf = m.astype(float)
                for p in ("B2", "H2", "B2+T", "H2+T"):
                    cols[f"h|{s}|{nm}|e|{p}"] = S(mf * (y - z[f"xbar|{p}"]) ** 2) - 0.5 * np.bincount(pool, m * z[f"edep|{p}"], 50) / Wt
                Cs = L.oof_fit(dF[:, BL[s]], R[:, 1:], w, fold, typ, ridge=chosen[(gen, factor, s)])
                Gs = 2 * R[:, 1:] * Cs - Cs * Cs
                cols[f"h|{s}|{nm}|g|B2"], cols[f"h|{s}|{nm}|g|H2"] = S(mf * Gs[:, 0]), S(mf * Gs[:, 1])
        M = pd.DataFrame(cols); cn = list(M.columns); Mv = M.values

        def derive(v):
            m = dict(zip(cn, v)); o = {}
            gen_e = lambda p: m[f"eavg|{p}"] - 0.5 * m[f"edep|{p}"]
            sg = m["sig_avg"] - 0.5 * m["sig_dep"]
            adv = gen_e("B2") - gen_e("H2")
            o["signal_general_x1e3"] = 1e3 * sg
            o["adv_general_x1e3|B2 vs H2"] = 1e3 * adv
            o["adv_specific_x1e3|B2 vs H2"] = 1e3 * 1.5 * (m["edep|B2"] - m["edep|H2"])
            o["adv_general_x1e3|B2+T vs H2+T"] = 1e3 * (gen_e("B2+T") - gen_e("H2+T"))
            for s in SETS:
                o[f"{s}||behaviour_share"] = m[f"g|{s}|beh"] / sg
                o[f"{s}||text_gain_x1e3"] = 1e3 * m[f"g|{s}|B2"]
                o[f"{s}||probe_gain_x1e3"] = 1e3 * m[f"g|{s}|H2"]
                o[f"{s}||closure_x1e3"] = 1e3 * (m[f"g|{s}|B2"] - m[f"g|{s}|H2"])
                o[f"{s}||closure_share"] = (m[f"g|{s}|B2"] - m[f"g|{s}|H2"]) / adv
            for b in BL:
                for q in ("text_gain_x1e3", "probe_gain_x1e3", "closure_x1e3", "closure_share"):
                    o[f"{b} given the other three||{q}"] = o[f"ALL||{q}"] - o[f"ALL-{b}||{q}"]
            for a, b in (("O", "Bd"), ("O", "N"), ("Bd", "N")):
                o[f"{a} given {b}||closure_x1e3"] = o[f"{a}+{b}||closure_x1e3"] - o[f"{b}||closure_x1e3"]
                o[f"{b} given {a}||closure_x1e3"] = o[f"{a}+{b}||closure_x1e3"] - o[f"{a}||closure_x1e3"]
            for s, (tp, pp) in REFIT.items():
                if tp in preds:
                    o[f"VERIFY {s}||text_gain_refit_x1e3"] = 1e3 * (gen_e("B2") - gen_e(tp))
                    o[f"VERIFY {s}||text_gain_aug_x1e3"] = o[f"{s}||text_gain_x1e3"]
                if pp in preds:
                    o[f"VERIFY {s}||probe_gain_refit_x1e3"] = 1e3 * (gen_e("H2") - gen_e(pp))
                    o[f"VERIFY {s}||probe_gain_aug_x1e3"] = o[f"{s}||probe_gain_x1e3"]
                if tp in preds and pp in preds:
                    o[f"VERIFY {s}||closure_refit_x1e3"] = 1e3 * (adv - (gen_e(tp) - gen_e(pp)))
                    o[f"VERIFY {s}||closure_aug_x1e3"] = o[f"{s}||closure_x1e3"]
            for s in ("O", "Bd", "N"):
                for nm in ("hi", "lo"):
                    a0 = m[f"h|{s}|{nm}|e|B2"] - m[f"h|{s}|{nm}|e|H2"]
                    o[f"SPEC {s} {nm}||adv_general_x1e3"] = 1e3 * a0
                    o[f"SPEC {s} {nm}||closure_by_block_x1e3"] = 1e3 * (m[f"h|{s}|{nm}|g|B2"] - m[f"h|{s}|{nm}|g|H2"])
                    o[f"SPEC {s} {nm}||closure_share"] = (m[f"h|{s}|{nm}|g|B2"] - m[f"h|{s}|{nm}|g|H2"]) / a0
                    o[f"SPEC {s} {nm}||closure_by_table_refit_x1e3"] = 1e3 * (a0 - (m[f"h|{s}|{nm}|e|B2+T"] - m[f"h|{s}|{nm}|e|H2+T"]))
            return o

        est = derive(Mv.sum(0))
        rng = np.random.default_rng(L.SEED)
        idx = rng.integers(0, 50, (BOOT, 50))
        bs = np.array([list(derive(Mv[i].sum(0)).values()) for i in idx])
        res.append(pd.DataFrame({"generator": gen, "factor": factor, "n_triplets": len(W), "quantity": list(est), "est": list(est.values()),
                                 "lo": np.nanpercentile(bs, 2.5, 0), "hi": np.nanpercentile(bs, 97.5, 0), "p_le0": (bs <= 0).mean(0)}))
        print(gen, factor, "done", flush=True)
r = pd.concat(res, ignore_index=True)
# Holm per model over the primary family: closure of O, Bd, N alone and given the other three, x three factors (18 tests)
prim = r.quantity.isin([f"{b}||closure_x1e3" for b in ("O", "Bd", "N")] + [f"{b} given the other three||closure_x1e3" for b in ("O", "Bd", "N")])
r["p_holm"] = np.nan
for g in L.GENS:
    m = prim & (r.generator == g)
    p = np.maximum(r.loc[m, "p_le0"].values, 1.0 / BOOT)
    o = np.argsort(p); adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))); h = np.empty(len(p)); h[o] = np.minimum(adj, 1)
    r.loc[m, "p_holm"] = h
r.to_csv(L.TB / "closure_train.csv", index=False)
pd.DataFrame([(a, b, c, v) for (a, b, c), v in chosen.items()], columns=["generator", "factor", "set", "ridge"]).to_csv(L.TB / "closure_ridge_train.csv", index=False)
