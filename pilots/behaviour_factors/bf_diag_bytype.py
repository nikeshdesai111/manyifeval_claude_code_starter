"""EXPLORATORY diagnostic (2026-12-06, after the frozen held-out run; not part of PRESPEC_ordered_relationships):
the task-general advantage and the ordered-companion closure broken down by the TARGET's instruction type, and the
primary quantities recomputed without quotation targets. Same contrasts, weights, coefficients and bootstrap as the
registered analysis; frozen tables are not touched. Writes tables/diag_bytype_<split>.csv.
  MIFE_K10_SPLIT=train|test PYTHONPATH=src:pilots/behaviour_factors python pilots/behaviour_factors/bf_diag_bytype.py
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bf_guard
SPLIT = os.environ.get("MIFE_K10_SPLIT", "train")
bf_guard.require(SPLIT)
import numpy as np, pandas as pd
import bf_lib as L
sys.path.insert(0, str(L.HERE.parent / "results_page_v2"))
import explain_fit as EF
COLS = EF.t_columns()
SFX = "" if SPLIT == "train" else "_test"
BOOT = 2000 if SPLIT == "train" else 10000
Q = L.TIX["startend:quotation"]
ridge = pd.read_csv(L.TB / "closure_ridge_train.csv").set_index(["generator", "factor", "set"]).ridge
rows = []
for gen in L.GENS:
    for factor in ("position", "append", "companion"):
        z = np.load(L.CACHE / f"reg_{gen}_{factor}{SFX}.npz", allow_pickle=True)
        W, y, typ = z["W"], z["ybar"], z["type"]
        pool = pd.factorize(z["pool_id"], sort=True)[0]; npool = pool.max() + 1
        Ws = W.sum(); w = W / Ws
        R = np.c_[y - z["xbar|B2"], y - z["xbar|H2"]]
        f = np.load(L.TB / "coefs" / f"aug_{gen}_{factor}_O.npz", allow_pickle=True)
        ix = [COLS.index(c) for c in f["columns"]]
        X = z["dF"][:, ix].astype(float)
        if SPLIT == "train":
            C = L.oof_fit(X, R, w, z["fold"], typ, ridge=float(ridge[(gen, factor, "O")]))
        else:
            C = np.zeros_like(R)
            for g in np.unique(typ):
                if f"type{g}" in f:
                    C[typ == g] = X[typ == g] @ f[f"type{g}"][:, 1:]
        G = w[:, None] * (2 * R * C - C * C)
        e = lambda p: w * (y - z[f"xbar|{p}"]) ** 2 - 0.5 * z[f"edep|{p}"] / Ws
        comp = {"adv": e("B2") - e("H2"), "text_gain": G[:, 0], "probe_gain": G[:, 1], "closure": G[:, 0] - G[:, 1], "weight": w}
        if "xbar|B2+O" in z and "xbar|H2+O" in z:
            comp["refit_closure"] = (e("B2") - e("H2")) - (e("B2+O") - e("H2+O"))
        key = pool * 15 + typ
        M = {k: np.bincount(key, v, npool * 15).reshape(npool, 15) for k, v in comp.items()}

        PRESENT = M["weight"].sum(0) > 0

        def derive(m):
            o = {}
            tot = {k: v.sum() for k, v in m.items()}
            nq = {k: v.sum() - v[Q] for k, v in m.items()}
            for t in range(15):
                if PRESENT[t]:
                    nm = L.SHORT[L.TYPES[t]]
                    for k in m:
                        o[f"{nm}||{k}_x1e3"] = 1e3 * m[k][t] if k != "weight" else m[k][t]
                    o[f"{nm}||share_of_advantage"] = m["adv"][t] / tot["adv"]
                    o[f"{nm}||share_of_closure"] = m["closure"][t] / tot["closure"]
            o["ALL||adv_x1e3"], o["ALL||closure_x1e3"], o["ALL||closure_share"] = 1e3 * tot["adv"], 1e3 * tot["closure"], tot["closure"] / tot["adv"]
            # without quotation targets: renormalised to the remaining weight
            o["WITHOUT QUOTATION||adv_x1e3"] = 1e3 * nq["adv"] / nq["weight"]
            o["WITHOUT QUOTATION||text_gain_x1e3"] = 1e3 * nq["text_gain"] / nq["weight"]
            o["WITHOUT QUOTATION||probe_gain_x1e3"] = 1e3 * nq["probe_gain"] / nq["weight"]
            o["WITHOUT QUOTATION||closure_x1e3"] = 1e3 * nq["closure"] / nq["weight"]
            o["WITHOUT QUOTATION||closure_share"] = nq["closure"] / nq["adv"]
            if "refit_closure" in m:
                o["ALL||refit_closure_x1e3"] = 1e3 * tot["refit_closure"]
                o["WITHOUT QUOTATION||refit_closure_x1e3"] = 1e3 * nq["refit_closure"] / nq["weight"]
            return o

        est = derive({k: v.sum(0) for k, v in M.items()})
        idx = np.random.default_rng(L.SEED).integers(0, npool, (BOOT, npool))
        bs = np.array([list(derive({k: v[i].sum(0) for k, v in M.items()}).values()) for i in idx])
        rows.append(pd.DataFrame({"split": SPLIT, "generator": gen, "factor": factor, "quantity": list(est), "est": list(est.values()),
                                  "lo": np.nanpercentile(bs, 2.5, 0), "hi": np.nanpercentile(bs, 97.5, 0), "p_le0": (bs <= 0).mean(0)}))
pd.concat(rows, ignore_index=True).to_csv(L.TB / f"diag_bytype_{SPLIT}.csv", index=False)
