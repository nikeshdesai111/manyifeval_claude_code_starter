"""Apply mode for PRESPEC_ordered_relationships: saved training-pool coefficients applied unchanged (no fitting).
Held-out pools only under the hashed specification (bf_guard). On training pools it is an in-sample pipeline check.
  MIFE_K10_SPLIT=test ... bf_reg_build.py   then   MIFE_K10_SPLIT=test ... bf_heldout.py
Statements per model: S1 closure(O) > 0 on each factor; S2 text gain against probe gain (reported); S3 appended-after table
predicts after-side swaps better than before-side swaps; S4 order table from position moves predicts swaps beyond the
presence fit; S5 closure(O) larger where the ordered-companion behaviour component is larger. Holm over 8 per model.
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
SFX = "" if SPLIT == "train" else "_test" + ("" if os.environ.get("MIFE_EXPLAIN_LISTS", "original") == "original" else "_alllists")
BOOT = 2000 if SPLIT == "train" else 10000
ib = [COLS.index(f"before:{t}") for t in L.TYPES]; ia = [COLS.index(f"after:{t}") for t in L.TYPES]
SETS = ["O", "Bd", "N", "O+Bd+N", "ALL"]


def by_type(X, coef, typ, col=None):
    c = np.zeros(len(X))
    for g in np.unique(typ):
        b = coef[int(g)]
        if b is None or np.isnan(b).any():
            continue
        m = typ == g
        c[m] = X[m] @ (b if col is None else b[:, col])
    return c


rows = []
ALLBS = {}
for gen in L.GENS:
    X_ = np.load(L.TB / "coefs" / f"cross_{gen}.npz", allow_pickle=True)
    stat = {}
    for factor in ("position", "append", "companion"):
        z = np.load(L.CACHE / f"reg_{gen}_{factor}{SFX}.npz", allow_pickle=True)
        W, y, typ = z["W"], z["ybar"], z["type"]
        pool = pd.factorize(z["pool_id"], sort=True)[0]; npool = pool.max() + 1
        w = W / W.sum(); dF = z["dF"].astype(float)
        S = lambda x, m=None: np.bincount(pool, weights=w * x * (1 if m is None else m), minlength=npool)
        ge = lambda p: S((y - z[f"xbar|{p}"]) ** 2) - 0.5 * np.bincount(pool, z[f"edep|{p}"], npool) / W.sum()
        cols = {"adv": ge("B2") - ge("H2"), "adv_tbl": ge("B2+T") - ge("H2+T")}
        preds = list(z["preds"])
        has_refit = "B2+O" in preds and "H2+O" in preds
        if has_refit:   # secondary: full refits with the ordered-companion block
            cols["e|B2"], cols["e|H2"], cols["e|B2+O"], cols["e|H2+O"] = ge("B2"), ge("H2"), ge("B2+O"), ge("H2+O")
            mdir = L.HERE / "refits" / ("models" if SPLIT != "train" else "_none_") / gen
            bad = set()
            for nm in ("B2+O", "H2+O"):
                if (mdir / f"{nm}.json").exists():
                    bad |= set(__import__("json").loads((mdir / f"{nm}.json").read_text())["not_converged"])
            okt = ~np.isin(typ, [L.TIX[t] for t in bad])
            gk = lambda p: S((y - z[f"xbar|{p}"]) ** 2, okt) - 0.5 * np.bincount(pool, okt * z[f"edep|{p}"], npool) / W.sum()
            for p in ("B2", "H2", "B2+O", "H2+O"):
                cols[f"ek|{p}"] = gk(p)
        R = {"B2": y - z["xbar|B2"], "H2": y - z["xbar|H2"]}
        for s in SETS:
            f = np.load(L.TB / "coefs" / f"aug_{gen}_{factor}_{s}.npz", allow_pickle=True)
            ix = [COLS.index(c) for c in f["columns"]]
            co = {g: (f[f"type{g}"] if f"type{g}" in f else None) for g in range(15)}
            for j, p in enumerate(("B2", "H2"), 1):
                c = by_type(dF[:, ix], co, typ, j)
                cols[f"g|{s}|{p}"] = S(2 * R[p] * c - c * c)
                if s == "O":
                    cb = by_type(dF[:, ix], co, typ, 0) ** 2
                    o = np.argsort(cb); cut = cb[o][min(np.searchsorted(np.cumsum(w[o]), 0.5), len(o) - 1)]
                    cols[f"hi|{p}"], cols[f"lo|{p}"] = S(2 * R[p] * c - c * c, cb > cut), S(2 * R[p] * c - c * c, cb <= cut)
        if factor == "companion":
            P, D = dF[:, ib] + dF[:, ia], dF[:, ib] - dF[:, ia]
            later = z["later"].astype(bool)
            dd = np.eye(15)[z["cb"]] - np.eye(15)[z["ca"]]
            ca_ = by_type(2 * dd, {g: X_["append_mean_and_after"][g][15:] for g in range(15)}, typ)
            for nm, m in (("aft", later), ("bef", ~later)):
                cols[f"s3|{nm}"], cols[f"s3w|{nm}"] = S(2 * y * ca_ - ca_ * ca_, m), S(np.ones(len(y)), m)
            r = y - by_type(P, {g: X_["swap_presence_only"][g] for g in range(15)}, typ)
            cD = by_type(D, {g: X_["order_from_position"][g] for g in range(15)}, typ)
            cols["s4"] = S(2 * r * cD - cD * cD)
        M = pd.DataFrame(cols); cn = list(M.columns); Mv = M.values

        def derive(v):
            m = dict(zip(cn, v)); o = {"adv_general_x1e3|B2 vs H2": 1e3 * m["adv"], "adv_general_x1e3|B2+T vs H2+T": 1e3 * m["adv_tbl"]}
            for s in SETS:
                o[f"{s}||text_gain_x1e3"], o[f"{s}||probe_gain_x1e3"] = 1e3 * m[f"g|{s}|B2"], 1e3 * m[f"g|{s}|H2"]
                o[f"{s}||closure_x1e3"] = 1e3 * (m[f"g|{s}|B2"] - m[f"g|{s}|H2"])
                o[f"{s}||closure_share"] = (m[f"g|{s}|B2"] - m[f"g|{s}|H2"]) / m["adv"]
            o["S1 closure(O)_x1e3"] = o["O||closure_x1e3"]
            o["S2 text gain minus probe gain from O (same as S1); text gain_x1e3"] = o["O||text_gain_x1e3"]
            o["S2 probe gain_x1e3"] = o["O||probe_gain_x1e3"]
            if "e|B2+O" in m:
                o["SECONDARY refit: text gain from O_x1e3"] = 1e3 * (m["e|B2"] - m["e|B2+O"])
                o["SECONDARY refit: probe gain from O_x1e3"] = 1e3 * (m["e|H2"] - m["e|H2+O"])
                o["SECONDARY refit: closure(O)_x1e3"] = 1e3 * ((m["e|B2"] - m["e|H2"]) - (m["e|B2+O"] - m["e|H2+O"]))
                o["SECONDARY refit: closure(O) share"] = ((m["e|B2"] - m["e|H2"]) - (m["e|B2+O"] - m["e|H2+O"])) / m["adv"]
                o["SECONDARY refit, non-converged types dropped: closure(O)_x1e3"] = 1e3 * ((m["ek|B2"] - m["ek|H2"]) - (m["ek|B2+O"] - m["ek|H2+O"]))
            o["S5 closure(O) high minus low half_x1e3"] = 1e3 * ((m["hi|B2"] - m["hi|H2"]) - (m["lo|B2"] - m["lo|H2"]))
            if "s4" in m:
                o["S3 appended-after table: gain on after-side minus before-side swaps_x1e3"] = 1e3 * (m["s3|aft"] / m["s3w|aft"] - m["s3|bef"] / m["s3w|bef"])
                o["S3 gain on after-side swaps_x1e3"], o["S3 gain on before-side swaps_x1e3"] = 1e3 * m["s3|aft"] / m["s3w|aft"], 1e3 * m["s3|bef"] / m["s3w|bef"]
                o["S4 order table from position: gain on swaps beyond presence_x1e3"] = 1e3 * m["s4"]
            return o

        est = derive(Mv.sum(0))
        idx = np.random.default_rng(L.SEED).integers(0, npool, (BOOT, npool))
        bs = np.array([list(derive(Mv[i].sum(0)).values()) for i in idx])
        for j, q in enumerate(est):
            ALLBS.setdefault((factor, q), {})[gen] = (est[q], bs[:, j])
        rows.append(pd.DataFrame({"split": SPLIT, "generator": gen, "factor": factor, "n_pools": npool, "n_triplets": len(W), "quantity": list(est),
                                  "est": list(est.values()), "lo": np.percentile(bs, 2.5, 0), "hi": np.percentile(bs, 97.5, 0), "p_le0": (bs <= 0).mean(0)}))
r = pd.concat(rows, ignore_index=True)
prim = r.quantity.str.match(r"^(S1 |S5 |S3 appended-after table|S4 )")
r["p_holm"] = np.nan
for g in L.GENS:
    m = prim & (r.generator == g)
    p = np.maximum(r.loc[m, "p_le0"].values, 1.0 / BOOT); o = np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))); h = np.empty(len(p)); h[o] = np.minimum(adj, 1)
    r.loc[m, "p_holm"] = h
    assert m.sum() == 8
r["replicates"] = np.where(prim, (r.est > 0) & (r.p_holm < 0.05), np.nan)
tg = r[r.quantity == "O||text_gain_x1e3"].set_index(["generator", "factor"]).est    # S1 also needs a positive text gain
s1 = r.quantity.str.startswith("S1 ")
r.loc[s1, "replicates"] = r[s1].replicates.values * np.array([float(tg[(g, f)] > 0) for g, f in zip(r[s1].generator, r[s1].factor)])
# across models (descriptive): equal-weight mean over the three models, pools resampled jointly (identical draws per model)
xm = []
for (factor, q), dct in ALLBS.items():
    if len(dct) == len(L.GENS):
        e = np.mean([dct[g][0] for g in L.GENS]); b = np.mean([dct[g][1] for g in L.GENS], axis=0)
        xm.append(dict(split=SPLIT, generator="MEAN OF MODELS", factor=factor, quantity=q, est=e, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), p_le0=(b <= 0).mean()))
r = pd.concat([r, pd.DataFrame(xm)], ignore_index=True)
nrep = r[r.replicates.notna()].groupby(["factor", "quantity"]).replicates.sum()
r["n_models_replicating"] = [nrep.get((f, q), np.nan) for f, q in zip(r.factor, r.quantity)]
prim = r.quantity.str.match(r"^(S1 |S5 |S3 appended-after table|S4 )") & (r.generator != "MEAN OF MODELS")
r.to_csv(L.TB / f"heldout_summary_{SPLIT}{SFX.replace('_test', '')}.csv", index=False)
x = r[prim].copy(); x["v"] = x.est.round(2).astype(str) + " [" + x.lo.round(2).astype(str) + "," + x.hi.round(2).astype(str) + "] p=" + x.p_holm.round(3).astype(str)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(x.pivot(index=["factor", "quantity"], columns="generator", values="v")[L.GENS].to_string())
