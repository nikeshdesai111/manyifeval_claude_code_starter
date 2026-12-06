"""Behavioural descriptions rescored on the REGISTERED contrasts with the REGISTERED weights (TRAIN out of fold,
exploratory). Main-text version of C2.20, C2.22, C2.23: same estimand family as the block closure (C2.24).
Task-general (corrected) signal and advantage; descriptions are instruction-type-level, fitted on other pools.
  position   registered slot-pair contrast (ordering-averaged): slot number (linear), relative position, boundary,
             every slot at every count, which companion types end up before the target (the ordered-companion columns)
  appending  registered append contrast (targets other than the former-last one, from two instructions on):
             common burden, target type, added type, target x added type pair
  companions registered swap contrast: general disruptiveness, target x companion pair, pair by side
The slot-fixed arrangement target (C2.21) has no registered counterpart and keeps its own estimand.
Ridge strength per description: for the predictors' errors, the value with the largest summed out-of-fold gain of the two
predictors (as in bf_closure.py); for the behaviour fit, the value with the largest out-of-fold behaviour gain.
"""
import numpy as np, pandas as pd, scipy.sparse as sp, sys
import bf_lib as L
sys.path.insert(0, str(L.HERE.parent / "results_page_v2"))
import explain_fit as EF
COLS = EF.t_columns()
RIDGES = (1e-3, 0.03, 0.3, 3.0, 30.0)
T = 15
ci = {c: i for i, c in enumerate(COLS)}
oh = lambda idx, n, val=None: sp.csr_matrix((np.ones(len(idx)) if val is None else val, (np.arange(len(idx)), idx)), shape=(len(idx), n))
H = lambda *x: sp.hstack(x).tocsr()
res = []
for gen in L.GENS:
    for factor in ("position", "append", "companion"):
        z = np.load(L.CACHE / f"reg_{gen}_{factor}.npz", allow_pickle=True)
        W, y, fold, typ, k = z["W"], z["ybar"], z["fold"], z["type"], z["strat"].astype(float)
        pool = pd.factorize(z["pool_id"], sort=True)[0]
        Ws = W.sum(); w = W / Ws
        dF = z["dF"].astype(float)
        if factor == "position":
            slotcols = [(c, int(c.split("_of_k")[0][4:]), int(c.split("_of_k")[1])) for c in COLS if c.startswith("slot")]
            ds = sum(dF[:, ci[c]] * s for c, s, _ in slotcols)
            O = dF[:, [ci[c] for c in COLS if c.split(":")[0] in ("before", "after")]]
            Bd = dF[:, [ci["is_first"], ci["is_last"]]]
            F = {"slot number (linear)": ds[:, None], "relative position (linear)": (ds / np.maximum(k - 1, 1))[:, None], "first / last": Bd,
                 "every slot at every count": dF[:, [ci[c] for c, _, _ in slotcols]],
                 "which companion types come before / after": O, "first / last + companion types before / after": np.c_[Bd, O]}
            grp = typ
        elif factor == "append":
            a = z["added"]; kc = (k - 5) / 4
            one = sp.csr_matrix(np.c_[np.ones(len(y)), kc]); Tt, Tk, Ta, Tp = oh(typ, T), oh(typ, T, kc), oh(a, T), oh(typ * T + a, T * T)
            F = {"1 common burden (level, count)": one, "2 + target type": H(one, Tt, Tk), "3 + added type": H(one, Tt, Tk, Ta),
                 "4 + target x added type": H(one, Tt, Tk, Ta, Tp)}
            grp = np.zeros(len(y), int)
        else:
            ca, cb, later = z["ca"], z["cb"], z["later"].astype(float)
            anti = lambda n, ib, ia_, val=None: oh(ib, n, val) - oh(ia_, n, val)
            G_, Pr = anti(T, cb, ca), anti(T * T, typ * T + cb, typ * T + ca)
            Sd = anti(T * T, typ * T + cb, typ * T + ca, later - 0.5)
            F = {"1 general disruptiveness of the companion type": G_, "2 + target x companion type": H(G_, Pr), "3 + side (before / after)": H(G_, Pr, Sd),
                 "side dependence alone": Sd}
            grp = np.zeros(len(y), int)
        S = lambda x: np.bincount(pool, weights=w * x, minlength=50)
        cols = {"sig": S(y * y) - np.bincount(pool, z["w2V_over_W"], 50) / Ws - 0.5 * (np.bincount(pool, z["wyy_dep"], 50) - np.bincount(pool, z["wV"], 50) + np.bincount(pool, z["w2V_over_W"], 50)) / Ws,
                "adv": S((y - z["xbar|B2"]) ** 2 - (y - z["xbar|H2"]) ** 2) - 0.5 * np.bincount(pool, z["edep|B2"] - z["edep|H2"], 50) / Ws}
        R = np.c_[y, y - z["xbar|B2"], y - z["xbar|H2"]]
        for nm, X in F.items():
            best, bestb = None, None   # behaviour and predictors choose their ridge separately: a description both
            for rg in RIDGES:          # predictors already have would otherwise be shrunk away in the behaviour fit
                C = L.oof_fit(X, R, w, fold, grp, ridge=rg); G = 2 * R * C - C * C
                sc, sb = (w[:, None] * G[:, 1:]).sum(), (w * G[:, 0]).sum()
                if best is None or sc > best[0]: best = (sc, G)
                if bestb is None or sb > bestb[0]: bestb = (sb, G)
            G = best[1]
            cols[f"{nm}|beh"], cols[f"{nm}|B2"], cols[f"{nm}|H2"] = S(bestb[1][:, 0]), S(G[:, 1]), S(G[:, 2])
        M = pd.DataFrame(cols); cn = list(M.columns); Mv = M.values
        def derive(v):
            m = dict(zip(cn, v)); o = {"signal_general_x1e3": 1e3 * m["sig"], "adv_general_x1e3": 1e3 * m["adv"]}
            for nm in F:
                o[f"{nm}||share_of_general_signal"] = m[f"{nm}|beh"] / m["sig"]
                o[f"{nm}||missed_by_text_x1e3"] = 1e3 * m[f"{nm}|B2"]
                o[f"{nm}||missed_by_probe_x1e3"] = 1e3 * m[f"{nm}|H2"]
                o[f"{nm}||adv_on_property_x1e3"] = 1e3 * (m[f"{nm}|B2"] - m[f"{nm}|H2"])
                o[f"{nm}||share_of_general_adv"] = (m[f"{nm}|B2"] - m[f"{nm}|H2"]) / m["adv"]
            return o
        est = derive(Mv.sum(0)); idx = np.random.default_rng(L.SEED).integers(0, 50, (L.BOOT, 50))
        bs = np.array([list(derive(Mv[i].sum(0)).values()) for i in idx])
        res.append(pd.DataFrame({"generator": gen, "factor": factor, "quantity": list(est), "est": list(est.values()),
                                 "lo": np.nanpercentile(bs, 2.5, 0), "hi": np.nanpercentile(bs, 97.5, 0)}))
        print(gen, factor, "done", flush=True)
r = pd.concat(res, ignore_index=True); r.to_csv(L.TB / "behaviour_registered_train.csv", index=False)
r[["d", "q"]] = r.quantity.str.split("||", n=1, expand=True, regex=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 200)
for f in ("position", "append", "companion"):
    x = r[(r.factor == f) & r.q.isin(["share_of_general_signal", "share_of_general_adv"])]
    print("=====", f); print(pd.DataFrame({(q[9:], g): x[(x.q == q) & (x.generator == g)].set_index("d").est.round(2) for q in ["share_of_general_signal", "share_of_general_adv"] for g in L.GENS}).to_string())
