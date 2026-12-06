"""Is the ordered instruction-type relationship ONE behavioural property across position, appending and companions?
(TRAIN, exploratory; observed behaviour only, registered contrasts and weights, task-averaged shifts.)

For a target of type A and a companion type B write  presence P[A,B] = effect of B being in the list (either side) and
order D[A,B] = half the difference between B before and B after the target. In table columns: P = before + after,
D = before - after. A position move changes only D; a swap changes P and D; an append adds B after the target (P - D).
Transfers (coefficients per target type from the SOURCE experiment on the other folds' pools, applied to the TARGET
experiment's contrasts in the held-out fold; gain = sum W [r^2 - (r - c)^2] / sum W, r = observed shift after the stated
nuisance fit; reported with the own-experiment gain of the same features):
  swap->position      order D from swaps predicts position moves
  position->swap      order D from moves predicts swaps, beyond the swap experiment's own presence fit
  swap->append        P - D from swaps predicts appends, beyond a per-type mean (the common burden is not identified by swaps)
  append->swap(after) / append->swap(before)   the appended-after effect predicts swaps of a companion that sits after /
                      before the target: equal if only compatibility mattered, unequal if order matters
  swap(before)->swap(after)   the same question inside the swap experiment
Also the agreement of the fitted tables themselves (all pools; type pairs present in >= 10 pools).
"""
import numpy as np, pandas as pd
import bf_lib as L
import sys
sys.path.insert(0, str(L.HERE.parent / "results_page_v2"))
import explain_fit as EF
COLS = EF.t_columns()
ib = [COLS.index(f"before:{t}") for t in L.TYPES]; ia = [COLS.index(f"after:{t}") for t in L.TYPES]
RG = 0.3


def coefs(X, y, w, fold, typ, ridge=RG):
    out = {}
    for g in np.unique(typ):
        ig = typ == g
        for f in list(range(5)) + [-1]:
            m = ig & (fold != f)
            Xt = X[m]; XtW = (Xt * w[m][:, None]).T; A = XtW @ Xt
            out[(int(g), f)] = np.linalg.solve(A + ridge * (np.trace(A) / A.shape[0] + 1e-12) * np.eye(A.shape[0]), XtW @ y[m])
    return out


def apply(X, co, fold, typ, sl=None):
    c = np.zeros(len(X))
    for g in np.unique(typ):
        for f in range(5):
            m = (typ == g) & (fold == f)
            if m.any() and (int(g), f) in co:
                b = co[(int(g), f)]
                c[m] = X[m] @ (b if sl is None else b[sl])
    return c


def load(gen, factor):
    z = np.load(L.CACHE / f"reg_{gen}_{factor}.npz", allow_pickle=True)
    d = dict(W=z["W"], y=z["ybar"], fold=z["fold"], typ=z["type"], pool=pd.factorize(z["pool_id"], sort=True)[0])
    dF = z["dF"].astype(float)
    d["P"], d["D"] = dF[:, ib] + dF[:, ia], dF[:, ib] - dF[:, ia]
    d["w"] = d["W"] / d["W"].sum()
    d["pool_id"] = z["pool_id"]
    for k in ("later", "ca", "cb", "added"):
        if k in z: d[k] = z[k]
    return d


rows, tabs = [], []
for gen in L.GENS:
    po, ap, cp = (load(gen, f) for f in ("position", "append", "companion"))
    assert np.abs(po["P"]).max() < 1e-6
    PD = lambda d: np.c_[d["P"], d["D"]]
    c_cp = coefs(PD(cp), cp["y"], cp["w"], cp["fold"], cp["typ"])
    c_po = coefs(po["D"], po["y"], po["w"], po["fold"], po["typ"])
    one = lambda d: np.eye(15)[d["typ"]]
    tests = {}
    # swap -> position (order)
    tests["order: swap -> position"] = (po, po["y"], apply(po["D"], c_cp, po["fold"], po["typ"], slice(15, 30)), apply(po["D"], c_po, po["fold"], po["typ"]), None)
    # position -> swap (order), beyond the swap experiment's own presence fit
    cP = apply(cp["P"], coefs(cp["P"], cp["y"], cp["w"], cp["fold"], cp["typ"]), cp["fold"], cp["typ"])
    own = apply(PD(cp), c_cp, cp["fold"], cp["typ"]) - cP
    tests["order: position -> swap"] = (cp, cp["y"] - cP, apply(cp["D"], c_po, cp["fold"], cp["typ"]), own, None)
    # swap -> append, beyond a per-type mean
    mu = apply(one(ap), coefs(one(ap), ap["y"], ap["w"], ap["fold"], ap["typ"], 1e-6), ap["fold"], ap["typ"])
    Xa = ap["P"] - ap["D"]      # = 2 x indicator of the added type (after the target)
    craw = apply(PD(ap), c_cp, ap["fold"], ap["typ"])
    cmu = apply(one(ap), coefs(one(ap), craw, ap["w"], ap["fold"], ap["typ"], 1e-6), ap["fold"], ap["typ"])
    c_ap = coefs(np.c_[one(ap), Xa], ap["y"], ap["w"], ap["fold"], ap["typ"])
    own = apply(np.c_[one(ap), Xa], c_ap, ap["fold"], ap["typ"]) - mu
    tests["after-pair: swap -> append"] = (ap, ap["y"] - mu, craw - cmu, own, None)
    # append -> swap, by the side of the swapped companion
    for side, m in (("after", cp["later"]), ("before", ~cp["later"])):
        sub = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in cp.items()}
        sub["w"] = sub["W"] / sub["W"].sum()
        dd = np.eye(15)[sub["cb"]] - np.eye(15)[sub["ca"]]
        c = apply(2 * dd, c_ap, sub["fold"], sub["typ"], slice(15, 30))
        own = apply(dd, coefs(dd, sub["y"], sub["w"], sub["fold"], sub["typ"]), sub["fold"], sub["typ"])
        tests[f"append -> swap of a companion {side} the target"] = (sub, sub["y"], c, own, None)
        if side == "after":
            aft = (sub, dd)
        else:
            c_bef = coefs(dd, sub["y"], sub["w"], sub["fold"], sub["typ"])
    sub, dd = aft
    tests["swap (companion before) -> swap (companion after)"] = (sub, sub["y"], apply(dd, c_bef, sub["fold"], sub["typ"]),
                                                                  apply(dd, coefs(dd, sub["y"], sub["w"], sub["fold"], sub["typ"]), sub["fold"], sub["typ"]), None)
    for name, (d, r, c, own, _) in tests.items():
        S = lambda x: np.bincount(d["pool"], weights=d["w"] * x, minlength=50)
        M = np.c_[S(2 * r * c - c * c), S(2 * r * own - own * own), S(r * c), S(c * c), S(r * r)]
        f = lambda v: (1e3 * v[0], 1e3 * v[1], v[0] / v[1], v[2] / v[3])
        est = f(M.sum(0))
        idx = np.random.default_rng(L.SEED).integers(0, 50, (L.BOOT, 50))
        bs = np.array([f(M[i].sum(0)) for i in idx])
        for j, q in enumerate(["transfer_gain_x1e3", "own_gain_x1e3", "transfer_over_own", "slope_of_observed_on_transferred"]):
            rows.append(dict(generator=gen, test=name, quantity=q, est=est[j], lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5)))
    # agreement of the fitted tables (all pools)
    def table(co, sl):
        return np.array([co[(g, -1)][sl] if (g, -1) in co else np.full(15, np.nan) for g in range(15)])
    npl = np.zeros((15, 15))
    for pid in np.unique(cp["pool_id"]):
        m = cp["pool_id"] == pid
        tt = np.unique(np.r_[cp["typ"][m], cp["ca"][m], cp["cb"][m]])
        npl[np.ix_(tt, tt)] += 1
    ok = (npl >= 10) & ~np.eye(15, dtype=bool)
    Dp, Dc = table(c_po, slice(0, 15)), table(c_cp, slice(15, 30))
    Aa = table(c_ap, slice(15, 30)) * 2
    cpa = table(c_cp, slice(0, 15)) - table(c_cp, slice(15, 30))
    cen = lambda T_: T_ - np.nanmean(np.where(ok, T_, np.nan), 1, keepdims=True)
    for nm, (a, b) in {"order D: position vs swap": (Dp, Dc), "after-pair: append vs swap (row-centred)": (cen(Aa), cen(cpa)),
                       "presence P vs order D (swap)": (cen(table(c_cp, slice(0, 15))), Dc)}.items():
        x, yv = a[ok], b[ok]
        rows.append(dict(generator=gen, test="table agreement: " + nm, quantity="correlation", est=np.corrcoef(x, yv)[0, 1], lo=np.nan, hi=np.nan))
        rows.append(dict(generator=gen, test="table agreement: " + nm, quantity="same_sign_share_large", est=float((np.sign(x) == np.sign(yv))[np.abs(x) > np.quantile(np.abs(x), 0.75)].mean()), lo=np.nan, hi=np.nan))
    cP_all = coefs(cp["P"], cp["y"], cp["w"], cp["fold"], cp["typ"])
    full = lambda co, n: np.array([co[(g, -1)] if (g, -1) in co else np.full(n, np.nan) for g in range(15)])
    (L.TB / "coefs").mkdir(exist_ok=True)
    np.savez(L.TB / "coefs" / f"cross_{gen}.npz", order_from_position=full(c_po, 15), swap_presence_order=full(c_cp, 30),
             swap_presence_only=full(cP_all, 15), append_mean_and_after=full(c_ap, 30), types=np.array(L.TYPES))
    for A in range(15):
        for B in range(15):
            if ok[A, B]:
                tabs.append(dict(generator=gen, target=L.SHORT[L.TYPES[A]], companion=L.SHORT[L.TYPES[B]], n_pools=int(npl[A, B]),
                                 order_position_pts=200 * Dp[A, B], order_swap_pts=200 * Dc[A, B], after_append_pts=100 * Aa[A, B], after_swap_pts=100 * cpa[A, B]))
    print(gen, "done", flush=True)
pd.DataFrame(rows).to_csv(L.TB / "cross_factor_train.csv", index=False)
pd.DataFrame(tabs).to_csv(L.TB / "cross_factor_tables_train.csv", index=False)
r = pd.DataFrame(rows); r["v"] = r.est.round(2).astype(str) + np.where(r.lo.notna(), " [" + r.lo.round(2).astype(str) + "," + r.hi.round(2).astype(str) + "]", "")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print(r.pivot(index=["test", "quantity"], columns="generator", values="v")[L.GENS].to_string())
