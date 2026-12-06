"""Do instruction-type pairs that interact more strongly also depend more on their relative order?
(TRAIN only, exploratory, 2026-12-06; observed behaviour, plus the registered predictors' forecasts of the same quantity.)

Per pool and ordered type pair (target A, companion B), task-averaged:
  P  interaction strength, order-free: from the registered companion swaps, the target's shift when B replaces another
     companion in the same slot (weighted mean, B entering minus B leaving), averaged over the two sides (B before /
     after the target) with equal weight, then centred over the companions of that target. It says how much B differs
     from a typical companion in what it does to A, whichever side it is on.
  D  ordering sensitivity: from lists of 3+ with the TARGET SLOT FIXED, the target's rate when B comes before it minus
     when B comes after it (within every cell pool x set x target x slot that has both; mean over cells). Also for the
     text (B2) and probe (H2) predictions.
Noise and mechanical overlap. The 50 pools are split at random into four groups. Strength^2 is estimated by the product
of the group-1 and group-2 means of P, ordering^2 by the product of the group-3 and group-4 means of D (and squared
errors of a predictor's D likewise). Products of independent groups are unbiased for the squared type-level effect, so
neither measure is inflated by sampling noise, pairs seen in few pools are not pushed up in both, and the two measures
share no pool. 200 random splits are averaged; intervals from 300 pool-bootstrap resamples (40 splits each).
Pairs: both types present together in at least 16 pools. "Within target": ranks taken inside each target type, which
removes the target's overall volatility (a target near 0 or 1 cannot move in either measure).
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bf_guard2
SPLIT = os.environ.get("MIFE_K10_SPLIT", "train")
bf_guard2.require_named(SPLIT, "PRESPEC_strength_order")     # before any data import
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
import bf_lib as L
LISTS = os.environ.get("MIFE_EXPLAIN_LISTS", "all")          # held-out: full design (primary) or original chain lists
NP = 50 if SPLIT == "train" else 22
MINP, COREP = (16, 45) if SPLIT == "train" else (8, 20)      # pools in which a pair must occur; "nearly all pools"
NBOOT = 300 if SPLIT == "train" else 1000
LOGODDS = os.environ.get("MIFE_BF_LOGODDS") == "1"   # sensitivity: effects divided by m(1-m) of the target (first-order log-odds scale)
SFX = ("" if SPLIT == "train" or LISTS == "all" else "_original") + ("_logodds" if LOGODDS else "")
T = 15
Q = L.TIX["startend:quotation"]
CORE = None


def pool_tables(gen):
    if SPLIT == "train":
        d = L.load(gen); d = d[d.k >= 3].reset_index(drop=True)
        X = {"obs": (0.4 * L.cols3(d, "ya") + 0.6 * L.cols3(d, "yb")).mean(1), "B2": L.cols3(d, "B2").mean(1), "H2": L.cols3(d, "H2").mean(1)}
        cf = L.CACHE / f"reg_{gen}_companion.npz"
    else:
        d = pd.read_parquet(L.CACHE / f"wide_{gen}_test.parquet")
        d = d[d.k >= 3]
        if LISTS == "original":
            d = d[d.is_original.astype(bool)]
        d = d.reset_index(drop=True)
        d["pool"] = pd.factorize(d.group_id, sort=True)[0]; d["t"] = d.type_id.map(L.TIX)
        X = {nm: d[[f"{nm}{i}" for i in range(3)]].values.mean(1) for nm in ("obs", "B2", "H2")}
        cf = L.CACHE / f"reg_{gen}_companion_test{'_alllists' if LISTS == 'all' else ''}.npz"
    cell = pd.factorize(pd.MultiIndex.from_frame(d[["pool", "subset_id", "rule_id", "position"]]))[0]
    nc = cell.max() + 1
    r_b, c_b, r_a, c_a = [], [], [], []
    pos = d.position.values
    for i, ty in enumerate(d.types.values):
        for j, tt in enumerate(ty.split("|"), 1):
            if j < pos[i]: r_b.append(i); c_b.append(L.TIX[tt])
            elif j > pos[i]: r_a.append(i); c_a.append(L.TIX[tt])
    Bf = sp.csr_matrix((np.ones(len(r_b)), (r_b, c_b)), shape=(len(d), T))
    Af = sp.csr_matrix((np.ones(len(r_a)), (r_a, c_a)), shape=(len(d), T))
    Cm = sp.csr_matrix((np.ones(len(d)), (cell, np.arange(len(d)))), shape=(nc, len(d)))
    nb, na = (Cm @ Bf).toarray(), (Cm @ Af).toarray()
    both = (nb > 0) & (na > 0)
    first = pd.Series(np.arange(len(d))).groupby(cell).first().values
    cpool, ctyp = d.pool.values[first], d.t.values[first]
    key = (cpool * T + ctyp)
    cnt = np.zeros((NP * T, T)); np.add.at(cnt, key, both.astype(float))
    out = {}
    for nm, x in X.items():
        with np.errstate(all="ignore"):
            diff = np.where(both, (Cm @ Bf.multiply(x[:, None])).toarray() / nb - (Cm @ Af.multiply(x[:, None])).toarray() / na, 0.0)
        s = np.zeros((NP * T, T)); np.add.at(s, key, diff)
        with np.errstate(all="ignore"):
            out["D_" + nm] = (s / cnt).reshape(NP, T, T)
    z = np.load(cf, allow_pickle=True)
    pool = pd.factorize(z["pool_id"], sort=True)[0]
    W, y, typ, ca, cb, later = z["W"], z["ybar"], z["type"], z["ca"], z["cb"], z["later"].astype(bool)
    Ps = []
    for m in (later, ~later):
        num, den = np.zeros((NP, T, T)), np.zeros((NP, T, T))
        np.add.at(num, (pool[m], typ[m], cb[m]), W[m] * y[m]); np.add.at(num, (pool[m], typ[m], ca[m]), -W[m] * y[m])
        np.add.at(den, (pool[m], typ[m], cb[m]), W[m]); np.add.at(den, (pool[m], typ[m], ca[m]), W[m])
        with np.errstate(all="ignore"):
            Ps.append(num / den)
    out["P"] = (Ps[0] + Ps[1]) / 2
    if LOGODDS:
        obs = X["obs"]
        m = np.bincount(d.pool.values * T + d.t.values, obs, NP * T) / np.maximum(np.bincount(d.pool.values * T + d.t.values, minlength=NP * T), 1)
        sc = (np.clip(m, 0.02, 0.98) * (1 - np.clip(m, 0.02, 0.98))).reshape(NP, T, 1)
        out = {k_: v_ / sc for k_, v_ in out.items()}
    return out


def one_split(tb, grp, keep):
    """grp: pool -> 0..3. Returns per-pair arrays (flattened over kept pairs)."""
    def gm(a, g):
        with np.errstate(all="ignore"):
            return np.nanmean(a[grp == g], axis=0)
    P1, P2 = gm(tb["P"], 0), gm(tb["P"], 1)
    cen = lambda M: M - np.nanmean(np.where(keep, M, np.nan), axis=1, keepdims=True)
    P1, P2 = cen(P1), cen(P2)
    D = {(nm, g): gm(tb["D_" + nm], g) for nm in ("obs", "B2", "H2") for g in range(4)}
    SP = P1 * P2
    SD34 = D[("obs", 2)] * D[("obs", 3)]
    SD12 = D[("obs", 0)] * D[("obs", 1)]
    err = lambda p: (D[("obs", 2)] - D[(p, 2)]) * (D[("obs", 3)] - D[(p, 3)])
    return SP, SD34, SD12, err("B2"), err("H2")


def stats(tb, pools, rng, nsplit, keep0):
    res = {}
    acc = {}
    for _ in range(nsplit):
        perm = rng.permutation(len(pools))
        grp_local = np.empty(len(pools), int); grp_local[perm] = np.arange(len(pools)) % 4
        sub = {k: v[pools] for k, v in tb.items()}
        SP, SD, SD12, eT, eH = one_split(sub, grp_local, keep0)
        for scope, km in SCOPES.items():
            k = keep0 & km & np.isfinite(SP) & np.isfinite(SD) & np.isfinite(SD12) & np.isfinite(eT) & np.isfinite(eH)
            a, b, adv = SP[k], SD[k], (eT - eH)[k]
            tg = np.nonzero(k)[0]
            rk = lambda v: np.concatenate([rankdata(v[tg == t]) / (tg == t).sum() for t in np.unique(tg)])
            add = lambda q, v: acc.setdefault((scope, q), []).append(v)
            add("spearman strength vs ordering", np.corrcoef(rankdata(a), rankdata(b))[0, 1])
            add("spearman strength vs ordering, within target", np.corrcoef(rk(a), rk(b))[0, 1])
            add("spearman strength vs probe advantage on ordering", np.corrcoef(rankdata(a), rankdata(adv))[0, 1])
            add("spearman ordering vs probe advantage on ordering", np.corrcoef(rankdata(SD12[k]), rankdata(adv))[0, 1])
            add("spearman ordering vs probe advantage, within target", np.corrcoef(rk(SD12[k]), rk(adv))[0, 1])
            ter = np.digitize(rankdata(a) / len(a), [1 / 3, 2 / 3 + 1e-9])
            for i_, nm in enumerate(("weak third", "middle third", "strong third")):
                m = ter == i_
                add(f"{nm}: ordering effect, mean square x1e4", 1e4 * b[m].mean())
                add(f"{nm}: text error on ordering, mean square x1e4", 1e4 * eT[k][m].mean())
                add(f"{nm}: probe error on ordering, mean square x1e4", 1e4 * eH[k][m].mean())
                add(f"{nm}: probe advantage on ordering x1e4", 1e4 * adv[m].mean())
            tm = lambda v_: np.array([v_[tg == t].mean() for t in np.unique(tg)])
            if len(np.unique(tg)) >= 5:
                add("spearman strength vs ordering, between targets (target means)", np.corrcoef(rankdata(tm(a)), rankdata(tm(b)))[0, 1])
                add("spearman ordering vs probe advantage, between targets (target means)", np.corrcoef(rankdata(tm(SD12[k])), rankdata(tm(adv)))[0, 1])
            add("n pairs", k.sum())
    return {k: float(np.mean(v)) for k, v in acc.items()}


rows, pairs = [], []
for gen in L.GENS:
    tb = pool_tables(gen)
    npair = np.isfinite(tb["P"]).sum(0) * 0 + np.minimum(np.isfinite(tb["P"]).sum(0), np.isfinite(tb["D_obs"]).sum(0))
    keep0 = (npair >= MINP) & ~np.eye(T, dtype=bool)
    core = np.isfinite(tb["D_obs"]).sum(0) >= COREP
    notq = np.ones((T, T), bool); notq[Q] = False
    notq2 = notq.copy(); notq2[:, Q] = False
    SCOPES = {"all pairs": np.ones((T, T), bool), "without quotation targets": notq, "without quotation on either side": notq2, "pairs present in 45+ pools": core}
    rng = np.random.default_rng(L.SEED)
    est = stats(tb, np.arange(NP), rng, 200, keep0)
    bs = [stats(tb, rng.integers(0, NP, NP), rng, 40, keep0) for _ in range(NBOOT)]
    for (scope, q), v in est.items():
        b = np.array([x[(scope, q)] for x in bs])
        rows.append(dict(split=SPLIT, generator=gen, scope=scope, quantity=q, est=v, lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5), p_le0=float((b <= 0).mean())))
    # descriptive pair table (all pools; signed means, for reading only)
    with np.errstate(all="ignore"):
        Pm = np.nanmean(tb["P"], 0); Pm = Pm - np.nanmean(np.where(keep0, Pm, np.nan), 1, keepdims=True); Dm = np.nanmean(tb["D_obs"], 0)
    for A in range(T):
        for B in range(T):
            if keep0[A, B]:
                pairs.append(dict(generator=gen, target=L.SHORT[L.TYPES[A]], companion=L.SHORT[L.TYPES[B]], n_pools=int(npair[A, B]),
                                  strength_pts=100 * Pm[A, B], ordering_pts=100 * Dm[A, B]))
    print(gen, "done", flush=True)
r = pd.DataFrame(rows)
# registered family (PRESPEC_strength_order): six one-sided tests per model, Holm within model
FAM = [("all pairs", "spearman strength vs ordering"), ("without quotation targets", "spearman strength vs ordering"),
       ("all pairs", "spearman ordering vs probe advantage on ordering"), ("without quotation targets", "spearman ordering vs probe advantage on ordering"),
       ("all pairs", "spearman strength vs ordering, within target"), ("without quotation targets", "spearman ordering vs probe advantage, within target")]
r["p_holm"] = np.nan
for g in L.GENS:
    m = (r.generator == g) & pd.Series([(a, b) in FAM for a, b in zip(r.scope, r.quantity)], index=r.index)
    assert m.sum() == 6
    p = np.maximum(r.loc[m, "p_le0"].values, 1.0 / NBOOT); o = np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))); h = np.empty(len(p)); h[o] = np.minimum(adj, 1)
    r.loc[m, "p_holm"] = h
r["replicates"] = np.where(r.p_holm.notna(), (r.est > 0) & (r.p_holm < 0.05), np.nan)
r.to_csv(L.TB / f"strength_order_{SPLIT}{SFX}.csv", index=False)
pd.DataFrame(pairs).to_csv(L.TB / f"strength_order_pairs_{SPLIT}{SFX}.csv", index=False)
r["v"] = r.est.round(2).astype(str) + " [" + r.lo.round(2).astype(str) + "," + r.hi.round(2).astype(str) + "]"
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 60)
print(r.pivot(index=["scope", "quantity"], columns="generator", values="v")[L.GENS].to_string())
