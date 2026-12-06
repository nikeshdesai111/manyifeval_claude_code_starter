"""Fold-respecting estimators for the K10 strength-versus-ordering analysis (pure functions, no project imports, so they
are tested on synthetic tables in tests/test_bf_order_folds.py). Correction of 2026-12-06; see METHODOLOGY 2.18a.

Adapted from the difficulty dataset's `pilots/difficulty_ordered/order_stats.py` (worktree manyifeval_difficulty,
branch difficulty-dataset, uncommitted on 2026-12-06): identical halving, multiplicity-weighted bootstrap and per-fold
averaging for the quantities it shares (`eff`, `errT`, `errH`, `sens`, sensitivity thirds, the two correlations);
extended with the K10 scopes, strength thirds, the strength / advantage and between-target correlations, and the
absolute versus relative advantage quantities.

Why. bf_strength_order.py (frozen with PRESPEC_strength_order) splits the 50 TRAIN pools at random into four groups and
estimates a predictor's squared error on the type-level ordering effect as (obs_g3 - pred_g3) x (obs_g4 - pred_g4).
The cross-product is unbiased only if the prediction for one group is independent of the outcomes of the other group.
TRAIN predictions are out of fold by CV fold, not by group: the model that predicts a group-3 pool was fitted on the
other folds, which contain group-4 pools. A predictor that learns the type-level ordering table from those pools carries
their sampling noise, and the product is biased DOWNWARD (it can be negative). On held-out pools the predictions come
from fits on the 50 TRAIN pools only, so the four-group product is unbiased there.

Fix. Everything that involves a prediction is formed inside one CV fold f:
  eff_f    = obs_A x obs_B                     squared type-level ordering effect     (A, B: random halves of fold f)
  errT_f   = (obs_A - T_A) x (obs_B - T_B)     squared error of the text baseline (B2), likewise errH_f for the probe
  sens_f   = obs_C x obs_D                     ordering sensitivity from pools NOT in fold f (C, D: random halves)
  str_f    = P_C x P_D                         interaction strength from pools NOT in fold f (centred over companions)
The fold-f predictions come from a model that saw no pool of fold f, so errT_f and errH_f are unbiased for that model's
squared type-level error. sens_f and str_f use no pool of fold f. (The fold-f model was fitted on the pools behind sens_f;
that can only weaken a correlation between sens_f and the advantage; tested.) Correlations are taken across pairs inside
each fold and averaged over the five folds; shares are ratios of sums (fold means of third means).
"""
import warnings
import numpy as np
from scipy.stats import rankdata

THIRDS = ("weak", "middle", "strong")


def wmean(a, w):
    """Weighted mean over axis 0 ignoring NaN; a: (n, T, T), w: (n,). NaN where no weight."""
    m = np.isfinite(a)
    num = (np.where(m, a, 0.0) * w[:, None, None]).sum(0)
    den = (m * w[:, None, None]).sum(0)
    with np.errstate(all="ignore"):
        return num / den


def halves(idx, rng):
    p = rng.permutation(len(idx))
    h = len(idx) // 2
    return idx[p[:h]], idx[p[h:]]


def _centre(M, keep):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return M - np.nanmean(np.where(keep, M, np.nan), axis=1, keepdims=True)


def fold_tables(tb, fold, rng, nsplit, keep, weight=None):
    """tb: {"D_obs","D_B2","D_H2"[, "P"]} each (NP, T, T); fold: (NP,); keep: (T, T) eligible pairs (for centring P).
    weight: pool multiplicities (bootstrap) or None. A pool drawn several times enters ONE half with its multiplicity
    as weight, so no pool is ever on both sides of a product. Returns {fold: {name: (T, T)}} averaged over nsplit."""
    NP = len(fold)
    w = np.ones(NP) if weight is None else np.asarray(weight, float)
    hasP = "P" in tb
    out = {}
    for f in np.unique(fold):
        inn = np.nonzero((fold == f) & (w > 0))[0]
        oth = np.nonzero((fold != f) & (w > 0))[0]
        if len(inn) < 2 or len(oth) < 2:
            continue
        acc = {k: [] for k in ("eff", "errT", "errH", "sens") + (("str",) if hasP else ())}
        for _ in range(nsplit):
            A, B = halves(inn, rng)
            C, D = halves(oth, rng)
            g = lambda nm, ix: wmean(tb[nm][ix], w[ix])
            oA, oB = g("D_obs", A), g("D_obs", B)
            acc["eff"].append(oA * oB)
            acc["errT"].append((oA - g("D_B2", A)) * (oB - g("D_B2", B)))
            acc["errH"].append((oA - g("D_H2", A)) * (oB - g("D_H2", B)))
            acc["sens"].append(g("D_obs", C) * g("D_obs", D))
            if hasP:
                acc["str"].append(_centre(g("P", C), keep) * _centre(g("P", D), keep))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[int(f)] = {k: np.nanmean(np.array(v), axis=0) for k, v in acc.items()}
    return out


def _rk_within(v, tg):
    """Ranks inside each target, concatenated target by target (both vectors of a correlation use the same order)."""
    return np.concatenate([rankdata(v[tg == t]) / (tg == t).sum() for t in np.unique(tg)])


def _corr(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def summarise(ft, keep, min_pairs=12):
    """Statistics from fold_tables output for one scope. keep: (T, T) bool, eligible directed pairs (target, companion)."""
    res = {}
    cors = {}
    S = {(by, t): np.zeros(3) for by in ("sens", "str") for t in THIRDS + ("all",)}   # sums of eff, errT, errH
    n = 0
    hasP = all("str" in d for d in ft.values()) and len(ft) > 0
    for d in ft.values():
        k = keep & np.isfinite(d["eff"]) & np.isfinite(d["errT"]) & np.isfinite(d["errH"]) & np.isfinite(d["sens"])
        if hasP:
            k &= np.isfinite(d["str"])
        if k.sum() < min_pairs:
            continue
        s, adv = d["sens"][k], (d["errT"] - d["errH"])[k]
        tg = np.nonzero(k)[0]
        add = lambda q, v: cors.setdefault(q, []).append(v)
        add("spearman ordering vs probe advantage on ordering", _corr(s, adv))
        add("spearman ordering vs probe advantage, within target", np.corrcoef(_rk_within(s, tg), _rk_within(adv, tg))[0, 1])
        if len(np.unique(tg)) >= 5:
            tm = lambda v: np.array([v[tg == t].mean() for t in np.unique(tg)])
            add("spearman ordering vs probe advantage, between targets (target means)", _corr(tm(s), tm(adv)))
        if hasP:
            add("spearman strength vs probe advantage on ordering", _corr(d["str"][k], adv))
        v = np.c_[d["eff"][k], d["errT"][k], d["errH"][k]]
        for by, x in (("sens", s),) + ((("str", d["str"][k]),) if hasP else ()):
            ter = np.digitize(rankdata(x) / len(x), [1 / 3, 2 / 3 + 1e-9])
            for i, nm in enumerate(THIRDS):
                S[(by, nm)] += v[ter == i].sum(0) / max((ter == i).sum(), 1)
            S[(by, "all")] += v.mean(0)
        n += 1
    for q, v in cors.items():
        res[q] = float(np.mean(v))
    for (by, nm), v in S.items():
        if by == "str" and not hasP:
            continue
        if by == "str" and nm == "all":
            continue                                    # identical to the sensitivity "all" row
        lab = "all pairs" if nm == "all" else f"{nm} third of {'ordering sensitivity' if by == 'sens' else 'strength'}"
        e, t, h = v / max(n, 1)
        res[f"{lab}: ordering effect, mean square x1e4"] = 1e4 * e
        res[f"{lab}: text error on ordering, mean square x1e4"] = 1e4 * t
        res[f"{lab}: probe error on ordering, mean square x1e4"] = 1e4 * h
        res[f"{lab}: probe advantage on ordering x1e4"] = 1e4 * (t - h)
        res[f"{lab}: share of the ordering effect captured by text"] = 1 - t / e if e > 0 else np.nan
        res[f"{lab}: share of the ordering effect captured by probe"] = 1 - h / e if e > 0 else np.nan
        res[f"{lab}: probe advantage as a share of the ordering effect"] = (t - h) / e if e > 0 else np.nan
    for by, nmby in (("sens", "ordering sensitivity"),) + ((("str", "strength"),) if hasP else ()):
        a = lambda nm: res.get(f"{nm} third of {nmby}: probe advantage on ordering x1e4", np.nan)
        r = lambda nm: res.get(f"{nm} third of {nmby}: probe advantage as a share of the ordering effect", np.nan)
        res[f"thirds of {nmby}: absolute advantage, strong minus weak x1e4"] = a("strong") - a("weak")
        res[f"thirds of {nmby}: relative advantage (share of effect), strong minus weak"] = r("strong") - r("weak")
        res[f"thirds of {nmby}: relative advantage (share of effect), strong minus middle"] = r("strong") - r("middle")
    res["n pairs (fold mean)"] = float(np.mean([(keep & np.isfinite(d["eff"])).sum() for d in ft.values()])) if ft else np.nan
    return res


def run(tb, fold, scopes, seed=20261206, nsplit=100, nboot=300, nsplit_boot=20, keep_boot=False):
    """scopes: {name: (T, T) bool}. Point estimates and pool-bootstrap percentile intervals; also the bootstrap mean and
    median so the shift of the bootstrap distribution against the point estimate is visible (METHODOLOGY 2.18a)."""
    rng = np.random.default_rng(seed)
    allkeep = np.logical_or.reduce(list(scopes.values()))
    est_ft = fold_tables(tb, fold, rng, nsplit, allkeep)
    est = {sc: summarise(est_ft, km) for sc, km in scopes.items()}
    NP = len(fold)
    bs = {sc: [] for sc in scopes}
    for _ in range(nboot):
        w = np.bincount(rng.integers(0, NP, NP), minlength=NP).astype(float)
        ft = fold_tables(tb, fold, rng, nsplit_boot, allkeep, weight=w)
        for sc, km in scopes.items():
            bs[sc].append(summarise(ft, km))
    rows = []
    for sc in scopes:
        for q, v in est[sc].items():
            b = np.array([x.get(q, np.nan) for x in bs[sc]], float)
            bf = b[np.isfinite(b)]
            rows.append({"scope": sc, "quantity": q, "est": v,
                         "lo": np.nanpercentile(b, 2.5) if len(bf) else np.nan, "hi": np.nanpercentile(b, 97.5) if len(bf) else np.nan,
                         "boot_mean": float(bf.mean()) if len(bf) else np.nan, "boot_median": float(np.median(bf)) if len(bf) else np.nan,
                         "p_le0": float(np.mean(bf <= 0)) if len(bf) else np.nan})
    return (rows, bs) if keep_boot else rows
