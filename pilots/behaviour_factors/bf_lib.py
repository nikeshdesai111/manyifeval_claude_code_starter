"""Shared engine for the behaviour-of-factors analyses (TRAIN only, exploratory). See bf_build.py.

A TARGET is a linear summary of violation rates (a slot profile, an arrangement residual, an append or swap shift),
computed identically for the two response halves and for each predictor's probabilities, per task (columns 0..2).
A DESCRIPTION is a set of prompt-only structural features. Its behavioural COMPONENT c is the out-of-fold (by pool)
least-squares fit of the task-averaged target on those features, i.e. what instruction-type-level knowledge from
other pools says the target should be. For each description, per model:
  var_c          noise-free variation of the target that the description accounts for (calibrated: (sum w z c)^2 / sum w c^2)
  b_P            how much of the component predictor P's own shifts reproduce (slope of z_P on calibrated c; 1 = all)
  comp_adv       [(1-b_text)^2 - (1-b_probe)^2] var_c : the probe's advantage ON this component. It is also what handing
                 the component to both predictors (as a residual augmentation with its optimal weight) would close.
Three-task correction (METHODOLOGY 2.9): general = averaged - 0.5 x dependent. Components come from other pools, so
they are task-general by construction. Weights: rows equal within a stratum, strata equal. Pool bootstrap, 2,000 draws.
"""
from pathlib import Path
import numpy as np, pandas as pd
from mife.k10paper import kdata
HERE = Path(__file__).resolve().parent
TB, FG, CACHE = HERE / "tables", HERE / "figures", HERE / "cache"
GENS = ["llama", "gemma2b", "gemma9b"]
PREDS = ["B2", "H2", "B2T", "H2T"]
VALS = ["ya", "yb"] + PREDS
BOOT, SEED = 2000, 20261205
SHORT = {"change_case:capital_word_frequency": "capital-word count", "change_case:english_capital": "all capitals",
         "change_case:english_lowercase": "all lowercase", "detectable_content:number_placeholders": "placeholders",
         "detectable_format:number_bullet_lists": "bullet list", "detectable_format:title": "title",
         "keywords:existence": "keywords present", "keywords:forbidden_words": "forbidden words",
         "keywords:frequency": "keyword count", "keywords:letter_frequency": "letter count",
         "length_constraints:number_paragraphs": "paragraphs", "length_constraints:number_sentences": "sentences",
         "length_constraints:number_words": "words", "punctuation:no_comma": "no comma", "startend:quotation": "quotation"}
TYPES = sorted(SHORT)
TIX = {t: i for i, t in enumerate(TYPES)}


def load(gen):
    d = pd.read_parquet(CACHE / f"wide_{gen}.parquet")
    fog = kdata.fold_of_group()
    d["fold"] = d.group_id.map(fog).astype(int)
    d["pool"] = pd.factorize(d.group_id, sort=True)[0]
    d["t"] = d.type_id.map(TIX)
    return d


def cols3(d, v):
    return d[[f"{v}{i}" for i in range(3)]].values.astype(float)


def demean(x, cell):
    n = cell.max() + 1
    cnt = np.bincount(cell, minlength=n)
    if x.ndim == 1:
        return x - (np.bincount(cell, weights=x, minlength=n) / cnt)[cell]
    out = np.empty_like(x, dtype=float)
    for j in range(x.shape[1]):
        out[:, j] = x[:, j] - (np.bincount(cell, weights=x[:, j], minlength=n) / cnt)[cell]
    return out


def oof_fit(X, Y, w, fold, grp, ridge=1e-3):
    """Out-of-fold weighted ridge of every column of Y (n,m) on X, separately within each value of grp."""
    import scipy.sparse as sp
    Y = Y if Y.ndim == 2 else Y[:, None]
    C = np.zeros(Y.shape)
    spm = sp.issparse(X)
    for g in np.unique(grp):
        ig = np.nonzero(grp == g)[0]
        Xg = X[ig]
        for f in range(5):
            tr, te = fold[ig] != f, fold[ig] == f
            if not te.any() or not tr.any():
                continue
            Xt, wt = Xg[tr], w[ig][tr]
            XtW = Xt.T.multiply(wt).tocsr() if spm else (Xt * wt[:, None]).T
            A = (XtW @ Xt).toarray() if spm else XtW @ Xt
            Bm = XtW @ Y[ig][tr]
            lam = ridge * (np.trace(A) / max(A.shape[0], 1) + 1e-12)
            C[ig[te]] = Xg[te] @ np.linalg.solve(A + lam * np.eye(A.shape[0]), Bm)
    return C


def weights(strat):
    u, inv, cnt = np.unique(strat, return_inverse=True, return_counts=True)
    return 1.0 / (cnt[inv] * len(u))


def analyse(gen, factor, target, Z, F, pool, w, fold, grp):
    """Z: dict name -> (n,3) arrays (ya, yb, four predictors), already transformed into the target.
    F: dict description -> feature matrix, transformed like the target. For each description the engine fits, out of
    fold by pool and within grp, (i) the task-averaged behaviour z and (ii) each predictor's task-averaged error
    z - z_P on the features. With c the out-of-fold fit and r what was fitted, the honest gain is
    sum w [r^2 - (r - c)^2]: for z it is the behaviour the description accounts for; for a predictor's error it is
    what that predictor would gain if handed the description (residual augmentation, coefficients from other pools).
    The probe's advantage ON the property = gain(text) - gain(probe) = the gap closed by handing it to both."""
    npool = pool.max() + 1
    S = lambda x: np.bincount(pool, weights=w * x, minlength=npool)
    A = {k: v.mean(1) for k, v in Z.items()}
    Dv = {k: v - v.mean(1, keepdims=True) for k, v in Z.items()}
    z = 0.4 * A["ya"] + 0.6 * A["yb"]
    cols = {"sig_avg": S(A["ya"] * A["yb"]), "sig_dep": S((Dv["ya"] * Dv["yb"]).mean(1))}
    for p in PREDS:
        cols[f"err_avg|{p}"] = S((A["ya"] - A[p]) * (A["yb"] - A[p]))
        cols[f"err_dep|{p}"] = S(((Dv["ya"] - Dv[p]) * (Dv["yb"] - Dv[p])).mean(1))
    R = np.c_[z, *[z - A[p] for p in PREDS]]
    for name, X in F.items():
        C = oof_fit(X, R, w, fold, grp)
        G = 2 * R * C - C * C
        cols[f"g|{name}|beh"] = S(G[:, 0])
        for j, p in enumerate(PREDS, 1):
            cols[f"g|{name}|{p}"] = S(G[:, j])
    M = pd.DataFrame(cols)
    cn = list(M.columns)

    def derive(v):
        m = dict(zip(cn, v))
        o = {}
        sg = m["sig_avg"] - 0.5 * m["sig_dep"]
        o["signal_general_x1e3"] = 1e3 * sg
        o["signal_specific_x1e3"] = 1e3 * 1.5 * m["sig_dep"]
        g = lambda p: m[f"err_avg|{p}"] - 0.5 * m[f"err_dep|{p}"]
        for a, b, tag in (("B2", "H2", "orig"), ("B2T", "H2T", "tbl")):
            o[f"adv_general_x1e3|{tag}"] = 1e3 * (g(a) - g(b))
            o[f"adv_specific_x1e3|{tag}"] = 1e3 * 1.5 * (m[f"err_dep|{a}"] - m[f"err_dep|{b}"])
        for p in PREDS:
            o[f"captured_general|{p}"] = 1 - g(p) / sg
        for name in F:
            vb = m[f"g|{name}|beh"]
            o[f"{name}||behaviour_x1e3"] = 1e3 * vb
            o[f"{name}||share_of_general_signal"] = vb / sg
            for p in PREDS:
                o[f"{name}||missed_x1e3|{p}"] = 1e3 * m[f"g|{name}|{p}"]
                o[f"{name}||missed_share|{p}"] = m[f"g|{name}|{p}"] / vb
            o[f"{name}||adv_on_property_x1e3|orig"] = 1e3 * (m[f"g|{name}|B2"] - m[f"g|{name}|H2"])
            o[f"{name}||adv_on_property_x1e3|tbl"] = 1e3 * (m[f"g|{name}|B2T"] - m[f"g|{name}|H2T"])
            o[f"{name}||share_of_general_adv|orig"] = o[f"{name}||adv_on_property_x1e3|orig"] / o["adv_general_x1e3|orig"]
            o[f"{name}||share_of_general_adv|tbl"] = o[f"{name}||adv_on_property_x1e3|tbl"] / o["adv_general_x1e3|tbl"]
        return o

    Mv = M.values
    est = derive(Mv.sum(0))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, npool, (BOOT, npool))
    bs = np.array([list(derive(Mv[i].sum(0)).values()) for i in idx])
    return pd.DataFrame({"generator": gen, "factor": factor, "target": target, "quantity": list(est), "est": list(est.values()),
                         "lo": np.nanpercentile(bs, 2.5, 0), "hi": np.nanpercentile(bs, 97.5, 0), "p_le0": (bs <= 0).mean(0)})


def boot_mean(per_pool, B=BOOT):
    """per_pool: DataFrame indexed by pool (rows) x quantities; NaN allowed. Mean over pools with percentile interval."""
    rng = np.random.default_rng(SEED)
    v = per_pool.values
    idx = rng.integers(0, len(v), (B, len(v)))
    bs = np.nanmean(v[idx], axis=1)
    return pd.DataFrame({"quantity": per_pool.columns, "est": np.nanmean(v, 0), "lo": np.nanpercentile(bs, 2.5, 0),
                         "hi": np.nanpercentile(bs, 97.5, 0), "n_pools": (~np.isnan(v)).sum(0)})
