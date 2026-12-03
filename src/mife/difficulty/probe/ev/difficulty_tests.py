"""Difficulty family tests D1-D7 (draft difficulty TEST prespec, section 7; Holm families of section 5).

Draft spec: results/k10_paper/prespec/DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md (main checkout; not frozen). This
module implements section 7 as written. TRAIN by default (20 pools, grouped-CV out-of-fold predictions); TEST only
through kdata.check_test (frozen prespec + owner "go").

  D1  rule level, within type: beta_hard in y_gr = a_type + g_pool + b_med[med] + b_hard[hard]; y = (pool, rule)
      violation rate, equal weight over k, then configuration, then step level                       family M
  D2  matched step shift s20 - s02 (same pool, configuration, target), pool -> k -> (configuration, target)
      (the `s20-s02` / `all` row of levels_step_matched.csv)                                              family M
  D3  beta_hard in D_cr = a_type + d_(pool,config) + b_med + b_hard on the matched s20 - s02 shifts; weights pool ->
      k -> configuration -> rule                                                                          family M
  D4  NLL(B2+D) - NLL(H2c), Evaluation 1, equal per k then pool; stacking = one logistic model over all rule types
      (intercept + slope on logit(pred) [+ 8 design terms]), out of fold (owner 2026-12-03, V2 of
      DRAFT_STACKING_CHANGE_2026-12-03.md; the spec's per-type stacking was worse than no stacking)       family E
  D5a/b  noise-free error removed by H2 vs B2 on the shared / rule-specific part of the matched s20 - s02 shift,
      k = 3..10; noise S_c/J^2 and (1 - 2/J) V + S_c/J^2                                                  family E
  D6  overlap share 1 - [NLL(B2+D) - NLL(H2+D)] / [NLL(B2c) - NLL(H2c)]; undefined (p = 1) if the denominator <= 0
      secondary (owner 2026-12-03: on TRAIN the design adds no out-of-fold information to B2 or H2)  not in a family
  D7  beta_hard (D1 fit) on y = (pool, rule) mean per-response NLL(B2) - NLL(H2); non-directional         family E

Inference: delete-one-pool jackknife SE (every estimate, including the fixed-effects fits, recomputed without the
pool), t on G - 1 df, two-sided p, Holm within family across tests x models, direction check for directional tests;
paired pool bootstrap (B = 10,000, seed 20261203, percentile 95%) beside it. W1 (awkwardness) is not here: it needs
the rule-free responses and the reliability gate (section 9).

Run:  PYTHONPATH=src python -m mife.difficulty.probe.ev.difficulty_tests      -> results/difficulty/probe/tables/dtest_*
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

from .stats import B, SEED

LEVELS = ("easy", "medium", "hard")
STEP_LO, STEP_HI = "s02", "s20"
PP = 100.0
EPS = 1e-6
DIRECTIONAL = {"D1": True, "D2": True, "D3": True, "D4": True, "D5a": True, "D5b": True, "D6": True, "D7": False}
FAMILY = {"D1": "M", "D2": "M", "D3": "M", "D4": "E", "D5a": "E", "D5b": "E", "D6": "secondary", "D7": "E"}
HOLM_FAMILIES = ("M", "E")
MIN_TYPES_VARYING = 8


# ============================================================================================ resampling weights
class Resampler:
    """Per-pool weight vectors: point (1, G), delete-one-pool (G, G), bootstrap (B, G); identical draws everywhere."""

    def __init__(self, groups, b: int = B, seed: int = SEED):
        self.groups = sorted(groups)
        G = self.G = len(self.groups)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, G, size=(b, G))
        self.boot = np.zeros((b, G))
        np.add.at(self.boot, (np.repeat(np.arange(b), G), idx.ravel()), 1.0)
        self.point = np.ones((1, G))
        self.loo = 1.0 - np.eye(G)

    def gi(self, s: pd.Series) -> np.ndarray:
        m = {g: i for i, g in enumerate(self.groups)}
        out = s.map(m)
        assert out.notna().all(), "row from a pool outside the resampler"
        return out.to_numpy(int)


def infer(point: float, loo: np.ndarray, boot: np.ndarray, directional: bool, defined: bool = True) -> dict:
    """Jackknife-t (G - 1 df, two-sided p) and bootstrap percentile interval for one statistic."""
    G = len(loo)
    if not defined or not np.isfinite(point):
        return {"est": point, "se": np.nan, "t": np.nan, "df": G - 1, "lo": np.nan, "hi": np.nan, "p": 1.0,
                "boot_lo": np.nan, "boot_hi": np.nan, "defined": False, "direction_ok": False}
    L = loo[np.isfinite(loo)]
    se = float(np.sqrt((len(L) - 1) / len(L) * ((L - L.mean()) ** 2).sum()))
    df = G - 1
    t = point / se if se > 0 else np.inf * np.sign(point)
    tq = sps.t.ppf(0.975, df)
    b = boot[np.isfinite(boot)]
    return {"est": float(point), "se": se, "t": float(t), "df": df, "lo": point - tq * se, "hi": point + tq * se,
            "p": float(2 * sps.t.sf(abs(t), df)), "boot_lo": float(np.quantile(b, 0.025)) if len(b) else np.nan,
            "boot_hi": float(np.quantile(b, 0.975)) if len(b) else np.nan, "n_boot_valid": int(len(b)),
            "defined": True, "direction_ok": bool(point > 0) if directional else True}


def run_stat(fn, R: Resampler, directional: bool, defined_fn=None) -> dict:
    """fn: (W: (r, G) pool weights) -> (r,) values."""
    pt, lo, bt = fn(R.point)[0], fn(R.loo), fn(R.boot)
    defined = True if defined_fn is None else defined_fn(pt)
    return infer(float(pt), lo, bt, directional, defined)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


# ============================================================================================ data
def load(gen: str, split: str | None = None) -> pd.DataFrame:
    """Objective 1 (prompt, rule) rows: labels (v of n), design (pool, configuration, k, step level, type, level) and
    the B2 / H2 predictions (TRAIN: out of fold, each from a fold that excludes the row's pool)."""
    from .. import kdata
    from .paths import SPLIT
    split = split or SPLIT
    L = kdata.labels_prompt_rule(gen, split)[["prompt_id", "position", "rule_id", "type_id", "level", "v", "n"]]
    P = kdata.prompts(split)[["prompt_id", "group_id", "config_id", "k", "task_level"]]
    d = L.merge(P, on="prompt_id", how="left", validate="many_to_one")
    from .common import OOF_DIR
    fog = kdata.fold_of_group() if split == "train" else None
    for p in ("B2", "H2"):
        cols = ["prompt_id", "position", "rule_id", "selected"] + (["fold"] if split == "train" else [])
        x = pd.read_parquet(OOF_DIR / gen / "obj1" / f"{p}.parquet", columns=cols).rename(columns={"selected": p})
        d = d.merge(x, on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")
        if split == "train":
            assert (d.fold.values == d.group_id.map(fog).values).all(), f"{p}: OOF fold does not exclude the pool"
            d = d.drop(columns="fold")
    assert d[["B2", "H2", "v", "n"]].notna().all().all()
    assert ((d.B2 > 0) & (d.B2 < 1) & (d.H2 > 0) & (d.H2 < 1)).all(), "predictions must be probabilities"
    assert set(d.level) <= set(LEVELS)
    if split == "train":
        assert not (set(d.group_id) & kdata.test_groups())
        d["fold"] = d.group_id.map(fog)
    d["p_obs"] = d.v / d.n
    return d


# ============================================================================================ fixed-effects fits
def _design(lv: pd.Series, types: pd.Series, type_levels: list, coding: str) -> np.ndarray:
    """Columns: level terms (dummies med, hard; or linear 0/1/2) then type dummies (first type dropped)."""
    if coding == "dummies":
        L = np.c_[(lv == "medium").to_numpy(float), (lv == "hard").to_numpy(float)]
    else:
        L = lv.map({"easy": 0.0, "medium": 1.0, "hard": 2.0}).to_numpy(float)[:, None]
    T = (types.to_numpy()[:, None] == np.array(type_levels[1:])[None, :]).astype(float)
    return np.c_[L, T]


def fe_suffstats(df: pd.DataFrame, y: str, absorb: list, coding: str, R: Resampler, w: str | None = None):
    """Per-pool X'WX, X'Wy after removing the `absorb` fixed effect by (weighted) within-group demeaning.
    The absorbed groups are nested in pools, so per-pool sums are exact for every pool reweighting."""
    types = sorted(df.type_id.unique())
    X = _design(df.level, df.type_id, types, coding)
    yy = df[y].to_numpy(float)
    ww = np.ones(len(df)) if w is None else df[w].to_numpy(float)
    key = pd.factorize(pd.MultiIndex.from_frame(df[absorb]) if len(absorb) > 1 else df[absorb[0]])[0]
    sw = np.bincount(key, weights=ww)
    Xd = X - (np.stack([np.bincount(key, weights=ww * X[:, j]) for j in range(X.shape[1])], 1) / sw[:, None])[key]
    yd = yy - (np.bincount(key, weights=ww * yy) / sw)[key]
    gi = R.gi(df.group_id)
    p = X.shape[1]
    A = np.zeros((R.G, p, p))
    b = np.zeros((R.G, p))
    for g in range(R.G):
        m = gi == g
        Xw = Xd[m] * ww[m, None]
        A[g] = Xw.T @ Xd[m]
        b[g] = Xw.T @ yd[m]
    return A, b


def fe_beta(A, b, W: np.ndarray, col: int) -> np.ndarray:
    AA = np.einsum("rg,gij->rij", W, A)
    bb = W @ b
    beta = np.einsum("rij,rj->ri", np.linalg.pinv(AA, hermitian=True), bb)
    return beta[:, col]


def types_varying(df: pd.DataFrame, R: Resampler) -> int:
    """Minimum over delete-one-pool replicates (and the full sample) of the number of types seen at >= 2 levels."""
    tl = df[["group_id", "type_id", "level"]].drop_duplicates()
    out = [tl.groupby("type_id")["level"].nunique().gt(1).sum()]
    for g in R.groups:
        out.append(tl[tl.group_id != g].groupby("type_id")["level"].nunique().gt(1).sum())
    return int(min(out))


def fe_test(df, y, absorb, R, directional, w=None, name=""):
    """beta_hard (main), beta_med and the linear trend, each with jackknife-t and bootstrap."""
    A, b = fe_suffstats(df, y, absorb, "dummies", R, w)
    A1, b1 = fe_suffstats(df, y, absorb, "linear", R, w)
    res = {"beta_hard": run_stat(lambda W: fe_beta(A, b, W, 1), R, directional),
           "beta_med": run_stat(lambda W: fe_beta(A, b, W, 0), R, directional),
           "trend": run_stat(lambda W: fe_beta(A1, b1, W, 0), R, directional)}
    return res


def pool_level_contrast(rule_tab: pd.DataFrame, y: str, R: Resampler, directional: bool) -> dict:
    """Unadjusted: per pool, mean y of its hard rules minus mean y of its easy rules; equal weight per pool."""
    t = rule_tab.groupby(["group_id", "level"])[y].mean().unstack("level")
    x = (t["hard"] - t["easy"]).reindex(R.groups).to_numpy(float)
    return run_stat(lambda W: (W @ x) / W.sum(1), R, directional)


# ============================================================================================ D1, D7: (pool, rule) tables
def rule_table(d: pd.DataFrame, value: str) -> pd.DataFrame:
    """One row per (pool, rule): equal weight over k, then configuration, then step level."""
    x = d.groupby(["group_id", "rule_id", "type_id", "level", "k", "config_id", "task_level"], observed=True)[value].mean()
    x = x.groupby(level=list(range(6)), observed=True).mean()     # step levels within configuration
    x = x.groupby(level=list(range(5)), observed=True).mean()     # configurations within k
    x = x.groupby(level=list(range(4)), observed=True).mean()     # k
    return x.reset_index()


def d1_d7(d: pd.DataFrame, R: Resampler) -> dict:
    out = {}
    nr = d.groupby("group_id").rule_id.nunique()
    assert nr.eq(10).all(), "every pool has 10 rules"
    p = np.clip(d.B2.to_numpy(), EPS, 1 - EPS), np.clip(d.H2.to_numpy(), EPS, 1 - EPS)
    v, n = d.v.to_numpy(float), d.n.to_numpy(float)
    nll = [-(v * np.log(q) + (n - v) * np.log1p(-q)) / n for q in p]
    d = d.assign(viol_pp=PP * d.p_obs, nllred=nll[0] - nll[1])
    for test, value, directional in (("D1", "viol_pp", True), ("D7", "nllred", False)):
        rt = rule_table(d, value)
        assert len(rt) == 10 * R.G
        res = fe_test(rt, value, ["group_id"], R, directional)
        rt1 = rule_table(d[d.k == 1], value)
        res["k1_beta_hard"] = fe_test(rt1, value, ["group_id"], R, directional)["beta_hard"]
        res["unadjusted_hard_minus_easy"] = pool_level_contrast(rt, value, R, directional)
        res["_min_types_varying"] = types_varying(rt, R)
        res["_unit"] = "pts" if test == "D1" else "nats per response x1"
        out[test] = res
    return out


# ============================================================================================ step pairs (D2, D3, D5)
def step_pairs(d: pd.DataFrame) -> pd.DataFrame:
    """Matched (pool, configuration, target) cells with both step levels s02 and s20; observed and predicted shifts,
    and each side's binomial noise v = p(1 - p)/(n - 1)."""
    keys = ["group_id", "config_id", "rule_id"]
    a = d[d.task_level == STEP_LO].set_index(keys)
    b = d[d.task_level == STEP_HI].set_index(keys)
    n_cfg = d.groupby(["group_id", "config_id"]).task_level.nunique()
    assert n_cfg.eq(3).all(), "every configuration must appear at all three step levels"
    assert len(a) == len(b) and a.index.sort_values().equals(b.index.sort_values()), "unmatched step cells"
    b = b.reindex(a.index)
    t = pd.DataFrame(index=a.index)
    t["k"], t["type_id"], t["level"] = a.k, a.type_id, a.level
    assert (b.k.values == a.k.values).all() and (b.position.values == a.position.values).all(), "configuration differs"
    t["dobs"] = b.p_obs - a.p_obs
    for p in ("B2", "H2"):
        t[f"d_{p}"] = b[p] - a[p]
    va = a.p_obs * (1 - a.p_obs) / (a.n - 1)
    vb = b.p_obs * (1 - b.p_obs) / (b.n - 1)
    t["V"] = va + vb
    return t.reset_index()


def hier_weights(df: pd.DataFrame, levels: list, stratum: str | None = "k") -> np.ndarray:
    """Equal weight per stratum (k), then pool, then each level, then row (the K10 Evaluation 2 hierarchy).
    stratum=None: equal per pool, then levels."""
    if stratum is None:
        w = pd.Series(1.0 / df.group_id.nunique(), index=df.index)
        keys = ["group_id"]
    else:
        w = 1.0 / df[stratum].nunique() / df.groupby(stratum).group_id.transform("nunique")
        keys = [stratum, "group_id"]
    for lv in levels:
        w = w / df.groupby(keys)[lv].transform("nunique")
        keys = keys + [lv]
    w = w / df.groupby(keys)[keys[-1]].transform("size")
    return w.to_numpy()


def d2(t: pd.DataFrame, R: Resampler) -> dict:
    """pool -> k -> (configuration, target); identical to levels.py `_step_matched` (s20-s02, all)."""
    w = hier_weights(t, ["k", "config_id", "rule_id"], stratum=None)
    gi = R.gi(t.group_id)
    num = np.bincount(gi, weights=w * PP * t.dobs.to_numpy(), minlength=R.G)
    den = np.bincount(gi, weights=w, minlength=R.G)
    res = {"s20_minus_s02": run_stat(lambda W: (W @ num) / (W @ den), R, True)}
    for lv in LEVELS:
        m = t.level.eq(lv).to_numpy()
        tt = t[m]
        ww = hier_weights(tt, ["k", "config_id", "rule_id"], stratum=None)
        g2 = R.gi(tt.group_id)
        nu = np.bincount(g2, weights=ww * PP * tt.dobs.to_numpy(), minlength=R.G)
        de = np.bincount(g2, weights=ww, minlength=R.G)
        res[f"s20_minus_s02_{lv}_rules"] = run_stat(lambda W, nu=nu, de=de: (W @ nu) / (W @ de), R, True)
    return res


def d3(t: pd.DataFrame, R: Resampler) -> dict:
    """beta_hard with type and (pool, configuration) fixed effects; weights pool -> k -> configuration -> rule."""
    t = t.assign(dpp=PP * t.dobs, w=hier_weights(t, ["k", "config_id", "rule_id"], stratum=None))
    res = fe_test(t, "dpp", ["group_id", "config_id"], R, True, w="w")
    res["_min_types_varying"] = types_varying(t, R)
    # unadjusted S3-style: per pool, (hard targets' mean shift) - (easy targets' mean shift), pool -> k -> cell
    per = {}
    for lv in ("easy", "hard"):
        tt = t[t.level == lv]
        ww = hier_weights(tt, ["k", "config_id", "rule_id"], stratum=None)
        g2 = R.gi(tt.group_id)
        per[lv] = (np.bincount(g2, weights=ww * tt.dpp.to_numpy(), minlength=R.G),
                   np.bincount(g2, weights=ww, minlength=R.G))
    x = per["hard"][0] / per["hard"][1] - per["easy"][0] / per["easy"][1]
    res["unadjusted_S3"] = run_stat(lambda W: (W @ x) / W.sum(1), R, True)
    return res


def d5_parts(t: pd.DataFrame) -> dict:
    """Raw shift, shared part and rule-specific part of the matched s20 - s02 shifts, k = 3..10, with exact noise."""
    t = t[t.k >= 3].copy()
    gk = ["group_id", "config_id"]
    J = t.groupby(gk).rule_id.transform("size").to_numpy(float)
    assert (J == t.k.to_numpy()).all(), "J must equal k (one cell per rule of the configuration)"
    out = {}
    raw = t[["group_id", "config_id", "rule_id", "k"]].copy()
    raw["y"], raw["x_B2"], raw["x_H2"], raw["V"] = t.dobs, t.d_B2, t.d_H2, t.V
    raw["w"] = hier_weights(raw, ["config_id", "rule_id"])
    out["raw"] = raw
    S = t.groupby(gk).V.transform("sum").to_numpy()
    rs = t[["group_id", "config_id", "rule_id", "k"]].copy()
    for c, s in (("y", "dobs"), ("x_B2", "d_B2"), ("x_H2", "d_H2")):
        rs[c] = t[s] - t.groupby(gk)[s].transform("mean")
    rs["V"] = (1 - 2 / J) * t.V.to_numpy() + S / J ** 2
    rs["w"] = hier_weights(rs, ["config_id", "rule_id"])
    out["rule_specific"] = rs
    sh = t.groupby(gk).agg(k=("k", "first"), y=("dobs", "mean"), x_B2=("d_B2", "mean"), x_H2=("d_H2", "mean"),
                           S=("V", "sum"), J=("rule_id", "size")).reset_index()
    sh["V"] = sh.S / sh.J ** 2
    sh["w"] = hier_weights(sh, ["config_id"])
    out["shared"] = sh
    return out


def errcut_sums(D: pd.DataFrame, R: Resampler) -> np.ndarray:
    """Per-pool weighted sums: [w (eB - eH), w eB, w V, w]."""
    eB, eH = (D.x_B2 - D.y) ** 2, (D.x_H2 - D.y) ** 2
    gi = R.gi(D.group_id)
    cols = [D.w * (eB - eH), D.w * eB, D.w * D.V, D.w]
    return np.stack([np.bincount(gi, weights=c.to_numpy(), minlength=R.G) for c in cols], 1)


def d5(t: pd.DataFrame, R: Resampler) -> dict:
    res = {}
    for name, D in d5_parts(t).items():
        S = errcut_sums(D, R)

        def nc(W, S=S):
            T = W @ S
            return 100 * T[:, 0] / (T[:, 1] - T[:, 2])

        def raw_pct(W, S=S):
            T = W @ S
            return 100 * T[:, 0] / T[:, 1]

        def dmse(W, S=S):
            T = W @ S
            return 1e3 * T[:, 0] / T[:, 3]

        res[name] = {"noise_free_pct": run_stat(nc, R, True), "raw_pct": run_stat(raw_pct, R, True),
                     "dmse_x1e3": run_stat(dmse, R, True),
                     "_noise_share_of_B2_mse": float(S[:, 2].sum() / S[:, 1].sum()), "_rows": int(len(D))}
    return res


# ============================================================================================ stacking (D4, D6)
def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def logistic_fit(X, v, n, ridge: float = 1e-6, iters: int = 100, tol: float = 1e-10) -> tuple[np.ndarray, bool]:
    """Binomial logistic regression (v successes of n) by Newton; a tiny ridge keeps absent cells at 0."""
    beta = np.zeros(X.shape[1])
    pen = ridge * np.ones(X.shape[1])
    pen[0] = 0.0
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        g = X.T @ (v - n * mu) - pen * beta
        H = (X * (n * mu * (1 - mu))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            return beta, True
    return beta, False


def stack_design(d: pd.DataFrame, pred: str, with_d: bool) -> np.ndarray:
    cols = [np.ones(len(d)), _logit(d[pred].to_numpy())]
    if with_d:
        s12, s20 = d.task_level.eq("s12").to_numpy(float), d.task_level.eq("s20").to_numpy(float)
        med, hard = d.level.eq("medium").to_numpy(float), d.level.eq("hard").to_numpy(float)
        cols += [s12, s20, med, hard, s12 * med, s12 * hard, s20 * med, s20 * hard]
    return np.stack(cols, 1)


def stack_oof(d: pd.DataFrame, pred: str, with_d: bool, per_type: bool = False) -> tuple[np.ndarray, dict]:
    """Out of fold over the 5 TRAIN folds: fit on the other folds, predict the held-out fold. Default (V2, owner
    2026-12-03): one model over all rule types. per_type=True is the original specification (V0), kept for the record."""
    out = np.full(len(d), np.nan)
    nonconv = 0
    fits = 0
    groups = d.groupby("type_id").indices.items() if per_type else [("all", np.arange(len(d)))]
    for ty, idx in groups:
        sub = d.iloc[idx]
        X = stack_design(sub, pred, with_d)
        v, n = sub.v.to_numpy(float), sub.n.to_numpy(float)
        f = sub.fold.to_numpy()
        for k in np.unique(f):
            tr, te = f != k, f == k
            beta, ok = logistic_fit(X[tr], v[tr], n[tr])
            fits += 1
            nonconv += (not ok)
            out[idx[te]] = 1 / (1 + np.exp(-np.clip(X[te] @ beta, -30, 30)))
    assert np.isfinite(out).all()
    return out, {"fits": fits, "not_converged": nonconv}


def nll_pool_k(d: pd.DataFrame, p: np.ndarray, R: Resampler) -> np.ndarray:
    """Per-pool NLL averaged with equal weight over k (all pools have every k): (G,) values."""
    p = np.clip(p, EPS, 1 - EPS)
    v, n = d.v.to_numpy(float), d.n.to_numpy(float)
    l = -(v * np.log(p) + (n - v) * np.log1p(-p))
    tab = pd.DataFrame({"g": d.group_id.values, "k": d.k.values, "l": l, "n": n}).groupby(["g", "k"]).sum()
    per = (tab.l / tab.n).unstack("k")
    assert per.notna().all().all(), "a pool lacks some k"
    return per.mean(axis=1).reindex(R.groups).to_numpy(float)


def nll_pooled(d: pd.DataFrame, p: np.ndarray, R: Resampler) -> np.ndarray:
    """Per-pool response-pooled sums (Evaluation 1 convention): returns (G, 2) [sum nll, sum n]."""
    p = np.clip(p, EPS, 1 - EPS)
    v, n = d.v.to_numpy(float), d.n.to_numpy(float)
    l = -(v * np.log(p) + (n - v) * np.log1p(-p))
    gi = R.gi(d.group_id)
    return np.c_[np.bincount(gi, weights=l, minlength=R.G), np.bincount(gi, weights=n, minlength=R.G)]


def d4_d6(d: pd.DataFrame, R: Resampler) -> tuple[dict, dict]:
    preds, diag = {}, {}
    for name, (base, wd) in {"B2c": ("B2", False), "H2c": ("H2", False), "B2+D": ("B2", True), "H2+D": ("H2", True)}.items():
        preds[name], diag[name] = stack_oof(d, base, wd)
    preds["B2"], preds["H2"] = d.B2.to_numpy(), d.H2.to_numpy()
    L = {k: nll_pool_k(d, v, R) for k, v in preds.items()}
    mean = lambda x: (lambda W: (W @ x) / W.sum(1))
    d4 = {"B2+D_minus_H2c": run_stat(mean(L["B2+D"] - L["H2c"]), R, True),
          "B2+D_minus_H2+D": run_stat(mean(L["B2+D"] - L["H2+D"]), R, True),
          "B2c_minus_H2c": run_stat(mean(L["B2c"] - L["H2c"]), R, True),
          "B2_minus_H2_raw": run_stat(mean(L["B2"] - L["H2"]), R, True),
          # does the design add information? (> 0: adding the design lowers out-of-fold NLL)
          "B2c_minus_B2+D": run_stat(mean(L["B2c"] - L["B2+D"]), R, True),
          "H2c_minus_H2+D": run_stat(mean(L["H2c"] - L["H2+D"]), R, True),
          "B2_minus_B2c": run_stat(mean(L["B2"] - L["B2c"]), R, True),
          "H2_minus_H2c": run_stat(mean(L["H2"] - L["H2c"]), R, True)}
    # response-pooled version (Evaluation 1 / P12 convention), reported beside
    PS = {k: nll_pooled(d, v, R) for k, v in preds.items()}
    pooled = lambda a, b: (lambda W: (W @ PS[a][:, 0]) / (W @ PS[a][:, 1]) - (W @ PS[b][:, 0]) / (W @ PS[b][:, 1]))
    d4["B2+D_minus_H2c_response_pooled"] = run_stat(pooled("B2+D", "H2c"), R, True)
    d4["_nll_point"] = {k: float(v.mean()) for k, v in L.items()}
    d4["_stacking"] = diag

    def share(W):
        num = W @ (L["B2+D"] - L["H2+D"])
        den = W @ (L["B2c"] - L["H2c"])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, 1 - num / den, np.nan)

    den_pt = float((L["B2c"] - L["H2c"]).mean())
    d6 = {"overlap_share": run_stat(share, R, True, defined_fn=lambda _: den_pt > 0),
          "_denominator_B2c_minus_H2c": den_pt, "_numerator_B2+D_minus_H2+D": float((L["B2+D"] - L["H2+D"]).mean())}
    return d4, d6


# ============================================================================================ verdict
def verdict_rows(gen: str, R: dict) -> list[dict]:
    main = {"D1": R["D1"]["beta_hard"], "D2": R["D2"]["s20_minus_s02"], "D3": R["D3"]["beta_hard"],
            "D4": R["D4"]["B2+D_minus_H2c"], "D5a": R["D5"]["shared"]["noise_free_pct"],
            "D5b": R["D5"]["rule_specific"]["noise_free_pct"], "D6": R["D6"]["overlap_share"], "D7": R["D7"]["beta_hard"]}
    unit = {"D1": "pts", "D2": "pts", "D3": "pts", "D4": "nats", "D5a": "% noise-free error", "D5b": "% noise-free error",
            "D6": "share", "D7": "nats"}
    return [{"generator": gen, "test": k, "family": FAMILY[k], "directional": DIRECTIONAL[k], "unit": unit[k], **v}
            for k, v in main.items()]


def finish_verdict(rows: list[dict], G: int, n_test_pools: int = 12) -> pd.DataFrame:
    V = pd.DataFrame(rows)
    V["p_holm"] = np.nan
    for fam, idx in V.groupby("family").groups.items():
        if fam in HOLM_FAMILIES:
            V.loc[idx, "p_holm"] = holm(V.loc[idx, "p"].to_numpy())
    V["passes"] = (V.p_holm < 0.05) & V.direction_ok & V.defined   # secondary (D6): never "passes"; pointwise only
    V["passes_unadjusted"] = (V.p < 0.05) & V.direction_ok & V.defined
    # gating (section 5): D3, D4, D6, D7 need D1; D3, D5a, D5b need D2. Gated tests stay in their family.
    g1 = V[V.test == "D1"].set_index("generator").passes
    g2 = V[V.test == "D2"].set_index("generator").passes
    need1, need2 = {"D3", "D4", "D6", "D7"}, {"D3", "D5a", "D5b"}
    V["interpreted"] = [(t not in need1 or g1[g]) and (t not in need2 or g2[g]) and fam != "not_tested"
                        for g, t, fam in zip(V.generator, V.test, V.family)]
    # power (section 16 item 5): projected TEST t = estimate / (SE * sqrt(G / n_test_pools))
    V["projected_test_t"] = V.est / (V.se * np.sqrt(G / n_test_pools))
    return V


def holm_thresholds(df: int = 11) -> dict:
    """Critical |t| for the first Holm rejection (alpha 0.05, two-sided) for each family-size option of decision 1."""
    opts = {"M (9)": 9, "E (15, with W1)": 15, "E (12, without W1)": 12, "E reduced D4/D5b/W1 (9)": 9,
            "single family (24)": 24}
    return {k: float(sps.t.ppf(1 - 0.05 / (2 * m), df)) for k, m in opts.items()}


def run(gens=None, T=None) -> pd.DataFrame:
    from .common import GENS
    from .paths import EVAL_DIR, SPLIT
    gens = gens or GENS
    T = T or (EVAL_DIR / "tables")
    T.mkdir(parents=True, exist_ok=True)
    rows, full, diag = [], {}, {}
    for gen in gens:
        d = load(gen)
        R = Resampler(d.group_id.unique())
        res = d1_d7(d, R)
        t = step_pairs(d)
        res["D2"] = d2(t, R)
        res["D3"] = d3(t, R)
        res["D5"] = d5(t, R)
        res["D4"], res["D6"] = d4_d6(d, R)
        rows += verdict_rows(gen, res)
        full[gen] = res
        diag[gen] = {"pools": R.G, "rows": len(d), "step_cells": len(t), "configurations_dropped": 0,
                     "min_types_varying_D1": res["D1"]["_min_types_varying"],
                     "min_types_varying_D3": res["D3"]["_min_types_varying"],
                     "min_types_varying_D7": res["D7"]["_min_types_varying"],
                     "D6_denominator": res["D6"]["_denominator_B2c_minus_H2c"],
                     "stacking": res["D4"]["_stacking"]}
        assert min(diag[gen][f"min_types_varying_{x}"] for x in ("D1", "D3", "D7")) >= MIN_TYPES_VARYING, \
            f"{gen}: fewer than {MIN_TYPES_VARYING} types vary in level in some replicate"
        print(gen, "D1-D7 done", flush=True)
    # W1 (Part IV) joins family E when ev/awkwardness.py has been run (it needs the rule-free responses and the gate)
    w1 = T / f"awk_W1_{SPLIT}.csv"
    if w1.exists():
        W = pd.read_csv(w1)
        W = W[W.generator.isin(gens)]
        rows += W.to_dict("records")
        DIRECTIONAL["W1"], FAMILY["W1"] = True, "E"
    V = finish_verdict(rows, G=R.G)
    V.insert(0, "split", SPLIT)
    V.to_csv(T / f"dtest_verdict_{SPLIT}.csv", index=False)
    # per-test detail tables ("reported beside it")
    det = []
    for gen, res in full.items():
        for test, block in res.items():
            items = block.items() if test != "D5" else [(f"{part}:{k}", v) for part, b in block.items() for k, v in b.items()]
            for k, v in items:
                if isinstance(v, dict) and "est" in v:
                    det.append({"split": SPLIT, "generator": gen, "test": test, "row": k, **v})
    pd.DataFrame(det).to_csv(T / f"dtest_detail_{SPLIT}.csv", index=False)
    meta = {"split": SPLIT, "spec": "DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md (draft, not frozen)",
            "bootstrap": {"B": B, "seed": SEED}, "diagnostics": diag, "holm_first_rejection_t_on_11df": holm_thresholds(11),
            "W1": "from ev/awkwardness.py (awk_W1_train.csv) when present; tested only where the reliability gate passed",
            "extras": {gen: {"D4_nll_point": r["D4"]["_nll_point"],
                             "D5_noise_share": {p: r["D5"][p]["_noise_share_of_B2_mse"] for p in ("raw", "shared", "rule_specific")},
                             "D6_numerator": r["D6"]["_numerator_B2+D_minus_H2+D"]} for gen, r in full.items()}}
    (T / f"dtest_meta_{SPLIT}.json").write_text(json.dumps(meta, indent=1, default=float))
    return V


if __name__ == "__main__":
    gens = os.environ.get("MIFE_DPROBE_GENS")
    V = run(gens.split(",") if gens else None)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(V[["generator", "test", "est", "lo", "hi", "p", "p_holm", "passes", "interpreted", "projected_test_t"]])
