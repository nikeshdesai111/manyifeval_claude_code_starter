"""Awkwardness, Part IV of the draft difficulty TEST prespec (sections 9.3-9.7): W1 (family E), W2-W7, 9.7.

Inputs: TRAIN prompt-rule rows with out-of-fold B2 / H2 (difficulty_tests.load) and the rule-free awkwardness cells
(data/difficulty/rulefree/scores/<model>_cells.parquet; pilots/difficulty_rulefree). No TEST label is read; rule-free
cells of TEST pools are dropped here (their constants are never used: z-scoring uses TRAIN cells only).

Construction (spec 9.4; as K10 pilots/awkwardness/code/analysis.py):
  cells     (pool, rule list, step level, rule), lists with k >= 2 (k = 1 cells are identically 0 after centring, so they
            change no ratio; they are left out)
  A         per (model, task, rule): A_cont = mean distance over 20 rule-free responses (primary), z-scored within type
            with TRAIN constants; A_bin = logit of the smoothed fail share; A_cross = mean of the other two models' z-scored
            A_cont
  residuals observed rate, B2, H2 and A double-centred within each (pool, rule list): value - step mean - rule mean +
            grand mean
  F2        floor instances (A identical across the pool's three tasks; gate.floor_flags) get r_A = 0
  stacking  per rule type, least squares without intercept, out of fold over the 5 TRAIN folds:
            B2c = b r_B2; H2c = b r_H2; B2+W = b1 r_B2 + b2 r_A; H2+W = b1 r_H2 + b2 r_A; W = b r_A
            (9.7) +D = the four double-centred rule-level x step-level products
  weights   equal per k, then pool, then rule list, then cell; components averaged over k before any ratio
  inference delete-one-pool jackknife-t (19 df on TRAIN) and the paired pool bootstrap, as difficulty_tests

W1 overlap share = 1 - [MSE(B2+W) - MSE(H2+W)] / [MSE(B2c) - MSE(H2c)]; undefined (p = 1) if the denominator <= 0;
tested only where the reliability gate passed (results/difficulty/rulefree/reliability_gate.json).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import difficulty_tests as DT

MODELS = ("llama", "gemma2b", "gemma9b")
STACKS = {"B2c": ["r_B2"], "H2c": ["r_H2"], "B2+W": ["r_B2", "r_A"], "H2+W": ["r_H2", "r_A"], "W": ["r_A"],
          "B2+D": ["r_B2", "r_D1", "r_D2", "r_D3", "r_D4"], "H2+D": ["r_H2", "r_D1", "r_D2", "r_D3", "r_D4"],
          "B2+D+W": ["r_B2", "r_A", "r_D1", "r_D2", "r_D3", "r_D4"], "H2+D+W": ["r_H2", "r_A", "r_D1", "r_D2", "r_D3", "r_D4"]}
RAW = {"B2raw": "r_B2", "H2raw": "r_H2"}   # unstacked residuals: the "stacking must not hurt" check


def _paths():
    from ..paths import _REPO
    return _REPO / "data" / "difficulty" / "rulefree" / "scores", _REPO / "results" / "difficulty" / "rulefree"


def _gate_module():
    import importlib.util
    from ..paths import _REPO
    spec = importlib.util.spec_from_file_location("rf_gate", _REPO / "pilots" / "difficulty_rulefree" / "code" / "gate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gate_result() -> dict:
    _, res = _paths()
    return json.loads((res / "reliability_gate.json").read_text())


# ============================================================================================ awkwardness table
def awk_table(gen: str) -> pd.DataFrame:
    """Per (pool, step level, rule): A (z-scored primary), A_bin (z), A_cross (z), floor flag; TRAIN pools only."""
    G = _gate_module()
    sc, _ = _paths()
    z = {}
    for m in MODELS:
        c = pd.read_parquet(sc / f"{m}_cells.parquet")
        c = c.assign(A=G.zscore(c, "dist", "dist"), A_bin=G.zscore(c, "a_bin", "a_bin"), floor=G.floor_flags(c, "dist"))
        z[m] = c
    c = z[gen].copy()
    others = [m for m in MODELS if m != gen]
    key = ["seed_id", "level", "rule_id"]
    for m in others:
        c = c.merge(z[m][key + ["A"]].rename(columns={"A": f"A_{m}"}), on=key, how="left", validate="one_to_one")
    c["A_cross"] = c[[f"A_{m}" for m in others]].mean(axis=1)
    c = c[c.split == "train"]
    assert c.groupby("seed_id").size().eq(30).all(), "each TRAIN pool must have 3 tasks x 10 rules"
    return c.rename(columns={"seed_id": "group_id", "level": "task_level"})[
        ["group_id", "task_level", "rule_id", "type_id", "A", "A_bin", "A_cross", "floor", "dist"]]


# ============================================================================================ residual cells
def double_center(D: pd.DataFrame, val: str) -> pd.Series:
    """value - step mean - rule mean + grand mean within (pool, rule list)."""
    tm = D.groupby(["group_id", "config_id", "task_level"])[val].transform("mean")
    rm = D.groupby(["group_id", "config_id", "rule_id"])[val].transform("mean")
    gm = D.groupby(["group_id", "config_id"])[val].transform("mean")
    return D[val] - tm - rm + gm


def residual_cells(d: pd.DataFrame, A: pd.DataFrame, avar: str = "A", types: set | None = None) -> pd.DataFrame:
    """d: difficulty_tests.load rows. Returns residual cells with r_obs, r_B2, r_H2, r_A (F2 applied), r_D1..r_D4."""
    D = d[d.k >= 2].merge(A, on=["group_id", "task_level", "rule_id", "type_id"], how="left", validate="many_to_one")
    assert D[avar].notna().all(), "awkwardness missing for some cells"
    if types is not None:   # restricted scope (F4 measurable types): residuals recomputed on that set
        D = D[D.type_id.isin(types)]
        D = D[D.groupby(["group_id", "config_id", "task_level"]).rule_id.transform("size") >= 2]
    full = D.groupby(["group_id", "config_id"]).task_level.transform("nunique") == 3
    assert full.all(), "every rule list must appear at all three step levels"
    D = D.copy()
    D["r_obs"] = double_center(D, "p_obs")
    D["r_B2"] = double_center(D, "B2")
    D["r_H2"] = double_center(D, "H2")
    D["r_A"] = double_center(D, avar).where(~D.floor, 0.0)
    prods = [(lv, st) for lv in ("medium", "hard") for st in ("s12", "s20")]
    for i, (lv, st) in enumerate(prods, 1):
        D[f"_d{i}"] = ((D.level == lv) & (D.task_level == st)).astype(float)
        D[f"r_D{i}"] = double_center(D, f"_d{i}")
    D["cell"] = D.task_level + "|" + D.rule_id
    return D.reset_index(drop=True)


# ============================================================================================ stacking
def fit_coefs(D: pd.DataFrame, xcols: list) -> dict:
    out = {}
    for ty, d in D.groupby("type_id"):
        X = d[xcols].to_numpy(float)
        live = np.abs(X).max(axis=0) > 1e-9
        b = np.zeros(len(xcols))
        if live.any():
            b[live] = np.linalg.lstsq(X[:, live], d["r_obs"].to_numpy(float), rcond=None)[0]
        out[ty] = b
    return out


def stack_oof(D: pd.DataFrame, stacks: dict = STACKS) -> pd.DataFrame:
    D = D.reset_index(drop=True)
    fold = D.fold.to_numpy()
    for name, xc in stacks.items():
        pred = np.zeros(len(D))
        for f in np.unique(fold):
            te = fold == f
            co = fit_coefs(D[~te], xc)
            for ty, idx in D[te].groupby("type_id").indices.items():
                rows = np.flatnonzero(te)[idx]
                if ty in co:
                    pred[rows] = D.iloc[rows][xc].to_numpy(float) @ co[ty]
        D[f"x_{name}"] = pred
    for name, col in RAW.items():
        D[f"x_{name}"] = D[col]
    return D


# ============================================================================================ aggregation
def pool_k(D: pd.DataFrame, cols: list, R: DT.Resampler) -> dict:
    """Per (pool, k) means with equal weight per rule list then cell: {col: (G, K) array}."""
    m = D.groupby(["group_id", "k", "config_id"])[cols].mean().groupby(level=[0, 1]).mean()
    out = {}
    for c in cols:
        t = m[c].unstack("k").reindex(R.groups)
        assert t.notna().all().all(), "a pool lacks some k"
        out[c] = t.to_numpy(float)
    return out


def kmean_w(M: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(G, K) per-pool values, (r, G) pool weights -> (r,) equal-k mean of pool-weighted means."""
    return ((W @ M) / W.sum(1, keepdims=True)).mean(1)


def metrics(D: pd.DataFrame, R: DT.Resampler, names=None) -> dict:
    names = names or list(STACKS) + list(RAW)
    D = D.copy()
    cols = []
    for p in names:
        D[f"se_{p}"] = (D[f"x_{p}"] - D.r_obs) ** 2
        cols.append(f"se_{p}")
    D["aa"], D["oo"], D["ao"] = D.r_A ** 2, D.r_obs ** 2, D.r_A * D.r_obs
    cols += ["r_A", "r_obs", "aa", "oo", "ao"]
    M = pool_k(D, cols, R)
    k = lambda c: (lambda W: kmean_w(M[c], W))
    diff = lambda a, b: (lambda W: kmean_w(M[f"se_{a}"] - M[f"se_{b}"], W))

    def share(Z):
        def f(W):
            num, den = diff(f"B2+{Z}", f"H2+{Z}")(W), diff("B2c", "H2c")(W)
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(den > 0, 1 - num / den, np.nan)
        return f

    def corr(W):
        mean = lambda c: (W @ M[c]) / W.sum(1, keepdims=True)
        cov = mean("ao") - mean("r_A") * mean("r_obs")
        with np.errstate(invalid="ignore", divide="ignore"):
            r = cov / np.sqrt((mean("aa") - mean("r_A") ** 2) * (mean("oo") - mean("r_obs") ** 2))
        return np.nanmean(r, axis=1)

    def cut(a, b):
        return lambda W: 100 * diff(a, b)(W) / k(f"se_{a}")(W)

    den_pt = float(diff("B2c", "H2c")(R.point)[0])
    defined = lambda _: den_pt > 0
    out = {"W1_overlap_share": DT.run_stat(share("W"), R, True, defined),
           "gap_B2c_minus_H2c_x1e3": DT.run_stat(lambda W: 1e3 * diff("B2c", "H2c")(W), R, True),
           "gap_with_W_x1e3": DT.run_stat(lambda W: 1e3 * diff("B2+W", "H2+W")(W), R, True),
           "W2_corr_rA_robs": DT.run_stat(corr, R, True),
           "W3_W_beyond_H2_x1e3": DT.run_stat(lambda W: 1e3 * diff("H2c", "H2+W")(W), R, True),
           "W3_W_beyond_B2_x1e3": DT.run_stat(lambda W: 1e3 * diff("B2c", "B2+W")(W), R, True),
           "W4_errcut_H2W_vs_B2W_pct": DT.run_stat(cut("B2+W", "H2+W"), R, True),
           "W5_original_share": DT.run_stat(lambda W: 1 - diff("B2+W", "H2c")(W) / diff("B2c", "H2c")(W), R, True, defined),
           "D_res_overlap_share": DT.run_stat(share("D"), R, True, defined),
           "DW_res_overlap_share": DT.run_stat(share("D+W"), R, True, defined),
           "check_B2raw_minus_B2c_x1e3": DT.run_stat(lambda W: 1e3 * diff("B2raw", "B2c")(W), R, True),
           "check_H2raw_minus_H2c_x1e3": DT.run_stat(lambda W: 1e3 * diff("H2raw", "H2c")(W), R, True)}
    out["_mse_x1e3"] = {p: float(1e3 * kmean_w(M[f"se_{p}"], R.point)[0]) for p in names}
    out["_cells"] = int(len(D))
    out["_den"] = den_pt
    return out


def per_type(D: pd.DataFrame, gen: str) -> pd.DataFrame:
    rows = []
    for ty, d in D.groupby("type_id"):
        R1 = DT.Resampler(d.group_id.unique(), b=1)
        try:
            m = metrics(d, R1)
        except AssertionError:
            continue
        c = lambda x, y: float(np.corrcoef(d[x], d[y])[0, 1]) if d[x].std() > 0 and d[y].std() > 0 else np.nan
        rows.append({"generator": gen, "type_id": ty, "cells": len(d), "pools": d.group_id.nunique(),
                     "floor_share_cells": float(d.floor.mean()),
                     "gap_x1e3": m["gap_B2c_minus_H2c_x1e3"]["est"],
                     "overlap_share": m["W1_overlap_share"]["est"] if m["_den"] > 0 else np.nan,
                     "corr_rA_robs": c("r_A", "r_obs"), "corr_rA_rB2": c("r_A", "r_B2"), "corr_rA_rH2": c("r_A", "r_H2")})
    return pd.DataFrame(rows)


# ============================================================================================ 9.7 on Evaluation 1
def eval1_joint(d: pd.DataFrame, A: pd.DataFrame, R: DT.Resampler) -> dict:
    """Logistic stacking of section 4 (one model over all types, out of fold) with awkwardness as a covariate."""
    x = d.merge(A[["group_id", "task_level", "rule_id", "A"]], on=["group_id", "task_level", "rule_id"], how="left",
                validate="many_to_one")
    assert x.A.notna().all()
    Dm = DT.stack_design  # [1, logit] (+ 8 design terms)
    out = {}

    def oof(pred, with_d, with_w):
        X = Dm(x, pred, with_d)
        if with_w:
            X = np.c_[X, x.A.to_numpy(float)]
        v, n, f = x.v.to_numpy(float), x.n.to_numpy(float), x.fold.to_numpy()
        p = np.full(len(x), np.nan)
        for k in np.unique(f):
            tr, te = f != k, f == k
            b, _ = DT.logistic_fit(X[tr], v[tr], n[tr])
            p[te] = 1 / (1 + np.exp(-np.clip(X[te] @ b, -30, 30)))
        return p

    P = {}
    for name, (base, wd, ww) in {"B2c": ("B2", False, False), "H2c": ("H2", False, False), "B2+W": ("B2", False, True),
                                 "H2+W": ("H2", False, True), "B2+D": ("B2", True, False), "H2+D": ("H2", True, False),
                                 "B2+D+W": ("B2", True, True), "H2+D+W": ("H2", True, True)}.items():
        P[name] = oof(base, wd, ww)
    L = {k: DT.nll_pool_k(x, v, R) for k, v in P.items()}
    mean = lambda a: (lambda W: (W @ a) / W.sum(1))
    den = float((L["B2c"] - L["H2c"]).mean())

    def share(Z):
        def f(W):
            num, dd = W @ (L[f"B2+{Z}"] - L[f"H2+{Z}"]), W @ (L["B2c"] - L["H2c"])
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(dd > 0, 1 - num / dd, np.nan)
        return f

    ok = lambda _: den > 0
    for Z in ("D", "W", "D+W"):
        out[f"E1_share_{Z}"] = DT.run_stat(share(Z), R, True, ok)
    out["E1_W_helps_B2c_x1e3"] = DT.run_stat(lambda W: 1e3 * mean(L["B2c"] - L["B2+W"])(W), R, True)
    out["E1_W_helps_H2c_x1e3"] = DT.run_stat(lambda W: 1e3 * mean(L["H2c"] - L["H2+W"])(W), R, True)
    out["_nll"] = {k: float(v.mean()) for k, v in L.items()}
    return out


# ============================================================================================ run
def analyse(gen: str, d: pd.DataFrame | None = None, R: DT.Resampler | None = None, variants: bool = True) -> dict:
    d = DT.load(gen) if d is None else d
    R = R or DT.Resampler(d.group_id.unique())
    A = awk_table(gen)
    res = {"primary": metrics(stack_oof(residual_cells(d, A)), R)}
    if variants:
        res["W6_cross"] = metrics(stack_oof(residual_cells(d, A, "A_cross")), R)
        res["W6_bin"] = metrics(stack_oof(residual_cells(d, A, "A_bin")), R)
        fl = A.drop_duplicates(["group_id", "rule_id"]).groupby("type_id").floor.mean()
        meas = set(fl[fl <= 0.5].index)
        res["W6_measurable"] = metrics(stack_oof(residual_cells(d, A, types=meas)), R)
        res["W6_measurable"]["_types"] = sorted(meas)
        loto = {}
        base = residual_cells(d, A)
        for ty in sorted(base.type_id.unique()):
            sub = residual_cells(d, A, types=set(base.type_id.unique()) - {ty})
            loto[ty] = metrics(stack_oof(sub), R)["W1_overlap_share"]
        res["W6_leave_type_out"] = loto
        res["W7"] = per_type(stack_oof(base), gen)
        res["E1"] = eval1_joint(d, A, R)
    return res


def w1_row(gen: str, res: dict, gate: dict) -> dict:
    r = dict(res["primary"]["W1_overlap_share"])
    tested = bool(gate.get(gen, {}).get("passes", False))
    if not tested:
        r.update({"p": 1.0, "defined": False, "direction_ok": False})
    return {"generator": gen, "test": "W1", "family": "E" if tested else "not_tested", "directional": True,
            "unit": "share", **r}


def run(gens=None, T=None) -> dict:
    from .common import GENS
    from .paths import EVAL_DIR, SPLIT
    assert SPLIT == "train", "TRAIN only until the TEST prespec is frozen"
    gens = gens or GENS
    T = T or (EVAL_DIR / "tables")
    gate = gate_result()
    rows, det, w7, loto, meta = [], [], [], [], {}
    for gen in gens:
        res = analyse(gen)
        rows.append(w1_row(gen, res, gate))
        for var in ("primary", "W6_cross", "W6_bin", "W6_measurable"):
            for k, v in res[var].items():
                if isinstance(v, dict) and "est" in v:
                    det.append({"generator": gen, "variant": var, "row": k, **v})
        for k, v in res["E1"].items():
            if isinstance(v, dict) and "est" in v:
                det.append({"generator": gen, "variant": "eval1", "row": k, **v})
        for ty, v in res["W6_leave_type_out"].items():
            loto.append({"generator": gen, "left_out": ty, **v})
        w7.append(res["W7"])
        meta[gen] = {"gate": gate.get(gen), "mse_x1e3": res["primary"]["_mse_x1e3"], "cells": res["primary"]["_cells"],
                     "measurable_types": res["W6_measurable"]["_types"], "eval1_nll": res["E1"]["_nll"]}
        print(gen, "awkwardness done", flush=True)
    pd.DataFrame(rows).to_csv(T / f"awk_W1_{SPLIT}.csv", index=False)
    pd.DataFrame(det).to_csv(T / f"awk_detail_{SPLIT}.csv", index=False)
    pd.DataFrame(loto).to_csv(T / f"awk_leave_type_out_{SPLIT}.csv", index=False)
    pd.concat(w7).to_csv(T / f"awk_W7_per_type_{SPLIT}.csv", index=False)
    (T / f"awk_meta_{SPLIT}.json").write_text(json.dumps(meta, indent=1, default=float))
    return {"rows": rows}


if __name__ == "__main__":
    g = os.environ.get("MIFE_DPROBE_GENS")
    run(g.split(",") if g else None)
