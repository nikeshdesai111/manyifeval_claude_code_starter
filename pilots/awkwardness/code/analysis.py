"""Does rule-task awkwardness explain the probe's task advantage? (exploratory; spec ../PRESPEC_awkwardness.md)

Runs on the Mac after score.py has written all three models' cells, TRAIN first, with no code change before TEST:

    cd ~/Documents/manyifeval_claude_code_starter
    for s in train test; do MIFE_K10_SPLIT=$s MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src \
        .venv/bin/python pilots/awkwardness/code/analysis.py; done

Writes pilots/awkwardness/tables/awk_{reliability,scores,by_type}_{split}.csv; the TRAIN run also writes
awk_coefs_train.csv (per-type stacking coefficients fitted on all 50 TRAIN pools), which the TEST run applies unchanged.
"""
from __future__ import annotations

import gc
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AWK = HERE.parent
TABLES = AWK / "tables"
sys.path.insert(0, str(HERE))
import measures as M  # noqa: E402

KEYS = ["group_id", "task_key", "rule_id"]
VARIANTS = ("primary", "binary", "continuous", "cross")
STACKS = {"B2c": ["r_B2"], "H2c": ["r_H2"], "B2+A": ["r_B2", "r_A"], "H2+A": ["r_H2", "r_A"], "A": ["r_A"]}


# ---------------------------------------------------------------- awkwardness table
def zscore_train(df: pd.DataFrame, col: str, ref: pd.DataFrame | None = None) -> pd.Series:
    """z-score within rule type using TRAIN (task, exact rule) cells only (ref defaults to df's TRAIN rows)."""
    ref = df[df.split == "train"] if ref is None else ref
    st = ref.groupby("type_id")[col].agg(["mean", "std"])
    mu, sd = df.type_id.map(st["mean"]), df.type_id.map(st["std"]).replace(0, np.nan)
    return ((df[col] - mu) / sd).fillna(0.0)


def awk_table(cells: dict[str, pd.DataFrame], gen: str) -> pd.DataFrame:
    """One row per (task, exact rule) for `gen`: A_primary, A_binary, A_continuous (NaN for types without a measure),
    A_cross (mean of the other models' A_primary) and half-sample A_primary_a/_b, A_binary_a/_b."""
    def one(g: str) -> pd.DataFrame:
        c = cells[g].copy()
        has = ~c.type_id.isin(M.NO_MEASURE)
        for sfx in ("", "_a", "_b"):
            c[f"raw_primary{sfx}"] = np.where(has, c[f"dist{sfx}"], c[f"a_bin{sfx}"])
        out = c[KEYS + ["type_id", "split"]].copy()
        for sfx in ("", "_a", "_b"):  # halves use the full-sample TRAIN constants
            out[f"A_primary{sfx}"] = zscore_train(c.assign(v=c[f"raw_primary{sfx}"]), "v", c.assign(v=c.raw_primary)[c.split == "train"])
            out[f"A_binary{sfx}"] = zscore_train(c.assign(v=c[f"a_bin{sfx}"]), "v", c.assign(v=c.a_bin)[c.split == "train"])
        out["A_continuous"] = np.where(has, out.A_primary, np.nan)
        return out
    A = one(gen)
    others = [g for g in cells if g != gen]
    if others:
        X = pd.concat([one(g)[KEYS + ["A_primary"]] for g in others]).groupby(KEYS).A_primary.mean().rename("A_cross")
        A = A.merge(X.reset_index(), on=KEYS, how="left")
    else:
        A["A_cross"] = np.nan
    return A


# ---------------------------------------------------------------- residual table
def double_center(D: pd.DataFrame, val: str) -> pd.Series:
    """value - task mean - rule mean + grand mean within (pool, configuration); same as task_decomposition.py."""
    tm = D.groupby(["group_id", "config_id", "task_key"])[val].transform("mean")
    rm = D.groupby(["group_id", "config_id", "rule_id"])[val].transform("mean")
    gm = D.groupby(["group_id", "config_id"])[val].transform("mean")
    return D[val] - tm - rm + gm


def cells_from_pairs(t: pd.DataFrame) -> pd.DataFrame:
    """One row per (pool, configuration, task, rule) cell from task_pairs (as in results_page_v2/task_decomposition.py)."""
    base = ["group_id", "config_id", "k", "slot", "rule_id", "type_id"]
    a = t[base + ["prompt_a", "task_a"]].rename(columns={"prompt_a": "prompt_id", "task_a": "task_key"})
    b = t[base + ["prompt_b", "task_b"]].rename(columns={"prompt_b": "prompt_id", "task_b": "task_key"})
    return pd.concat([a, b]).drop_duplicates(["group_id", "config_id", "task_key", "rule_id"]).reset_index(drop=True)


def full_configs(D: pd.DataFrame) -> pd.DataFrame:
    full = D.groupby(["group_id", "config_id"]).task_key.transform("nunique") == 3
    return D[full]


def residual_table(R: pd.DataFrame, A: pd.DataFrame, variant: str) -> pd.DataFrame:
    """R: cells with po, q_B2, q_H2. Adds r_obs, r_B2, r_H2, r_A (+ halves) for one awkwardness variant. For the
    continuous variant the cells are first restricted to types with a measure (residuals recomputed on that set)."""
    col = f"A_{variant}"
    D = R.merge(A, on=KEYS + ["type_id"], how="left", validate="many_to_one")
    D = D.rename(columns={col: "A"})
    D = D[D.A.notna()]
    D = full_configs(D).copy()
    D["r_obs"] = double_center(D, "po")
    D["r_B2"] = double_center(D, "q_B2")
    D["r_H2"] = double_center(D, "q_H2")
    D["r_A"] = double_center(D, "A")
    if variant in ("primary", "binary"):
        for h in ("a", "b"):
            D[f"r_A_{h}"] = double_center(D, f"{col}_{h}")
    D["cell"] = D.task_key.astype(str) + "|" + D.rule_id.astype(str)
    return D


# ---------------------------------------------------------------- reliability
def reliability(D: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ty, d in [("ALL", D)] + list(D.groupby("type_id")):
        a, b = d.r_A_a.values, d.r_A_b.values
        r = np.corrcoef(a, b)[0, 1] if len(d) > 2 and a.std() > 0 and b.std() > 0 else np.nan
        rows.append({"type_id": ty, "n_cells": len(d), "split_half_r": r, "spearman_brown": 2 * r / (1 + r) if np.isfinite(r) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- stacking
def fit_coefs(D: pd.DataFrame, xcols: list[str], y: str = "r_obs") -> dict[str, np.ndarray]:
    """Per rule type, least squares with no intercept."""
    out = {}
    for ty, d in D.groupby("type_id"):
        X = d[xcols].to_numpy(float)
        live = np.abs(X).max(axis=0) > 1e-9  # a predictor with no residual variation gets beta 0, not a huge one
        b = np.zeros(len(xcols))
        if live.any():
            b[live] = np.linalg.lstsq(X[:, live], d[y].to_numpy(float), rcond=None)[0]
        out[ty] = b
    return out


def apply_coefs(D: pd.DataFrame, xcols: list[str], coefs: dict[str, np.ndarray]) -> np.ndarray:
    pred = np.zeros(len(D))
    for ty, idx in D.groupby("type_id").indices.items():
        if ty in coefs:
            pred[idx] = D.iloc[idx][xcols].to_numpy(float) @ coefs[ty]
    return pred


def stack_oof(D: pd.DataFrame, fold_of_group: dict) -> pd.DataFrame:
    """TRAIN: every cell scored by coefficients fitted without its pool's CV fold."""
    D = D.reset_index(drop=True)
    fold = D.group_id.map(fold_of_group)
    assert fold.notna().all(), "a TRAIN pool has no CV fold"
    for name, xc in STACKS.items():
        pred = np.zeros(len(D))
        for f in sorted(fold.unique()):
            te = (fold == f).values
            co = fit_coefs(D[~te], xc)
            pred[te] = apply_coefs(D[te].reset_index(drop=True), xc, co)
        D[f"d_{name}"] = pred
    return D


def coef_frame(D: pd.DataFrame, gen: str, variant: str) -> pd.DataFrame:
    rows = []
    for name, xc in STACKS.items():
        for ty, b in fit_coefs(D, xc).items():
            rows.append({"generator": gen, "variant": variant, "stack": name, "type_id": ty,
                         **{f"beta_{c}": float(v) for c, v in zip(xc, b)}})
    return pd.DataFrame(rows)


def stack_apply(D: pd.DataFrame, CO: pd.DataFrame, gen: str, variant: str) -> pd.DataFrame:
    D = D.reset_index(drop=True)
    for name, xc in STACKS.items():
        c = CO[(CO["generator"] == gen) & (CO["variant"] == variant) & (CO["stack"] == name)]
        co = {r.type_id: np.array([getattr(r, f"beta_{x}") for x in xc]) for r in c.itertuples()}
        D[f"d_{name}"] = apply_coefs(D, xc, co)
    return D


# ---------------------------------------------------------------- scoring
def kmean(a):
    if a.ndim == 2:
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            return np.nanmean(a, axis=1)
    return a


def score(D: pd.DataFrame, boot, gen: str, split: str, variant: str) -> list[dict]:
    from mife.k10paper.ev.stats import estimate, group_table
    D = D.copy()
    names = list(STACKS)
    D["d_rawA"] = D.r_A
    D["dobs"] = D.r_obs
    D["oo"] = D.dobs ** 2
    for p in names + ["rawA"]:
        D[f"se_{p}"] = (D[f"d_{p}"] - D.dobs) ** 2
        D[f"pp_{p}"] = D[f"d_{p}"] ** 2
        D[f"op_{p}"] = D[f"d_{p}"] * D.dobs
    cols = ["dobs", "oo"] + [f"{a}_{p}" for p in names + ["rawA"] for a in ("d", "se", "pp", "op")]
    tabs = group_table(D, cols, ["k"], ["config_id", "cell"])

    def corr(m, p):
        cov = m[f"op_{p}"] - m[f"d_{p}"] * m["dobs"]
        return cov / np.sqrt((m[f"pp_{p}"] - m[f"d_{p}"] ** 2) * (m["oo"] - m["dobs"] ** 2))

    def cut(a, b):  # % error cut of b vs a, per k then averaged over k (K10 convention)
        return lambda m: 100 * (m[f"se_{a}"] - m[f"se_{b}"]) / m[f"se_{a}"]
    fns = {f"mse_x1e3_{p}": (lambda p: lambda m: 1e3 * m[f"se_{p}"])(p) for p in names}
    fns.update({f"corr_{p}": (lambda p: lambda m: corr(m, p))(p) for p in names})
    fns.update({
        "a_corr_A_obs": lambda m: corr(m, "rawA"),
        "b_gap_x1e3": lambda m: 1e3 * (m["se_B2c"] - m["se_H2c"]),
        "b_gap_A_x1e3": lambda m: 1e3 * (m["se_B2+A"] - m["se_H2c"]),
        # primary: components averaged over k first, then the ratio (a per-k ratio is unstable where the gap is small)
        "b_share_explained": lambda m: 1 - kmean(m["se_B2+A"] - m["se_H2c"]) / kmean(m["se_B2c"] - m["se_H2c"]),
        "pct_cut_H2c_vs_B2c": cut("B2c", "H2c"),
        "pct_cut_B2A_vs_B2c": cut("B2c", "B2+A"),
        "pct_cut_H2A_vs_H2c": cut("H2c", "H2+A"),
        "pct_cut_H2A_vs_B2A": cut("B2+A", "H2+A"),
        "pct_cut_A_vs_B2c": cut("B2c", "A"),
    })
    rows = []
    for name, fn in fns.items():
        r = estimate(tabs, boot, fn, with_loo=False)
        rows.append({"split": split, "generator": gen, "variant": variant, "metric": name, "est": r["est"],
                     "lo": r["lo"], "hi": r["hi"], "n_cells": len(D), "n_pools": D.group_id.nunique()})
    return rows


def by_type(D: pd.DataFrame, gen: str, split: str, variant: str) -> pd.DataFrame:
    rows = []
    for ty, d in D.groupby("type_id"):
        ok = d.r_A.std() > 0 and d.r_obs.std() > 0
        rows.append({"split": split, "generator": gen, "variant": variant, "type_id": ty, "n_cells": len(d),
                     "corr_A_obs": float(np.corrcoef(d.r_A, d.r_obs)[0, 1]) if ok else np.nan,
                     "corr_A_H2": float(np.corrcoef(d.r_A, d.r_H2)[0, 1]) if ok and d.r_H2.std() > 0 else np.nan,
                     "corr_A_B2": float(np.corrcoef(d.r_A, d.r_B2)[0, 1]) if ok and d.r_B2.std() > 0 else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run
def prespec_ok() -> bool:
    rec = (AWK / "PRESPEC_awkwardness.sha256").read_text().split()[0]
    return hashlib.sha256((AWK / "PRESPEC_awkwardness.md").read_bytes()).hexdigest() == rec


def load_cells(gens) -> dict[str, pd.DataFrame]:
    out = {}
    for g in gens:
        c = pd.read_parquet(AWK / "data" / "scores" / f"{g}_cells.parquet")
        c["task_key"] = c.task_key.astype(int)
        out[g] = c
    return out


def cell_rates(gen: str, cells_tp: pd.DataFrame) -> pd.DataFrame:
    """(pool, configuration, task, rule) cells with observed rate po and B2/H2 predictions (TRAIN OOF or TEST refit)."""
    from mife.k10paper.ev import eval2
    from mife.k10paper.ev.common import data
    d = data(gen)
    x, _ = eval2._rates(d)
    del d
    R = cells_tp[["group_id", "config_id", "task_key", "rule_id", "type_id", "k", "prompt_id"]].copy()
    key = pd.MultiIndex.from_arrays([R.prompt_id, R.rule_id])
    R["po"] = x.p_obs.reindex(key).values
    R["q_B2"] = x["B2"].reindex(key).values
    R["q_H2"] = x["H2"].reindex(key).values
    del x
    gc.collect()
    R["task_key"] = R.task_key.astype(int)
    return R.dropna(subset=["po", "q_B2", "q_H2"])


def run() -> None:
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    from mife.k10paper.ev.stats import Boot
    assert prespec_ok(), "PRESPEC_awkwardness.md changed since its sha256 was recorded"
    TABLES.mkdir(exist_ok=True)
    coef_path = TABLES / "awk_coefs_train.csv"
    if SPLIT == "test":
        assert coef_path.exists() and (TABLES / "awk_scores_train.csv").exists(), "run the TRAIN split first"
        CO = pd.read_csv(coef_path)
    cells_tp = cells_from_pairs(matches.load("task_pairs"))
    cells = load_cells(GENS)
    fog = kdata.fold_of_group()
    rel, sc, bt, coefs = [], [], [], []
    for gen in GENS:
        A = awk_table(cells, gen)
        R = cell_rates(gen, cells_tp)
        boot = Boot(sorted(R.group_id.unique()))
        for variant in VARIANTS:
            D = residual_table(R, A, variant)
            if variant in ("primary", "binary"):
                rel.append(reliability(D).assign(split=SPLIT, generator=gen, variant=variant))
            if SPLIT == "train":
                coefs.append(coef_frame(D, gen, variant))
                D = stack_oof(D, fog)
            else:
                D = stack_apply(D, CO, gen, variant)
            sc += score(D, boot, gen, SPLIT, variant)
            bt.append(by_type(D, gen, SPLIT, variant))
            del D
            gc.collect()
        print(gen, "done", flush=True)
        del R
        gc.collect()
    REL, SC, BT = pd.concat(rel), pd.DataFrame(sc), pd.concat(bt)
    REL.to_csv(TABLES / f"awk_reliability_{SPLIT}.csv", index=False)
    SC.to_csv(TABLES / f"awk_scores_{SPLIT}.csv", index=False)
    BT.to_csv(TABLES / f"awk_by_type_{SPLIT}.csv", index=False)
    if SPLIT == "train":
        pd.concat(coefs).to_csv(coef_path, index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 1000):
        print("RELIABILITY (pooled)")
        print(REL[REL.type_id == "ALL"].round(3).to_string(index=False))
        key = ["a_corr_A_obs", "b_share_explained", "pct_cut_H2c_vs_B2c", "pct_cut_B2A_vs_B2c", "pct_cut_H2A_vs_H2c",
               "pct_cut_H2A_vs_B2A", "corr_B2c", "corr_H2c", "corr_B2+A", "corr_H2+A"]
        print("SCORES")
        print(SC[SC.metric.isin(key)][["split", "generator", "variant", "metric", "est", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
