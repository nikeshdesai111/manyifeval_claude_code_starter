"""K10 task extras (spec ../PRESPEC_task_extras.md). Parts B (shared vs rule-specific task edge) and C (empirical-
difficulty pilot, TRAIN only); part A (awkwardness from the hidden state) is in decode_awk.py.

    cd ~/Documents/manyifeval_claude_code_starter
    for s in train test; do MIFE_K10_SPLIT=$s MIFE_K10_GENS=llama,gemma2b,gemma9b \
        PYTHONPATH=src:pilots/results_page_v2 .venv/bin/python pilots/k10_task_extras/code/extras.py; done

Reuses the task card's machinery (completion_a.pool_sums / ratios / boot_M, encompassing.hier_weights,
task_decomposition.cells_from_pairs / double_center) so the rule-specific row reproduces the page.
"""
from __future__ import annotations

import gc
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLES = ROOT / "tables"
PAGE_TABLES = ROOT.parent / "results_page_v2" / "tables"


def spec_ok() -> bool:
    rec = (ROOT / "PRESPEC_task_extras.sha256").read_text().split()[0]
    return hashlib.sha256((ROOT / "PRESPEC_task_extras.md").read_bytes()).hexdigest() == rec


def cells(gen):
    """Task cells with observed rate, binomial variance and B2/H2 predictions; 3-task configurations, k >= 3."""
    import task_decomposition as td
    from mife.k10paper.ev.common import data
    from mife.k10paper.ev.matches import load
    d = data(gen)
    x = d.set_index(["prompt_id", "rule_id"])
    var = x.p_obs * (1 - x.p_obs) / (x.n - 1)
    Ce = td.cells_from_pairs(load("task_pairs"))
    k_ = pd.MultiIndex.from_arrays([Ce.prompt_id, Ce.rule_id])
    R = Ce[["group_id", "config_id", "task_key", "rule_id", "type_id", "k", "prompt_id"]].copy()
    R["po"] = x.p_obs.reindex(k_).values
    R["vv"] = var.reindex(k_).values
    for p in ("B2", "H2"):
        R[f"q_{p}"] = x[p].reindex(k_).values
    del d, x, var
    gc.collect()
    R = R.dropna()
    R = R[(R.groupby(["group_id", "config_id"]).task_key.transform("nunique") == 3) & (R.k >= 3)].copy()
    return R.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- part B
def parts(R):
    """Rule-specific (cell rows), raw task effect (cell rows) and shared part (configuration x task rows)."""
    import task_decomposition as td
    from encompassing import hier_weights
    gk = ["group_id", "config_id"]
    J = R.groupby(gk).rule_id.transform("nunique")
    out = {}
    # rule-specific: the task card's construction
    rs = R[["group_id", "config_id", "task_key", "rule_id", "k"]].copy()
    rs["y"] = td.double_center(R, "po")
    for p in ("B2", "H2"):
        rs[f"x_{p}"] = td.double_center(R, f"q_{p}")
    rs["V"] = (1 - 1 / 3) * (1 - 1 / J) * R.vv
    rs["cell"] = rs.task_key.astype(str) + "|" + rs.rule_id.astype(str)
    rs["w"] = hier_weights(rs, "k", ["config_id", "cell"])
    out["rule_specific"] = rs
    # raw task effect: value - the rule's mean over the 3 tasks; exact noise (1/3) s2 + (1/9) S_rule
    rk = gk + ["rule_id"]
    raw = R[["group_id", "config_id", "task_key", "rule_id", "k"]].copy()
    raw["y"] = R.po - R.groupby(rk).po.transform("mean")
    for p in ("B2", "H2"):
        raw[f"x_{p}"] = R[f"q_{p}"] - R.groupby(rk)[f"q_{p}"].transform("mean")
    raw["V"] = R.vv / 3 + R.groupby(rk).vv.transform("sum") / 9
    raw["cell"] = rs.cell
    raw["w"] = hier_weights(raw, "k", ["config_id", "cell"])
    out["raw_task_effect"] = raw
    # shared part: task mean over the configuration's rules - configuration mean; exact noise (3 S_t + S_all)/(9 J^2)
    tk = gk + ["task_key"]
    T = R.groupby(tk).agg(k=("k", "first"), po=("po", "mean"), q_B2=("q_B2", "mean"), q_H2=("q_H2", "mean"),
                          S_t=("vv", "sum"), J=("rule_id", "nunique")).reset_index()
    T["S_all"] = T.groupby(gk).S_t.transform("sum")
    sh = T[["group_id", "config_id", "task_key", "k"]].copy()
    sh["y"] = T.po - T.groupby(gk).po.transform("mean")
    for p in ("B2", "H2"):
        sh[f"x_{p}"] = T[f"q_{p}"] - T.groupby(gk)[f"q_{p}"].transform("mean")
    sh["V"] = (3 * T.S_t + T.S_all) / (9 * T.J ** 2)
    sh["w"] = hier_weights(sh, "k", ["config_id", "task_key"])
    out["shared"] = sh
    return out


def part_b(R, gen, split):
    from completion_a import boot_M, pool_sums, ratios, summ
    groups = sorted(R.group_id.unique())
    M, one = boot_M(groups), np.ones((1, len(groups)))
    rows = []
    for name, D in parts(R).items():
        S = pool_sums(D, groups)
        (pr, pn), (br, bn) = ratios(S, one), ratios(S, M)
        er, lr, hr = summ(pr[0], br)
        en, ln, hn = summ(pn[0], bn)
        rows.append(dict(split=split, generator=gen, part=name, raw_pct=er, raw_lo=lr, raw_hi=hr, nc_pct=en,
                         nc_lo=ln, nc_hi=hn, n_rows=len(D)))
    page = pd.read_csv(PAGE_TABLES / f"comp_errorcut_{split}.csv")
    ref = page[(page.generator == gen) & (page.factor == "task_interaction_k3plus")].nc_pct.iloc[0]
    got = next(r for r in rows if r["part"] == "rule_specific")["nc_pct"]
    assert abs(got - ref) < 0.1, f"{gen}: rule-specific {got:.3f} does not reproduce the task card {ref:.3f}"
    return rows


# ----------------------------------------------------------------------------------------------- part C (TRAIN)
def empirical_difficulty(R):
    """Leave-configuration-out task and rule difficulty within each pool (no cell predicts itself)."""
    g = ["group_id"]
    st = R.groupby(g + ["task_key"]).po.agg(["sum", "count"])
    sct = R.groupby(g + ["config_id", "task_key"]).po.agg(["sum", "count"])
    sr = R.groupby(g + ["rule_id"]).po.agg(["sum", "count"])
    scr = R.groupby(g + ["config_id", "rule_id"]).po.agg(["sum", "count"])
    a = st.reindex(pd.MultiIndex.from_frame(R[g + ["task_key"]])).to_numpy()
    b = sct.reindex(pd.MultiIndex.from_frame(R[g + ["config_id", "task_key"]])).to_numpy()
    c = sr.reindex(pd.MultiIndex.from_frame(R[g + ["rule_id"]])).to_numpy()
    e = scr.reindex(pd.MultiIndex.from_frame(R[g + ["config_id", "rule_id"]])).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        R = R.assign(ED_task=(a[:, 0] - b[:, 0]) / (a[:, 1] - b[:, 1]), ED_rule=(c[:, 0] - e[:, 0]) / (c[:, 1] - e[:, 1]))
    return R


def lstsq_oof(X, y, fold, groups_by_type=None):
    pred = np.zeros(len(y))
    keys = np.zeros(len(y), int) if groups_by_type is None else groups_by_type
    for kk in np.unique(keys):
        m = keys == kk
        for f in np.unique(fold):
            tr, te = m & (fold != f), m & (fold == f)
            if te.any() and tr.sum() > X.shape[1]:
                b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
                pred[te] = X[te] @ b
    return pred


def part_c(R, gen):
    from completion_a import boot_M
    from encompassing import hier_weights
    from mife.k10paper import kdata
    fog = kdata.fold_of_group()
    R = empirical_difficulty(R)
    R = R[np.isfinite(R.ED_task) & np.isfinite(R.ED_rule)].copy()
    gk = ["group_id", "config_id"]
    rows = []
    # (i) shared part, configuration x task rows; E = ED_task centred over the configuration's tasks
    tk = gk + ["task_key"]
    T = R.groupby(tk).agg(k=("k", "first"), po=("po", "mean"), q_B2=("q_B2", "mean"), q_H2=("q_H2", "mean"),
                          ED_task=("ED_task", "mean")).reset_index()
    for c in ("po", "q_B2", "q_H2", "ED_task"):
        T[c] = T[c] - T.groupby(gk)[c].transform("mean")
    T["w"] = hier_weights(T, "k", ["config_id", "task_key"])
    targets = {"shared": (T, ["ED_task"], None)}
    # (ii) within-configuration level, cell rows; E = ED_task and ED_rule centred within the configuration
    L = R[gk + ["task_key", "rule_id", "type_id", "k", "po", "q_B2", "q_H2", "ED_task", "ED_rule"]].copy()
    for c in ("po", "q_B2", "q_H2", "ED_task", "ED_rule"):
        L[c] = L[c] - L.groupby(gk)[c].transform("mean")
    L["cell"] = L.task_key.astype(str) + "|" + L.rule_id.astype(str)
    L["w"] = hier_weights(L, "k", ["config_id", "cell"])
    targets["within_config_level"] = (L, ["ED_task", "ED_rule"], "type_id")
    for name, (D, ecols, by) in targets.items():
        D = D.reset_index(drop=True)
        fold = D.group_id.map(fog).to_numpy()
        keys = None if by is None else pd.factorize(D[by])[0]
        y = D.po.to_numpy()
        preds = {}
        for p in ("B2", "H2"):
            preds[f"{p}c"] = lstsq_oof(D[[f"q_{p}"]].to_numpy(), y, fold, keys)
            preds[f"{p}+E"] = lstsq_oof(D[[f"q_{p}"] + ecols].to_numpy(), y, fold, keys)
        groups = sorted(D.group_id.unique())
        gi = D.group_id.map({g: i for i, g in enumerate(groups)}).to_numpy()
        S = np.zeros((len(groups), 4))
        for j, p in enumerate(("B2c", "H2c", "B2+E", "H2+E")):
            np.add.at(S[:, j], gi, D.w.to_numpy() * (preds[p] - y) ** 2)
        M = boot_M(groups)
        def share(W):
            T_ = W @ S
            with np.errstate(invalid="ignore", divide="ignore"):
                return 1 - (T_[:, 2] - T_[:, 3]) / (T_[:, 0] - T_[:, 1])
        def gap(W):
            T_ = W @ S
            return 1e3 * (T_[:, 0] - T_[:, 1])
        for metric, fn in (("overlap_share", share), ("gap_x1e3", gap)):
            pt, bt = fn(np.ones((1, len(groups))))[0], fn(M)
            bt = bt[np.isfinite(bt)]
            rows.append(dict(split="train", generator=gen, target=name, metric=metric, est=float(pt),
                             lo=float(np.quantile(bt, .025)), hi=float(np.quantile(bt, .975)), n_rows=len(D)))
    return rows


def run():
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    assert spec_ok(), "PRESPEC_task_extras.md changed since its sha256 was recorded"
    TABLES.mkdir(exist_ok=True)
    if SPLIT == "test":
        assert (TABLES / "partB_task_edge_train.csv").exists(), "run the TRAIN split first"
    b, c = [], []
    for gen in GENS:
        R = cells(gen)
        b += part_b(R, gen, SPLIT)
        if SPLIT == "train":
            c += part_c(R, gen)
        print(gen, "done", flush=True)
        del R
        gc.collect()
    pd.DataFrame(b).to_csv(TABLES / f"partB_task_edge_{SPLIT}.csv", index=False)
    if SPLIT == "train":
        pd.DataFrame(c).to_csv(TABLES / "partC_empirical_difficulty_train.csv", index=False)
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(b).round(2).to_string(index=False))
        if c:
            print(pd.DataFrame(c).round(3).to_string(index=False))


if __name__ == "__main__":
    run()
