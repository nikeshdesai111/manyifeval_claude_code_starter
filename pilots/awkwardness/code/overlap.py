"""Addendum to the awkwardness analysis (spec ../PRESPEC_awkwardness_overlap.md, exploratory).

Overlap share (awkwardness added to both B2 and H2), awkwardness's own value beyond each predictor, the measurable-type
scope (continuous variant), per-type estimates and a capital-word-frequency sign check. Reuses analysis.py for cells,
residuals, stacking, folds and weights, so every number is computed exactly as in the original analysis.

    cd ~/Documents/manyifeval_claude_code_starter
    for s in train test; do MIFE_K10_SPLIT=$s MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src \
        .venv/bin/python pilots/awkwardness/code/overlap.py; done
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

AWK = HERE.parent
TABLES = AWK / "tables"
VARIANTS = ("primary", "continuous", "cross")
NAMES = list(A.STACKS)
CAPWORD = "change_case:capital_word_frequency"


def spec_ok() -> bool:
    for name in ("PRESPEC_awkwardness", "PRESPEC_awkwardness_overlap"):
        rec = (AWK / f"{name}.sha256").read_text().split()[0]
        if hashlib.sha256((AWK / f"{name}.md").read_bytes()).hexdigest() != rec:
            return False
    return True


def tables_for(D: pd.DataFrame) -> dict:
    from mife.k10paper.ev.stats import group_table
    D = D.copy()
    for p in NAMES:
        D[f"se_{p}"] = (D[f"d_{p}"] - D.r_obs) ** 2
    return group_table(D, [f"se_{p}" for p in NAMES], ["k"], ["config_id", "cell"])


EXPR = {
    "overlap_share": lambda m: 1 - A.kmean(m["se_B2+A"] - m["se_H2+A"]) / A.kmean(m["se_B2c"] - m["se_H2c"]),
    "original_share": lambda m: 1 - A.kmean(m["se_B2+A"] - m["se_H2c"]) / A.kmean(m["se_B2c"] - m["se_H2c"]),
    "gap_x1e3": lambda m: 1e3 * A.kmean(m["se_B2c"] - m["se_H2c"]),
    "gap_both_x1e3": lambda m: 1e3 * A.kmean(m["se_B2+A"] - m["se_H2+A"]),
    "A_beyond_B2_x1e3": lambda m: 1e3 * A.kmean(m["se_B2c"] - m["se_B2+A"]),
    "A_beyond_H2_x1e3": lambda m: 1e3 * A.kmean(m["se_H2c"] - m["se_H2+A"]),
}


def pooled(D, boot, gen, split, variant):
    from mife.k10paper.ev.stats import estimate
    tabs = tables_for(D)
    rows = []
    for name, fn in EXPR.items():
        r = estimate(tabs, boot, fn, with_loo=False)
        rows.append({"split": split, "generator": gen, "variant": variant, "metric": name, "est": r["est"],
                     "lo": r["lo"], "hi": r["hi"], "n_boot_valid": r["n_boot_valid"], "n_cells": len(D),
                     "n_pools": D.group_id.nunique()})
    return rows


def per_type(D, gen, split, variant):
    from mife.k10paper.ev.stats import Boot, macro
    rows = []
    for ty, d in D.groupby("type_id"):
        tabs = tables_for(d)
        b = Boot(sorted(d.group_id.unique()), b=1)
        row = {"split": split, "generator": gen, "variant": variant, "type_id": ty, "n_cells": len(d)}
        for name in ("gap_x1e3", "overlap_share", "A_beyond_H2_x1e3", "A_beyond_B2_x1e3"):
            with np.errstate(invalid="ignore", divide="ignore"):
                row[name] = float(np.ravel(macro(tabs, b, EXPR[name], "point"))[0])
        rows.append(row)
    return rows


def capword_check(D, gen, split, rel_of_rule, CO):
    d = D[D.type_id == CAPWORD].copy()
    d["relation"] = d.rule_id.map(rel_of_rule)
    rows = []
    for rel, g in [("all", d)] + list(d.groupby("relation")):
        c = lambda x, y: float(np.corrcoef(g[x], g[y])[0, 1]) if g[x].std() > 0 and g[y].std() > 0 else np.nan
        rows.append({"split": split, "generator": gen, "relation": rel, "n_cells": len(g),
                     "corr_A_obs": c("r_A", "r_obs"), "corr_A_B2": c("r_A", "r_B2"), "corr_A_H2": c("r_A", "r_H2"),
                     "corr_obs_H2": c("r_obs", "r_H2")})
    if CO is not None:
        for stack in ("B2c", "H2c", "B2+A", "H2+A"):
            r = CO[(CO["generator"] == gen) & (CO["variant"] == "primary") & (CO["stack"] == stack) & (CO["type_id"] == CAPWORD)]
            rows.append({"split": split, "generator": gen, "relation": f"coef_{stack}",
                         **{k: float(v) for k, v in r.iloc[0].items() if k.startswith("beta_")}})
    return rows


def relations() -> dict:
    from mife.config import ROOT
    out = {}
    for l in (ROOT / "pilots" / "high_k" / "data" / "inputs" / "pools.jsonl").open():
        for r in json.loads(l)["rules"]:
            if r["type_id"] == CAPWORD:
                out[r["rule_id"]] = r["kwargs"]["capital_relation"]
    return out


def run() -> None:
    from mife.k10paper import kdata
    from mife.k10paper.ev import matches
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    from mife.k10paper.ev.stats import Boot
    assert spec_ok(), "a spec file changed since its sha256 was recorded"
    if SPLIT == "test":
        assert (TABLES / "awk_overlap_train.csv").exists(), "run the TRAIN split first"
    CO = pd.read_csv(TABLES / "awk_coefs_train.csv")
    cells_tp = A.cells_from_pairs(matches.load("task_pairs"))
    cells = A.load_cells(GENS)
    fog = kdata.fold_of_group()
    rel = relations()
    saved = pd.read_csv(TABLES / f"awk_scores_{SPLIT}.csv")
    po, pt, cw = [], [], []
    for gen in GENS:
        Awk = A.awk_table(cells, gen)
        R = A.cell_rates(gen, cells_tp)
        boot = Boot(sorted(R.group_id.unique()))
        for variant in VARIANTS:
            D = A.residual_table(R, Awk, variant)
            D = A.stack_oof(D, fog) if SPLIT == "train" else A.stack_apply(D, CO, gen, variant)
            rows = pooled(D, boot, gen, SPLIT, variant)
            orig = next(r for r in rows if r["metric"] == "original_share")["est"]
            ref = saved[(saved.generator == gen) & (saved.variant == variant) & (saved.metric == "b_share_explained")].est.iloc[0]
            assert abs(orig - ref) < 1e-9, f"{gen} {variant}: original share {orig} != saved {ref}"
            po += rows
            pt += per_type(D, gen, SPLIT, variant)
            if variant == "primary":
                cw += capword_check(D, gen, SPLIT, rel, CO)
            del D
            gc.collect()
        print(gen, "done", flush=True)
        del R
        gc.collect()
    PO, PT, CW = pd.DataFrame(po), pd.DataFrame(pt), pd.DataFrame(cw)
    PO.to_csv(TABLES / f"awk_overlap_{SPLIT}.csv", index=False)
    PT.to_csv(TABLES / f"awk_overlap_by_type_{SPLIT}.csv", index=False)
    CW.to_csv(TABLES / f"awk_capword_check_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(PO[["generator", "variant", "metric", "est", "lo", "hi"]].round(3).to_string(index=False))
        print(CW.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
