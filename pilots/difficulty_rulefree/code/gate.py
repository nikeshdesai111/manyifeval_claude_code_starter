"""Reliability gate for awkwardness (draft difficulty TEST pre-spec, 9.5). Uses only rule-free responses; no outcomes.

    python pilots/difficulty_rulefree/code/gate.py          # after score.py for all three models

For each model: A_cont on the even and on the odd half of each task's 20 responses, z-scored within rule type with
the full-sample TRAIN constants, double-centred within each TRAIN pool's 3 tasks x 10 rules table (removing every
task and rule average), and correlated across halves (pooled and per type); full-length reliability by
Spearman-Brown. Awkwardness passes the gate in a model if the pooled full-length reliability is >= 0.70.
Writes results/difficulty/rulefree/reliability_gate.json and reliability_by_type.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mife.config import ROOT

SC = ROOT / "data" / "difficulty" / "rulefree" / "scores"
RES = ROOT / "results" / "difficulty" / "rulefree"
GATE = 0.70
MODELS = ("gemma2b", "llama", "gemma9b")


def zscore(df: pd.DataFrame, col: str, ref_col: str) -> pd.Series:
    ref = df[df.split == "train"].groupby("type_id")[ref_col].agg(["mean", "std"])
    mu, sd = df.type_id.map(ref["mean"]), df.type_id.map(ref["std"]).replace(0, np.nan)
    return ((df[col] - mu) / sd).fillna(0.0)


def double_center(df: pd.DataFrame, col: str) -> pd.Series:
    """Within each pool's table of 3 task levels x 10 rules: value - task mean - rule mean + grand mean."""
    g = df.groupby("seed_id")[col]
    tm = df.groupby(["seed_id", "task_id"])[col].transform("mean")
    rm = df.groupby(["seed_id", "rule_id"])[col].transform("mean")
    return df[col] - tm - rm + g.transform("mean")


def reliability(cells: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    c = cells[cells.split == "train"].copy()
    for h in ("a", "b"):
        c[f"z_{h}"] = zscore(c, f"dist_{h}", "dist")
        c[f"r_{h}"] = double_center(c, f"z_{h}")
    rows = []
    for ty, d in [("ALL", c)] + list(c.groupby("type_id")):
        ok = len(d) > 2 and d.r_a.std() > 0 and d.r_b.std() > 0
        r = float(np.corrcoef(d.r_a, d.r_b)[0, 1]) if ok else np.nan
        rows.append({"type_id": ty, "n_cells": len(d), "split_half_r": r,
                     "spearman_brown": 2 * r / (1 + r) if np.isfinite(r) else np.nan})
    tab = pd.DataFrame(rows)
    sb = float(tab.loc[tab.type_id == "ALL", "spearman_brown"].iloc[0])
    return {"split_half_r": float(tab.loc[tab.type_id == "ALL", "split_half_r"].iloc[0]), "spearman_brown": sb,
            "gate": GATE, "passes": bool(sb >= GATE), "n_train_cells": int(len(c))}, tab


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    out, tabs = {}, []
    for m in MODELS:
        f = SC / f"{m}_cells.parquet"
        if not f.exists():
            out[m] = "not scored"
            continue
        res, tab = reliability(pd.read_parquet(f))
        out[m] = res
        tabs.append(tab.assign(model=m))
    (RES / "reliability_gate.json").write_text(json.dumps(out, indent=1))
    if tabs:
        pd.concat(tabs).to_csv(RES / "reliability_by_type.csv", index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
