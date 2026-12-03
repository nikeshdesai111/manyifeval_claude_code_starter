"""Reliability gate for awkwardness (draft difficulty TEST pre-spec, 9.5). Uses only rule-free responses; no outcomes.

    python pilots/difficulty_rulefree/code/gate.py          # after score.py for all three models

For each model: A_cont on the even and on the odd half of each task's 20 responses, z-scored within rule type with
the full-sample TRAIN constants, double-centred within each TRAIN pool's 3 tasks x 10 rules table (removing every
task and rule average), and correlated across halves (pooled and per type); full-length reliability by
Spearman-Brown. Awkwardness passes the gate in a model if the pooled full-length reliability is >= 0.70 and at least
60 TRAIN rule instances are not at floor.

Floor rules (owner sign-off 2026-12-03, DRAFT_AWKWARDNESS_DISTANCE_GATE_SIGNOFF_2026-12-03.md):
  F1 a rule instance is at floor if its full-sample A_cont is exactly equal across its pool's three tasks;
  F2 floor instances get double-centred awkwardness 0 (here: they are left out of the split-half correlation, since
     their constant row would otherwise copy the other rules' task deviations into both halves);
  F4 a type is measurable if at most half of its TRAIN rule instances are at floor (robustness variant only).
Writes results/difficulty/rulefree/reliability_gate.json, reliability_by_type.csv and floor_by_type.csv.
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
MIN_NONFLOOR = 60      # TRAIN rule instances (sign-off 2026-12-03)
MEASURABLE_MAX_FLOOR = 0.5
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


def floor_flags(cells: pd.DataFrame, col: str = "dist") -> pd.Series:
    """F1: True for every cell of a (pool, rule) instance whose full-sample A_cont is identical across its tasks."""
    g = cells.groupby(["seed_id", "rule_id"])[col]
    return (g.transform("max") - g.transform("min")).abs() <= 1e-12


def floor_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Per type: TRAIN rule instances, share at floor, measurable (F4)."""
    c = cells[cells.split == "train"].assign(_floor=floor_flags(cells[cells.split == "train"]))
    inst = c.drop_duplicates(["seed_id", "rule_id"])
    t = inst.groupby("type_id").agg(instances=("_floor", "size"), floor_share=("_floor", "mean")).reset_index()
    t["measurable"] = t.floor_share <= MEASURABLE_MAX_FLOOR
    return t


def awkwardness_residual(cells: pd.DataFrame, col: str, ref_col: str = "dist") -> pd.Series:
    """z-score within type (TRAIN constants), double-centre within pool, and set floor instances to 0 (F2). The
    residual every awkwardness analysis uses."""
    z = cells.assign(_z=zscore(cells, col, ref_col))
    r = double_center(z, "_z")
    return r.where(~floor_flags(cells), 0.0)


def reliability(cells: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    c = cells[cells.split == "train"].copy()
    c["floor"] = floor_flags(c)
    for h in ("a", "b"):
        c[f"r_{h}"] = awkwardness_residual(c, f"dist_{h}")
    nf = c[~c.floor]
    rows = []
    for ty, d in [("ALL", nf)] + list(nf.groupby("type_id")):
        ok = len(d) > 2 and d.r_a.std() > 0 and d.r_b.std() > 0
        r = float(np.corrcoef(d.r_a, d.r_b)[0, 1]) if ok else np.nan
        rows.append({"type_id": ty, "n_cells": len(d), "split_half_r": r,
                     "spearman_brown": 2 * r / (1 + r) if np.isfinite(r) else np.nan})
    tab = pd.DataFrame(rows)
    sb = float(tab.loc[tab.type_id == "ALL", "spearman_brown"].iloc[0])
    n_nf = int(nf.drop_duplicates(["seed_id", "rule_id"]).shape[0])
    enough = n_nf >= MIN_NONFLOOR
    return {"split_half_r": float(tab.loc[tab.type_id == "ALL", "split_half_r"].iloc[0]), "spearman_brown": sb,
            "gate": GATE, "min_nonfloor_instances": MIN_NONFLOOR, "nonfloor_train_instances": n_nf,
            "train_instances": int(c.drop_duplicates(["seed_id", "rule_id"]).shape[0]),
            "passes": bool(enough and np.isfinite(sb) and sb >= GATE),
            "reason": "ok" if enough else "fewer non-floor instances than the minimum: not measurable",
            "n_train_cells": int(len(c))}, tab


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    out, tabs, floors = {}, [], []
    for m in MODELS:
        f = SC / f"{m}_cells.parquet"
        if not f.exists():
            out[m] = "not scored"
            continue
        cells = pd.read_parquet(f)
        res, tab = reliability(cells)
        out[m] = res
        tabs.append(tab.assign(model=m))
        floors.append(floor_table(cells).assign(model=m))
    (RES / "reliability_gate.json").write_text(json.dumps(out, indent=1))
    if tabs:
        pd.concat(tabs).to_csv(RES / "reliability_by_type.csv", index=False)
        pd.concat(floors).to_csv(RES / "floor_by_type.csv", index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
