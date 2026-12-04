"""Feasibility check for a residual "instruction adaptability" feature (TRAIN only; FEATURES ONLY: no multi-instruction
outcome, label or prediction is read). Exploratory diagnostic for the analysis plan of 2026-12-04, not a result.

Per model and instruction type, on the within-pool contrast (each feature centred within pool and exact instruction):
  viol1      mean single-instruction violation rate (5 responses)
  natviol    mean violation rate of the exact instruction's checker on the 20 instruction-free responses
  sd_nv      within-pool SD of that natural violation rate
  r_nv_N     correlation of natural violation rate with natural propensity
  R2cv       pool-cross-fitted R2 of single-instruction violation rate from natural length, organisation, propensity,
             natural violation rate and natural distance (ridge, penalty 5% of the mean feature variance x n)
  rel_raw / rel_resid / rel_change   Spearman-Brown reliability (2 vs 3 responses) of the raw rate, of the residual
             (observed minus cross-fitted expected), and of the change score (natural minus single-instruction rate)
  MIFE_K10_SPLIT=train PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_adapt_feasibility.py
Writes tables/explain_adapt_feasibility_train.csv.
"""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from mife.k10paper import kdata
from mife.k10paper.ev.paths import SPLIT
assert SPLIT == "train"
ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "results/k10_paper/explain/features"
fog = kdata.fold_of_group()
sb = lambda r: 2 * r / (1 + r) if np.isfinite(r) else np.nan
cor = lambda a, b: np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
rows = []
for g in ("llama", "gemma2b", "gemma9b"):
    S, C, Tk = (pd.read_parquet(F / f"{n}_{g}.parquet") for n in ("g2_cell", "t1_cell", "t1_task"))
    A = pd.read_parquet(ROOT / f"pilots/awkwardness/data/scores/{g}_cells.parquet")[["task_key", "rule_id", "n", "passes", "dist", "passes_a", "n_a", "passes_b", "n_b"]]
    for d in (S, C, Tk, A):
        d["task_key"] = d.task_key.astype(int)
    D = S.merge(C[["task_key", "rule_id", "N", "dir"]], on=["task_key", "rule_id"], how="left").merge(A, on=["task_key", "rule_id"], how="left") \
         .merge(Tk[["task_key", "L", "F1", "F2", "F3"]], on="task_key", how="left")
    D["nv"], D["nv_a"], D["nv_b"] = 1 - D.passes / D.n, 1 - D.passes_a / D.n_a, 1 - D.passes_b / D.n_b
    D["fold"], D["Ld"], D["Nd"] = D.group_id.map(fog), D.L * D.dir, D.N * D.dir
    for ty, d in D.groupby("type_id"):
        d = d.copy()
        cen = lambda c: (d[c] - d.groupby(["group_id", "rule_id"])[c].transform("mean")).values
        X = [c for c in ("Ld", "F1", "F2", "F3", "Nd", "nv", "dist") if d[c].notna().all() and d[c].std() > 1e-9]
        y, ya, yb = cen("s_rate"), cen("s_rate_a"), cen("s_rate_b")
        Z = np.column_stack([cen(c) for c in X])
        pred = np.zeros(len(d))
        for f in sorted(d.fold.unique()):
            tr = (d.fold != f).values
            lam = np.eye(Z.shape[1]) * Z[tr].var(0).mean() * tr.sum() * 0.05
            pred[~tr] = Z[~tr] @ np.linalg.solve(Z[tr].T @ Z[tr] + lam, Z[tr].T @ y[tr])
        rows.append(dict(split="train", generator=g, type_id=ty, n_cells=len(d), viol1=d.s_rate.mean(), natviol=d.nv.mean(), sd_nv=cen("nv").std(),
                         r_nv_N=cor(cen("nv"), cen("Nd")) if "Nd" in X and "nv" in X else np.nan,
                         R2cv=1 - ((y - pred) ** 2).mean() / (y ** 2).mean() if y.std() > 0 else np.nan,
                         rel_raw=sb(cor(ya, yb)), rel_resid=sb(cor(ya - pred, yb - pred)), rel_change=sb(cor(cen("nv_a") - ya, cen("nv_b") - yb))))
R = pd.DataFrame(rows)
for g, d in R.groupby("generator", sort=False):
    w = d.n_cells / d.n_cells.sum()
    rows.append(dict(split="train", generator=g, type_id="ALL (cell-weighted)", n_cells=int(d.n_cells.sum()),
                     **{c: float((d[c].fillna(0) * w).sum()) for c in ("R2cv", "rel_raw", "rel_resid", "rel_change")},
                     natviol=float((d.natviol * w).sum()), viol1=float((d.viol1 * w).sum())))
    rows.append(dict(split="train", generator=g, type_id="types with natural violation >= 0.95", n_cells=int(d[d.natviol >= 0.95].n_cells.sum()), viol1=float((d.natviol >= 0.95).sum())))
pd.DataFrame(rows).to_csv(Path(__file__).resolve().parent / "tables" / "explain_adapt_feasibility_train.csv", index=False)
print(pd.DataFrame(rows).tail(12).round(2).to_string())
