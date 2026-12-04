"""G6 support check (TRAIN only, descriptive; no predictor is read): size of the task x instruction effect at each
instruction count and its relation to the single-instruction pattern.

Cell = (task, exact instruction) at one k: mean violation over all prompts and responses at that k. Double-centred within
(pool, k): task mean over the pool's instructions and instruction mean over the pool's three tasks removed. (The T0
endpoint centres within a configuration, which is empty at k = 1; this cell-level centring is defined at every k.)
S_k   noise-free variance: product of the centred cell effects from response halves {0,1} and {2,3,4}.
rho   noise-corrected correlation of the k = 1 pattern with the pattern at k: mean(r_1 * r_k) / sqrt(S_1 * S_k)
      (different prompts, so the numerator needs no split).
Pool bootstrap, 1000 replicates, seed 20261203. Writes tables/explain_g6_support_train.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GENS = ("llama", "gemma2b", "gemma9b")
BANDS = {"k1": [1], "k2_4": [2, 3, 4], "k5_10": [5, 6, 7, 8, 9, 10]}

def centre(d, col):
    g = d.groupby(["group_id", "k"])[col].transform("mean")
    t = d.groupby(["group_id", "k", "task_key"])[col].transform("mean")
    r = d.groupby(["group_id", "k", "rule_id"])[col].transform("mean")
    return d[col] - t - r + g

def boot(P, f, rng, B=1000):
    pools = P.index.unique()
    M = P.groupby(level=0).sum()
    est = f(M.sum())
    idx = rng.integers(0, len(M), (B, len(M)))
    bs = np.array([f(M.iloc[i].sum()) for i in idx])
    return est, *np.nanpercentile(bs, [2.5, 97.5])

rows = []
for g in GENS:
    V = pd.read_parquet(ROOT / f"pilots/high_k/data/verification/{g}_train.parquet",
                        columns=["sample_index", "group_id", "task_key", "k", "rule_id", "type_id", "violated"])
    V["h"] = np.where(V.sample_index < 2, "a", "b")
    key = ["group_id", "task_key", "rule_id", "type_id", "k"]
    C = V.groupby(key + ["h"]).violated.mean().unstack("h").join(V.groupby(key).violated.mean().rename("f")).reset_index()
    for c in "abf":
        C["r" + c] = centre(C, c)
    C["ss"] = C.ra * C.rb
    one = C[C.k == 1].set_index(["task_key", "rule_id"])
    C["r1"] = one.rf.reindex(pd.MultiIndex.from_frame(C[["task_key", "rule_id"]])).values
    C["s1"] = one.ss.reindex(pd.MultiIndex.from_frame(C[["task_key", "rule_id"]])).values
    C["x"] = C.r1 * C.rf
    C["n"] = 1.0
    rng = np.random.default_rng(20261203)
    def emit(D, scope, kk):
        P = D.set_index("group_id")[["ss", "s1", "x", "n"]]
        S = boot(P, lambda m: m.ss / m.n, rng)
        R = boot(P, lambda m: (m.x / m.n) / np.sqrt(max(m.ss, 1e-12) / m.n * max(m.s1, 1e-12) / m.n) if m.ss > 0 and m.s1 > 0 else np.nan, rng)
        rows.append({"model": g, "scope": scope, "k": kk, "n_cells": len(D), "mean_violation": D.f.mean(),
                     "S": S[0], "S_lo": S[1], "S_hi": S[2], "rho_k1": R[0], "rho_lo": R[1], "rho_hi": R[2]})
    for k in range(1, 11):
        emit(C[C.k == k], "ALL", str(k))
    for ty, D in C.groupby("type_id"):
        for b, ks in BANDS.items():
            emit(D[D.k.isin(ks)], ty, b)
    print(g, "done", flush=True)
R = pd.DataFrame(rows)
R.to_csv(HERE / "tables" / "explain_g6_support_train.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 300):
    A = R[R.scope == "ALL"]
    for v in ("S", "rho_k1", "mean_violation"):
        print(v); print((A.pivot(index="k", columns="model", values=v)[list(GENS)].reindex([str(i) for i in range(1, 11)]) * (1000 if v == "S" else 1)).round(3).to_string())
    T = R[R.scope != "ALL"]
    print((T.pivot_table(index="scope", columns=["model", "k"], values="S") * 1000).round(1)[list(GENS)].to_string())
    print(T[T.k == "k5_10"].pivot(index="scope", columns="model", values="rho_k1")[list(GENS)].round(2).to_string())
