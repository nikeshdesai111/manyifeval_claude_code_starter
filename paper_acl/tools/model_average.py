#!/usr/bin/env python3
"""Equal-model averages with synchronized pool-bootstrap intervals (owner's request 2026-12-07; POST HOC, descriptive).

For a quantity q_m computed per model m (already normalised within the model where it is a share), the equal-model
average is (q_llama + q_gemma2b + q_gemma9b) / 3. Its interval is the 2.5th/97.5th percentile of that mean recomputed in
every pool resample, the SAME resample of the 22 held-out pools being used for the three models (draws saved by
derive_model_average_l1.py and derive_model_average_b2.py). Interval end points are never averaged. The average is a
description of these three models, not an estimate for a population of language models.

Checks: every per-model point estimate and interval recomputed from the draws equals the saved table the paper already
uses (paper_acl/derived/sens/tables/explain_l1_test_reweighted_derived.csv; paper_acl/derived/tables/explain_b2_test_tbl.csv).
Output: paper_acl/derived/avg/tables/model_average.csv (generator = 'mean' rows plus the per-model rows).
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AVG = ROOT / "paper_acl/derived/avg"
GENS = ["llama", "gemma2b", "gemma9b"]
rows = []


def ci(a):
    b = a[1:][np.isfinite(a[1:])]
    return float(a[0]), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def emit(source, scope, quantity, arrs, saved=None):
    for g, a in zip(GENS, arrs):
        e, lo, hi = ci(a)
        if saved is not None:
            s = saved(g)
            assert np.allclose([e, lo, hi], s, rtol=0, atol=1e-9), (scope, quantity, g, (e, lo, hi), s)
        rows.append(dict(source=source, scope=scope, quantity=quantity, generator=g, est=e, lo=lo, hi=hi))
    m = np.mean(arrs, axis=0)
    e, lo, hi = ci(m)
    assert abs(e - np.mean([a[0] for a in arrs])) < 1e-12
    rows.append(dict(source=source, scope=scope, quantity=quantity, generator="mean", est=e, lo=lo, hi=hi))


# ---------------------------------------------------------------- first decomposition (original lists, corrected weights)
Z = np.load(AVG / "draws_l1.npz")
S = pd.read_csv(ROOT / "paper_acl/derived/sens/tables/explain_l1_test_reweighted_derived.csv")
S = S[S.subset == "all"].set_index(["generator", "factor", "quantity"])
names = sorted({k.split("|", 2)[2] for k in Z.files if k != "pools"})
for f in ("position", "append", "companion"):
    for qn in names:
        if any(f"{g}|{f}|{qn}" not in Z.files for g in GENS):      # position-only quantities
            continue
        arrs = [Z[f"{g}|{f}|{qn}"] for g in GENS]
        emit("l1", f, qn, arrs, saved=lambda g, f=f, qn=qn: S.loc[(g, f, qn), ["est", "lo", "hi"]].values.astype(float))
    for p in ("B2", "H2", "B2+T", "H2+T"):        # total captured share on the common denominator = 1 - uncaptured
        if f"llama|{f}|uncaptured_of_total|{p}" in Z.files:
            emit("l1", f, f"captured_total_of_total|{p}", [1 - Z[f"{g}|{f}|uncaptured_of_total|{p}"] for g in GENS])
    # bars must add up: general + specific + uncaptured = 1 in every model and every resample
    for p in ("B2", "H2"):
        for g in GENS:
            t = sum(Z[f"{g}|{f}|{k}|{p}"] for k in ("captured_general_of_total", "captured_specific_of_total", "uncaptured_of_total"))
            assert np.allclose(t, 1, atol=1e-9), (f, p, g)
    for g in GENS:
        assert np.allclose(Z[f"{g}|{f}|share_of_signal_general"] + Z[f"{g}|{f}|share_of_signal_specific"], 1, atol=1e-9)

# ---------------------------------------------------------------- second decomposition (B2+T, H2+T)
Zb = np.load(AVG / "draws_b2.npz")
Sb = pd.read_csv(ROOT / "paper_acl/derived/tables/explain_b2_test_tbl.csv").set_index(["generator", "component", "quantity"])
for c in ("persistent", "context_dependent", "total", "count", "slot", "companions", "arrangement"):
    for qn in ("share_of_signal", "share_of_edge", "captured_B2_of_total", "captured_H2_of_total", "edge_x1e3"):
        arrs = [Zb[f"{g}|{c}|{qn}"] for g in GENS]
        emit("b2", c, qn, arrs, saved=lambda g, c=c, qn=qn: Sb.loc[(g, c, qn), ["est", "lo", "hi"]].values.astype(float))
for p in ("B2", "H2"):
    for g in GENS:
        assert np.allclose(Zb[f"{g}|persistent|captured_{p}_of_total"] + Zb[f"{g}|context_dependent|captured_{p}_of_total"],
                           Zb[f"{g}|total|captured_{p}_of_total"], atol=1e-9)
assert tuple(Z["pools"]) == tuple(Zb["pools"]), "the two analyses must resample the same 22 pools"
out = AVG / "tables"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "model_average.csv", index=False)
# ledger view: the paper's number macros are keyed by model, so the equal-model mean is written once under each model
# key (identical values); column 'statistic' says what the row is.
M = pd.DataFrame(rows); M = M[M.generator == "mean"].drop(columns="generator")
pd.concat([M.assign(generator=g, statistic="equal-model mean, synchronized pool bootstrap") for g in GENS]).to_csv(out / "model_average_ledger.csv", index=False)
print("wrote", len(rows), "rows; all per-model values reproduce the saved tables")
