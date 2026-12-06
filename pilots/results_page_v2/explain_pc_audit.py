"""Audit for PLAN_position_companions_2026-12-05 (TRAIN only; design, coverage and measurement reliability; no
predictor is scored and nothing is fitted).

A. Task-specific positional references. For each (pool, task, exact instruction) and a source set of list lengths:
     ends   violation rate in the last slot minus the first slot (mean of the per-k differences)
     slope  slope of the violation rate on the relative slot (slot-1)/(k-1), rate and slot centred within k
   each as the TASK-DEPENDENT part (centred over the pool's three tasks) and the TASK-AVERAGED part (mean over tasks,
   centred within instruction type). Reliability: responses {0,1} vs {2,3,4}, Spearman-Brown 2r/(1+r); the projection to
   20 responses per prompt is the Spearman-Brown prophecy 4R/(1+3R). Noise-free SD = sqrt(covariance of the halves).
B. Exact-pair companion reference at k = 2: D(A; B, C) = rate(A | with B) - rate(A | with C), both orders, as measured
   for the swaps that exist on TRAIN (each instruction's two k = 2 partners); task-averaged and per task; raw, centred
   within target type, and beyond the cross-fitted type-pair table (refs/pair_<model>.parquet).
C. Companion-swap design at k >= 3: type combinations, pools per combination, parameter status, and the two-instruction
   lists that would have to be generated for every swap to have both exact-pair references.
D. Instruction types: pools, exclusive family, parameters, distinct instances.
  MIFE_K10_SPLIT=train PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_pc_audit.py
Writes tables/explain_pc_audit_{position_ref,companion_ref,companion_design,types}_train.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_t0b as T0
from mife.k10paper import kdata
from mife.k10paper.ev.matches import load
from mife.k10paper.ev.paths import SPLIT
assert SPLIT == "train", "TRAIN only"
GENS = ("llama", "gemma2b", "gemma9b")
TB = HERE / "tables"
sb = lambda r: 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan
proph = lambda R, m=4: m * R / (1 + (m - 1) * R) if np.isfinite(R) else np.nan

R = kdata.prompt_rules("train")[["prompt_id", "position", "k", "rule_id", "type_id", "group_id", "task_key", "kwargs_json", "rule_text"]]

# ---------------------------------------------------------------- D. instruction types
U = R.drop_duplicates(["group_id", "rule_id"])
FAM = {"change_case": "case (one per pool)", "length_constraints": "length (one per pool)"}
rows = []
for t, g in U.groupby("type_id"):
    kw = g.kwargs_json.map(json.loads)
    keys = sorted({k for d in kw for k in d})
    fam = FAM.get(t.split(":")[0], "keyword count (one per pool)" if t in ("keywords:existence", "keywords:frequency") else "core (every pool)")
    rows.append(dict(split="train", type_id=t, pools=len(g), family=fam, parameters=", ".join(keys) if keys else "none",
                     distinct_instances=g.rule_text.nunique()))
pd.DataFrame(rows).to_csv(TB / "explain_pc_audit_types_train.csv", index=False)
PARAM = {r["type_id"]: r["parameters"] != "none" for r in rows}

# ---------------------------------------------------------------- C. companion-swap design
C = load("companion_pairs")
C3 = C[C.k >= 3].drop_duplicates(["cmp_id"]) if False else C[C.k >= 3]
S = C3.drop_duplicates(["group_id", "rule_id", "comp_a", "comp_b"])       # exact swaps (target, companion pair) per pool
lo = np.where(S.comp_a_type < S.comp_b_type, S.comp_a_type, S.comp_b_type)
hi = np.where(S.comp_a_type < S.comp_b_type, S.comp_b_type, S.comp_a_type)
S = S.assign(combo=S.type_id + " | " + lo + " ~ " + hi)
npool = S.groupby("combo").group_id.nunique()
C3 = C3.assign(combo=C3.type_id + " | " + np.where(C3.comp_a_type < C3.comp_b_type, C3.comp_a_type, C3.comp_b_type) + " ~ " + np.where(C3.comp_a_type < C3.comp_b_type, C3.comp_b_type, C3.comp_a_type))
C3["pools_combo"] = C3.combo.map(npool)
pt, pa, pb = C3.type_id.map(PARAM), C3.comp_a_type.map(PARAM), C3.comp_b_type.map(PARAM)
need = pd.concat([S[["group_id", "rule_id", "comp_a"]].rename(columns={"comp_a": "c"}), S[["group_id", "rule_id", "comp_b"]].rename(columns={"comp_b": "c"})])
need["pair"] = [g + "|" + "~".join(sorted((a, b))) for g, a, b in zip(need.group_id, need.rule_id, need.c)]
P2 = kdata.prompts("train"); P2 = P2[P2.k == 2]
have = {g + "|" + "~".join(sorted(map(str, o))) for g, o in zip(P2.group_id, P2.ordered_rule_ids)}
needed = set(need.pair)
miss = needed - have
des = [("companion swap rows, k >= 3", len(C3)), ("exact swaps (target, companion pair) per pool, total", len(S)),
       ("type combinations (target type | unordered companion types)", S.combo.nunique()),
       ("pools per type combination, median", float(npool.median())), ("type combinations with >= 10 pools", int((npool >= 10).sum())),
       ("share of swap rows in type combinations with >= 10 pools", float((C3.pools_combo >= 10).mean())),
       ("share of swap rows in type combinations with >= 20 pools", float((C3.pools_combo >= 20).mean())),
       ("share of swap rows: target and both companions have no parameter", float((~pt & ~pa & ~pb).mean())),
       ("share of swap rows: target has a parameter", float(pt.mean())),
       ("share of swap rows: at least one swapped companion has a parameter", float((pa | pb).mean())),
       ("share of swap rows: both swapped companions have a parameter", float((pa & pb).mean())),
       ("unordered exact pairs needed as k = 2 references (all pools)", len(needed)),
       ("of these, k = 2 lists already generated", len(needed & have)), ("of these, missing", len(miss)),
       ("missing prompts (pairs x 2 orders x 3 tasks)", len(miss) * 6),
       ("responses to generate per model at 5 per prompt, missing lists only", len(miss) * 6 * 5),
       ("responses to generate per model for 20 per prompt on all needed k = 2 lists", len(needed) * 6 * 20 - len(needed & have) * 6 * 5),
       ("responses to generate per model for 20 per prompt on all k = 1 prompts (top-up)", 1500 * 15)]
pd.DataFrame(des, columns=["quantity", "value"]).assign(split="train").to_csv(TB / "explain_pc_audit_companion_design_train.csv", index=False)
print(pd.DataFrame(des, columns=["quantity", "value"]).to_string())

# ---------------------------------------------------------------- A / B. reliabilities
def rel(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 4 or a.std() == 0 or b.std() == 0:
        return np.nan, np.nan, int(ok.sum())
    return sb(np.corrcoef(a, b)[0, 1]), float(np.mean((a - a.mean()) * (b - b.mean()))), int(ok.sum())

SOURCES = {"k = 2": (2, 2), "k = 3": (3, 3), "k = 2-3": (2, 3), "k = 2-4": (2, 4), "k = 2-5": (2, 5), "k = 5-10": (5, 10), "k = 2-10 (all)": (2, 10)}
Rk = R[R.k >= 2].copy()
Rk["u"] = (Rk.position - 1) / (Rk.k - 1) - 0.5
CELL = ["group_id", "task_key", "rule_id"]
prow, crow = [], []
pairs_k2 = None
for gen in GENS:
    sr = T0.split_rates(gen, "train")
    key = pd.MultiIndex.from_arrays([Rk.prompt_id, Rk.rule_id])
    D = Rk.assign(ya=sr.po_a.reindex(key).values, yb=sr.po_b.reindex(key).values)
    assert D.ya.notna().all() and D.yb.notna().all()
    for src, (k0, k1) in SOURCES.items():
        d = D[(D.k >= k0) & (D.k <= k1)]
        est = {}
        for h in ("ya", "yb"):
            e = d[d.position.isin([1])].groupby(CELL + ["k"])[h].mean().rename("f").to_frame().join(
                d[d.position == d.k].groupby(CELL + ["k"])[h].mean().rename("l"))
            ends = (e.l - e.f).groupby(level=[0, 1, 2]).mean()
            yc = d[h] - d.groupby(CELL + ["k"])[h].transform("mean")
            uc = d.u - d.groupby(CELL + ["k"]).u.transform("mean")
            g = pd.DataFrame({"n": yc * uc, "dn": uc * uc}).groupby([d[c] for c in CELL]).sum()
            est[h] = pd.DataFrame({"ends": ends, "slope": g.n / g.dn})
        n_end = d[d.position == 1].groupby(CELL).size().mean() * 5
        ty = d.drop_duplicates(CELL).set_index(CELL).type_id
        for q in ("ends", "slope"):
            a, b = est["ya"][q], est["yb"][q].reindex(est["ya"].index)
            gr = [a.index.get_level_values(0), a.index.get_level_values(2)]
            for comp in ("task-dependent", "task-averaged"):
                if comp == "task-dependent":
                    aa, bb = a - a.groupby(gr).transform("mean"), b - b.groupby(gr).transform("mean")
                else:
                    aa, bb = a.groupby(gr).mean(), b.groupby(gr).mean()
                    t = ty.groupby(level=[0, 2]).first().reindex(aa.index)
                    aa, bb = aa - aa.groupby(t.values).transform("mean"), bb - bb.groupby(t.values).transform("mean")
                r5, cov, n = rel(aa.values, bb.values)
                prow.append(dict(split="train", generator=gen, source=src, estimator=q, component=comp, n_cells=n,
                                 responses_per_endpoint=float(n_end), reliability_5=r5, reliability_20_projected=proph(r5),
                                 noise_free_sd=float(np.sqrt(cov)) if np.isfinite(cov) and cov > 0 else 0.0))
        print(gen, src, "done", flush=True)
    # B. exact-pair companion reference at k = 2
    d2 = D[D.k == 2].copy()
    P2r = d2.merge(d2[["prompt_id", "rule_id", "type_id"]].rename(columns={"rule_id": "comp", "type_id": "comp_type"}), on="prompt_id")
    P2r = P2r[P2r.rule_id != P2r.comp]
    m = P2r.groupby(CELL + ["type_id", "comp", "comp_type"])[["ya", "yb"]].mean().reset_index()   # both orders
    TT = pd.read_parquet(HERE.parents[1] / "results/k10_paper/explain/refs" / f"pair_{gen}.parquet")[["group_id", "A", "B", "I_tt"]]
    m = m.merge(TT.rename(columns={"A": "rule_id", "B": "comp"}), on=["group_id", "rule_id", "comp"], how="left", validate="many_to_one")
    m = m.sort_values(CELL + ["comp"])
    f, l = m.groupby(CELL).nth(0).set_index(CELL), m.groupby(CELL).nth(1).set_index(CELL)
    assert (m.groupby(CELL).size() == 2).all()
    Dp = pd.DataFrame({"a": f.ya - l.ya, "b": f.yb - l.yb, "tt": f.I_tt - l.I_tt, "type_id": f.type_id})
    gr = [Dp.index.get_level_values(0), Dp.index.get_level_values(2)]
    for comp in ("task-averaged", "task-dependent"):
        if comp == "task-averaged":
            A_ = Dp.groupby(gr).agg(a=("a", "mean"), b=("b", "mean"), tt=("tt", "mean"), type_id=("type_id", "first"))
        else:
            A_ = Dp.assign(a=Dp.a - Dp.groupby(gr).a.transform("mean"), b=Dp.b - Dp.groupby(gr).b.transform("mean"), tt=0.0)
        for lab, (x, y) in {"raw": (A_.a, A_.b), "within target type": (A_.a - A_.groupby("type_id").a.transform("mean"), A_.b - A_.groupby("type_id").b.transform("mean")),
                            "beyond the type-pair table": (A_.a - A_.tt, A_.b - A_.tt)}.items():
            if comp == "task-dependent" and lab != "raw":
                continue
            r5, cov, n = rel(x.values, y.values)
            crow.append(dict(split="train", generator=gen, component=comp, version=lab, n_swaps=n,
                             responses_per_side=30 if comp == "task-averaged" else 10, reliability_5=r5,
                             reliability_20_projected=proph(r5), noise_free_sd=float(np.sqrt(cov)) if np.isfinite(cov) and cov > 0 else 0.0))
    del sr, D
    pd.DataFrame(prow).to_csv(TB / "explain_pc_audit_position_ref_train.csv", index=False)
    pd.DataFrame(crow).to_csv(TB / "explain_pc_audit_companion_ref_train.csv", index=False)
pd.set_option("display.width", 250)
Pp = pd.DataFrame(prow)
for q in ("reliability_5", "reliability_20_projected", "noise_free_sd"):
    print(q); print(Pp.pivot_table(index=["component", "estimator", "source"], columns="generator", values=q, sort=False)[list(GENS)].round(3).to_string())
print(pd.DataFrame(crow).round(3).to_string())
