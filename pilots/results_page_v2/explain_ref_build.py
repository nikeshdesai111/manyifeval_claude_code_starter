"""E0 of PLAN_factor_explanations_2026-12-04 (TRAIN only, exploratory): behavioural references from one- and
two-instruction lists, and their reliability. Only k = 1 and k = 2 responses are read; nothing from k >= 3.

Per pool and exact instruction A (rates pooled over the pool's three tasks; 5 responses per prompt):
  a(A)      violation rate alone (k = 1)
  first(A), last(A)   rate in two-instruction lists when A is in slot 1 / slot 2 (mean over its k = 2 companions)
  pi(A)  = last - first                 PLACEMENT sensitivity (last-slot vs first-slot vulnerability)
  v(A)   = (first + last) / 2 - a       LOAD sensitivity (cost of one more instruction for A)
Per ordered pair (A target, B companion):
  I(A,B) = mean over the two orders of rate(A | with B) - a(A)          interference of B with A
  O(A,B) = rate(A | B before A) - rate(A | B after A)                   order sensitivity
  d(B)   = mean over B's partners A of I(A,B)                           general DISRUPTIVENESS of B
Type level (instruction types; estimated from the OTHER folds' pools, so cross-fitted by pool):
  pi_t, v_t, d_t, and I_tt, O_tt per (target type, companion type) = pair mean shrunk towards the additive
  row + column value with weight n / (n + 6), n = number of pair instances.
Exact-level deviations (what the instruction does beyond its type, given which companion types it met):
  gI = I - I_tt,  gO = O - O_tt;   v_dev(A) = mean_B gI(A,B);  pi_dev(A) = mean_B gO(A,B);  d_dev(B) = mean_A gI(A,B)
  rI = gI - v_dev(A) - d_dev(B) + pool mean of gI     pair-specific COMPATIBILITY (double-centred within pool)
  rO = gO - pi_dev(A)                                 pair-specific ORDER sensitivity
Reliability: every quantity recomputed from responses {0,1} and {2,3,4}; Spearman-Brown 2r/(1+r) of the correlation
across instructions (or pairs) within instruction type. Gate (existing rule): >= 0.70, per model, type and quantity.
  MIFE_K10_SPLIT=train PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_ref_build.py
Writes results/k10_paper/explain/refs/{inst,pair,type}_<model>.parquet and tables/explain_ref_reliability_train.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_t0b as T0
from mife.k10paper import kdata
from mife.k10paper.ev.paths import SPLIT
assert SPLIT == "train"
REFS = HERE.parents[1] / "results/k10_paper/explain/refs"
REFS.mkdir(parents=True, exist_ok=True)
KAPPA = 6.0
lst = lambda o: list(o) if not isinstance(o, str) else (o.split("|") if "|" in o else list(eval(o)))
fog = kdata.fold_of_group()
P = kdata.prompts("train")
P = P[P.k <= 2][["prompt_id", "group_id", "task_key", "k", "ordered_rule_ids", "ordered_type_ids"]].copy()
P["rules"] = [lst(o) for o in P.ordered_rule_ids]
P["types"] = [lst(o) for o in P.ordered_type_ids]


def build(rate):
    """rate: Series indexed (prompt_id, rule_id) -> (inst, pair) frames with raw quantities."""
    one, two = [], []
    for pid, g, k, rules, types in zip(P.prompt_id, P.group_id, P.k, P.rules, P.types):
        if k == 1:
            one.append((g, rules[0], types[0], rate[(pid, rules[0])]))
        else:
            for s in (0, 1):
                two.append((g, rules[s], types[s], rules[1 - s], types[1 - s], s + 1, rate[(pid, rules[s])]))
    one = pd.DataFrame(one, columns=["group_id", "A", "tA", "y"]).groupby(["group_id", "A", "tA"]).y.mean().rename("a").reset_index()
    two = pd.DataFrame(two, columns=["group_id", "A", "tA", "B", "tB", "pos", "y"])
    pr = two.groupby(["group_id", "A", "tA", "B", "tB", "pos"]).y.mean().unstack("pos").rename(columns={1: "y_first", 2: "y_last"}).reset_index()
    pr = pr.merge(one, on=["group_id", "A", "tA"])
    pr["I"] = (pr.y_first + pr.y_last) / 2 - pr.a
    pr["O"] = pr.y_last - pr.y_first          # A last means B before A
    inst = pr.groupby(["group_id", "A", "tA"]).agg(a=("a", "first"), first=("y_first", "mean"), last=("y_last", "mean"), n_partners=("B", "nunique")).reset_index()
    inst["pi"] = inst["last"] - inst["first"]
    inst["v"] = (inst["first"] + inst["last"]) / 2 - inst.a
    d = pr.groupby(["group_id", "B"]).I.mean().rename("d").reset_index().rename(columns={"B": "A"})
    inst = inst.merge(d, on=["group_id", "A"], how="left")
    return inst, pr


def type_tables(pr, folds):
    """Cross-fitted type-level tables: for each fold, from pools of the other folds."""
    out = []
    for f in sorted(set(folds.values())):
        tr = pr[pr.group_id.map(folds) != f]
        row = {}
        for q in ("I", "O"):
            g = tr[q].mean()
            r, c = tr.groupby("tA")[q].mean(), tr.groupby("tB")[q].mean()
            cell = tr.groupby(["tA", "tB"])[q].agg(["mean", "size"])
            row[q] = (g, r, c, cell)
        types = sorted(set(pr.tA) | set(pr.tB))
        for ta in types:
            for tb in types:
                rec = {"fold": f, "tA": ta, "tB": tb}
                for q in ("I", "O"):
                    g, r, c, cell = row[q]
                    add = r.get(ta, g) + c.get(tb, g) - g
                    if (ta, tb) in cell.index:
                        m, n = cell.loc[(ta, tb), "mean"], cell.loc[(ta, tb), "size"]
                        val = (n * m + KAPPA * add) / (n + KAPPA)
                    else:
                        n, val = 0, add
                    rec[f"{q}_tt"], rec[f"{q}_add"], rec[f"n_{q}"] = val, add, n
                    rec[f"{q}_row"], rec[f"{q}_col"], rec[f"{q}_grand"] = r.get(ta, g), c.get(tb, g), g
                out.append(rec)
    return pd.DataFrame(out)


def deviations(inst, pr, TT, folds):
    pr = pr.copy()
    pr["fold"] = pr.group_id.map(folds)
    pr = pr.merge(TT[["fold", "tA", "tB", "I_tt", "O_tt"]], on=["fold", "tA", "tB"], how="left", validate="many_to_one")
    pr["gI"], pr["gO"] = pr.I - pr.I_tt, pr.O - pr.O_tt
    vd = pr.groupby(["group_id", "A"]).agg(v_dev=("gI", "mean"), pi_dev=("gO", "mean")).reset_index()
    dd = pr.groupby(["group_id", "B"]).gI.mean().rename("d_dev").reset_index()
    pr = pr.merge(vd, on=["group_id", "A"]).merge(dd, on=["group_id", "B"])
    pr["rI"] = pr.gI - pr.v_dev - pr.d_dev + pr.groupby("group_id").gI.transform("mean")
    pr["rO"] = pr.gO - pr.pi_dev
    inst = inst.merge(vd, on=["group_id", "A"]).merge(dd.rename(columns={"B": "A"}), on=["group_id", "A"], how="left")
    inst["fold"] = inst.group_id.map(folds)
    return inst, pr


sb = lambda r: 2 * r / (1 + r) if np.isfinite(r) else np.nan
def rel(a, b, by):
    """Spearman-Brown reliability of the within-type-centred values."""
    a, b = a - a.groupby(by).transform("mean"), b - b.groupby(by).transform("mean")
    ok = a.notna() & b.notna()
    return sb(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan, float((a[ok] * b[ok]).mean()) if ok.sum() else np.nan

rows = []
for gen in ("llama", "gemma2b", "gemma9b"):
    L = kdata.labels_prompt_rule(gen, "train")[["prompt_id", "rule_id", "v", "n"]]
    L = L[L.prompt_id.isin(set(P.prompt_id))]
    full = (L.v / L.n).set_axis(pd.MultiIndex.from_arrays([L.prompt_id, L.rule_id]))
    sr = T0.split_rates(gen, "train")
    sr = sr[sr.index.get_level_values(0).isin(set(P.prompt_id))]
    res = {}
    inst0, pr0 = build(full)
    TT = type_tables(pr0, fog)           # type tables from all responses, cross-fitted by pool
    for nm, rate in (("full", full), ("a", sr.po_a), ("b", sr.po_b)):
        i_, p_ = build(rate)
        res[nm] = deviations(i_, p_, TT, fog)
    inst, pr = res["full"]
    ia, ib = res["a"][0].set_index(["group_id", "A"]), res["b"][0].set_index(["group_id", "A"])
    pa, pb = res["a"][1].set_index(["group_id", "A", "B"]), res["b"][1].set_index(["group_id", "A", "B"])
    ki, kp = pd.MultiIndex.from_frame(inst[["group_id", "A"]]), pd.MultiIndex.from_frame(pr[["group_id", "A", "B"]])
    gate = {}
    for q, lab in (("a", "alone"), ("pi", "placement (raw)"), ("v", "load (raw)"), ("d", "disruptiveness (raw)"),
                   ("pi_dev", "placement, beyond type"), ("v_dev", "load, beyond type"), ("d_dev", "disruptiveness, beyond type")):
        A_, B_ = pd.Series(ia[q].reindex(ki).values), pd.Series(ib[q].reindex(ki).values)
        r_all, cov = rel(A_, B_, inst.tA.reset_index(drop=True))
        rows.append(dict(split="train", generator=gen, level="instruction", quantity=q, label=lab, type_id="ALL", n=len(inst), reliability=r_all, noise_free_var=cov, sd=float(inst[q].std())))
        for ty, idx in inst.groupby("tA").indices.items():
            r_, c_ = rel(A_.iloc[idx], B_.iloc[idx], pd.Series(0, index=A_.iloc[idx].index))
            rows.append(dict(split="train", generator=gen, level="instruction", quantity=q, label=lab, type_id=ty, n=len(idx), reliability=r_, noise_free_var=c_, sd=float(inst[q].iloc[idx].std())))
            gate[(q, ty)] = bool(np.isfinite(r_) and r_ >= 0.70)
    for q, lab in (("I", "interference (raw)"), ("O", "order (raw)"), ("gI", "interference, beyond type pair"), ("gO", "order, beyond type pair"),
                   ("rI", "pair-specific compatibility"), ("rO", "pair-specific order")):
        A_, B_ = pd.Series(pa[q].reindex(kp).values), pd.Series(pb[q].reindex(kp).values)
        r_all, cov = rel(A_, B_, pr.tA.reset_index(drop=True))
        rows.append(dict(split="train", generator=gen, level="pair", quantity=q, label=lab, type_id="ALL", n=len(pr), reliability=r_all, noise_free_var=cov, sd=float(pr[q].std())))
        for ty, idx in pr.groupby("tA").indices.items():
            r_, c_ = rel(A_.iloc[idx], B_.iloc[idx], pd.Series(0, index=A_.iloc[idx].index))
            rows.append(dict(split="train", generator=gen, level="pair", quantity=q, label=lab, type_id=ty, n=len(idx), reliability=r_, noise_free_var=c_, sd=float(pr[q].iloc[idx].std())))
            gate[(q, ty)] = bool(np.isfinite(r_) and r_ >= 0.70)
    for q in ("pi_dev", "v_dev", "d_dev"):
        inst["ok_" + q] = [gate[(q, t)] for t in inst.tA]
    for q in ("rI", "rO", "gI", "gO"):
        pr["ok_" + q] = [gate[(q, t)] for t in pr.tA]
    inst.to_parquet(REFS / f"inst_{gen}.parquet", index=False)
    pr.to_parquet(REFS / f"pair_{gen}.parquet", index=False)
    TT.to_parquet(REFS / f"type_{gen}.parquet", index=False)
    print(gen, "instructions", len(inst), "pairs", len(pr), flush=True)
R = pd.DataFrame(rows)
R.to_csv(HERE / "tables" / "explain_ref_reliability_train.csv", index=False)
A = R[R.type_id == "ALL"].pivot(index=["level", "label"], columns="generator", values="reliability")[["llama", "gemma2b", "gemma9b"]]
print(A.round(2).to_string())
T_ = R[R.type_id != "ALL"].assign(ok=lambda d: d.reliability >= 0.70).groupby(["label", "generator"]).ok.sum().unstack()[["llama", "gemma2b", "gemma9b"]]
print("types (of 15) passing the 0.70 gate:"); print(T_.to_string())
