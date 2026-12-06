"""Registered families of PRESPEC_other_model: Holm-adjusted one-sided tests per model, from the tables written by
bf_other.py and bf_other_b2.py. Family A: the other model's state beats the text baseline. Family B: the generating
model's own state beats the other model's state. Twelve cells each for the registered trio (eleven for the table trio,
which has no task-instruction cell).   python pilots/behaviour_factors/bf_other_summary.py <train|test> [suffix]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
TB = HERE / "tables"
GENS = ["llama", "gemma2b", "gemma9b"]
split = sys.argv[1]; sfx = sys.argv[2] if len(sys.argv) > 2 else ""
r = pd.read_csv(TB / f"other_model_{split}{sfx}.csv")
r = r[r.role == "primary"]
if "pair" not in r: r["pair"] = "registered"
CELLS = [("eval1", "pooled NLL per response", "", "Evaluation 1: pooled NLL per response")]
CELLS += [("factor, overall (x1e3)", f, "", f"{n}: overall shift") for f, n in (("position", "position"), ("append", "appending"), ("companion", "companions"), ("task", "task"))]
CELLS += [("factor, corrected split (x1e3)", f, "task-general|", f"{n}: task-general") for f, n in (("position", "position"), ("append", "appending"), ("companion", "companions"))]
CELLS += [("factor, corrected split (x1e3)", f, "task-specific|", f"{n}: task-specific") for f, n in (("position", "position"), ("append", "appending"), ("companion", "companions"))]
FAM = {"A other beats text": "other_minus_text_advantage", "B own beats other": "own_minus_other_advantage"}
out = []
for pair in r.pair.unique():
    for fam, q in FAM.items():
        for g in GENS:
            rows = []
            for block, factor, pre, name in CELLS:
                x = r[(r.pair == pair) & (r.generator == g) & (r.block == block) & (r.factor == factor)]
                a = x[x.quantity == pre + q].iloc[0]
                sh = x[x.quantity == pre + "share_of_own_advantage_recovered_by_other"].iloc[0]
                rows.append(dict(cell=name, est=a.est, lo=a.lo, hi=a.hi, p=a.p_le0, floor=1e-4 if split == "test" else 5e-4, share=sh.est, share_lo=sh.lo, share_hi=sh.hi))
            if pair == "registered":
                f = TB / f"explain_b2_{split}_{'text_vs_other' if fam.startswith('A') else 'other_vs_own'}.csv"
                if f.exists():
                    b = pd.read_csv(f); b = b[(b.generator == g) & (b.support == "all_types") & (b.component == "persistent") & (b.quantity == "edge_x1e3")].iloc[0]
                    rows.append(dict(cell="task-instruction effect: context-averaged", est=b.est, lo=b.lo, hi=b.hi, p=b.p_le0, floor=5e-4, share=np.nan, share_lo=np.nan, share_hi=np.nan))
            d = pd.DataFrame(rows)
            p = np.maximum(d.p.values, d.floor.values); o = np.argsort(p)
            adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))); h = np.empty(len(p)); h[o] = np.minimum(adj, 1)
            d["p_holm"], d["holds"] = h, (d.est.values > 0) & (h < 0.05)
            d.insert(0, "generator", g); d.insert(0, "family", fam); d.insert(0, "pair", pair); d.insert(0, "split", split)
            out.append(d.drop(columns=["floor"]))
o = pd.concat(out, ignore_index=True)
o["n_models_holding"] = o.groupby(["pair", "family", "cell"]).holds.transform("sum")
o.to_csv(TB / f"other_model_summary_{split}{sfx}.csv", index=False)
o["v"] = o.est.round(3).astype(str) + " [" + o.lo.round(3).astype(str) + "," + o.hi.round(3).astype(str) + "] " + np.where(o.holds, "YES", "no")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 50)
print(o.pivot(index=["pair", "family", "cell"], columns="generator", values="v")[GENS].to_string())
