"""Decision rules of PRESPEC_position_explanations, section 3: the five primary statements per model with the Holm
adjustment across the five, the side conditions, and the labels. Reads result tables only (no data).
  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_pos_spec_summary.py <train|test> [suffix]
train: the out-of-fold tables (explain_l1_train.csv, explain_p12_train.csv, explain_org_train.csv).
test : the held-out tables written by the guarded runs. suffix: '' (original chains), '_alllists', '_convcheck'.
Writes tables/explain_pos_spec_summary_<split><suffix>.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
TB = Path(__file__).resolve().parent / "tables"
split = sys.argv[1]
sfx = sys.argv[2] if len(sys.argv) > 2 else ""
GENS = ["llama", "gemma2b", "gemma9b"]
L1 = pd.read_csv(TB / f"explain_l1_{split}{sfx}.csv")
P12 = pd.read_csv(TB / f"explain_p12_{split}{sfx}.csv")
ORG = pd.read_csv(TB / f"explain_org_{split}{sfx.replace('_convcheck', '')}.csv")   # S5 involves no predictor head


def l1(g, q):
    return L1[(L1.generator == g) & (L1.factor == "position") & (L1.subset == "all") & (L1.quantity == q)].iloc[0]


def p12(g, q):
    return P12[(P12.generator == g) & (P12.support == "k>=5") & (P12.quantity == q)].iloc[0]


rows = []
for g in GENS:
    s1, s2 = l1(g, "advantage_specific_x1e3|tbl"), l1(g, "sens_avgpath_specific_x1e3|ti")
    s3, s3t, s3p = (p12(g, f"{a}_beyond_level_specific_x1e3|V+F") for a in ("closed", "text_gain", "probe_gain"))
    s4, s4a, s4p = p12(g, "closed_specific_x1e3|R"), p12(g, "alone_captured_specific|R"), p12(g, "probe_gain_specific_x1e3|R")
    o = ORG[(ORG.generator == g) & (ORG.instruction == "bullet list") & (ORG.analysis == "slope adjusted for starting risk") & (ORG.feature == "F2") & (ORG.measure == "overall_slope")].iloc[0]
    p5 = o.p_two / 2 if o.est > 0 else 1 - o.p_two / 2
    st = [("S1", "task-specific positional advantage after the table (x1e3, all counts)", s1.est, s1.lo, s1.hi, s1.p_le0, True, ""),
          ("S2", "of which sensitivity to placement (x1e3, all counts)", s2.est, s2.lo, s2.hi, s2.p_le0, True, ""),
          ("S3", "organisation closes part of it beyond the risk level (x1e3, k >= 5)", s3.est, s3.lo, s3.hi, s3.p_le0,
           bool(s3t.est > 0) and not bool(s3p.hi < 0), f"text gain {s3t.est:.3f}; probe gain {s3p.est:.3f} [{s3p.lo:.3f}, {s3p.hi:.3f}]"),
          ("S4", "short-list placement reference closes part of it (x1e3, k >= 5)", s4.est, s4.lo, s4.hi, s4.p_le0,
           bool(s4a.est > 0) and not bool(s4p.hi < 0), f"alone captured {s4a.est:.3f}; probe gain {s4p.est:.3f} [{s4p.lo:.3f}, {s4p.hi:.3f}]"),
          ("S5", "bullet list: placement slope rises with natural list-likeness (per unit, risk-adjusted)", o.est, o.lo, o.hi, p5, True, "")]
    p = np.array([x[5] for x in st])
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for r_, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r_) * p[i])); adj[i] = run
    for (sid, lab, est, lo, hi, pp, side, note), pa in zip(st, adj):
        rows.append(dict(split=split, generator=g, statement=sid, description=lab, est=est, lo=lo, hi=hi, p_one_sided=pp, p_holm=pa,
                         side_condition=side, replicates=bool(pa < 0.05 and side and est > 0), note=note))
R = pd.DataFrame(rows)
n = R.groupby("statement").replicates.sum()
R["label"] = R.statement.map(lambda s: "general" if n[s] >= 2 else ("model-specific" if n[s] == 1 else "not replicated"))
R.to_csv(TB / f"explain_pos_spec_summary_{split}{sfx}.csv", index=False)
pd.set_option("display.width", 250)
print(R[["generator", "statement", "est", "lo", "hi", "p_one_sided", "p_holm", "side_condition", "replicates", "label"]].round(4).to_string())
