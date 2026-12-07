#!/usr/bin/env python3
"""Null simulation for the second decomposition (owner's approval, 2026-12-07; POST HOC sensitivity, scoring only).

Question: the task-instruction effect is double-centred WITHIN each list. If the true effect of a task on an instruction
is the same in every list (no context-dependent modulation at all), how much of it does the pipeline book as
context-dependent, and does the same happen to the probe's advantage?

Method: pilots/results_page_v2/explain_b2.py is executed unchanged except for ONE line: the centred targets and
forecasts it decomposes are replaced by synthetic ones built on the real held-out design (same pools, tasks,
instructions, lists, slots, counts, per-count weighting, bootstrap). A synthetic quantity is a field u(task, instruction)
that takes the same value in every list; it is then double-centred within each list by the pipeline's own function.
No sampling noise is added (both response halves are the same field), so everything the pipeline reports outside the
context-averaged component is produced by the centring and the level structure alone.

Scenarios (SIM_SCEN):
  real_ca   u_y = each cell's observed context-averaged effect (level-0 mean of the real centred rates); the two
            forecasts = each predictor's own level-0 mean forecast. Realistic size and structure, no list dependence.
  iid       u_y ~ N(0, 1) independently per cell; text = 0.3 u_y, probe = 0.6 u_y (advantage spread like the behaviour).
  sparse    u_y ~ N(0, 1); text = 0.3 u_y everywhere; probe = 0.3 u_y except on three instruction types where it is
            0.9 u_y (advantage concentrated on a few instruction types).
Outputs: paper_acl/derived/sim_task/<scenario>/explain_b2_test[_tbl].csv (same schema as the real table).

  SIM_SCEN=real_ca MIFE_EXPLAIN_BASE=table MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b \
      PYTHONPATH=src:pilots/results_page_v2 .venv/bin/python paper_acl/tools/sim_task_centering.py
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "pilots/results_page_v2"
sys.path.insert(0, str(HERE))
SCEN = os.environ["SIM_SCEN"]; assert SCEN in ("real_ca", "iid", "sparse")
assert os.environ.get("MIFE_K10_SPLIT") == "test"
src = (HERE / "explain_b2.py").read_text()
old = '        V = {"a": D.r_a.values, "b": D.r_b.values, **pred}'
assert src.count(old) == 1
src = src.replace(old, '        V = SIM(D, pred, AN, gen)')
old2 = '"arrangement": x["L4"] - x["L3"], "total": x["L4"],'
assert src.count(old2) == 1
src = src.replace(old2, old2 + ' "context_dependent": x["L4"] - x["L0"],')


def SIM(D, pred, AN, gen):
    cell = D.groupby(["task_key", "rule_id"], sort=False).ngroup().values
    nc = cell.max() + 1

    def l0(v):                                            # the cell's mean of its per-count means, broadcast to rows
        t = pd.DataFrame({"c": cell, "k": D.k.values, "v": v}).groupby(["c", "k"]).v.mean().groupby(level=0).mean()
        return t.reindex(range(nc)).values[cell]

    if SCEN == "real_ca":
        f = {"y": l0((D.r_a.values + D.r_b.values) / 2), "B2": l0(pred["B2"]), "H2": l0(pred["H2"])}
    else:
        rng = np.random.default_rng(20261207 + sum(map(ord, gen)))
        u = rng.standard_normal(nc)[cell]
        cH = np.full(len(D), 0.6)
        if SCEN == "sparse":
            types = sorted(D.type_id.unique()); hot = set(types[:3])
            cH = np.where(D.type_id.isin(hot).values, 0.9, 0.3)
        f = {"y": u, "B2": 0.3 * u, "H2": cH * u}
    out = {}
    for name, v in f.items():
        D["_sim"] = v
        out[name] = AN.double_center(D, "_sim").values
    D.drop(columns="_sim", inplace=True)
    return {"a": out["y"], "b": out["y"], "B2": out["B2"], "H2": out["H2"]}


ns = {"__name__": "explain_b2_sim", "__file__": str(HERE / "explain_b2.py"), "SIM": SIM}
exec(compile(src, str(HERE / "explain_b2.py"), "exec"), ns)
out = ROOT / "paper_acl/derived/sim_task" / SCEN; out.mkdir(parents=True, exist_ok=True)
ns["OUT"] = out
ns["main"]()
