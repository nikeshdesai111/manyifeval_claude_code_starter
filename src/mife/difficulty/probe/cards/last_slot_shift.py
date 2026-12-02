"""Last-slot shift test (exploratory; spec: pilots/results_page_v2/PRESPEC_last_slot_shift.md).

Per context (pool, task, subset, target; k >= 3): shift = slot-k risk - mean risk over slots 2..k-1, observed and per
predictor. Delta-MSE skill per comparison, equal weight per k then pool -> task -> context, paired pool bootstrap
(B = 10,000, seed 20261203). Reuses mife.difficulty.probe.ev unchanged. Runs on the Mac (needs labels and predictions):

  cd ~/Documents/manyifeval_difficulty   (difficulty build; TEST only after its prespec)
  for s in train test; do MIFE_DPROBE_SPLIT=$s MIFE_DPROBE_GENS=llama,gemma2b,gemma9b PYTHONPATH=src \
      .venv/bin/python -m mife.difficulty.probe.cards.last_slot_shift; done

Writes results/difficulty/probe/cards/last_slot_shift_{split}.csv and prints a compact summary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mife.difficulty.probe.ev import eval2, matches
from mife.difficulty.probe.ev.common import COMPS, GENS, PREDS, data
from mife.difficulty.probe.ev.paths import SPLIT
from mife.difficulty.probe.ev.stats import Boot, estimate, group_table

from mife.difficulty.probe.ev.paths import EVAL_DIR as _EV  # noqa: E402
OUT = _EV / "cards"


def contexts(d):
    x, _ = eval2._rates(d)
    cells = matches.load("position_cells")
    cells = cells[cells.k >= 3].copy()
    key = pd.MultiIndex.from_arrays([cells.prompt_id, cells.rule_id])
    cells["p"] = x.p_obs.reindex(key).values
    for p in PREDS:
        cells[f"q_{p}"] = x[p].reindex(key).values
    assert cells.p.notna().all() and cells[[f"q_{p}" for p in PREDS]].notna().all().all()
    vals = ["p"] + [f"q_{p}" for p in PREDS]
    S = cells.groupby(["ctx", "slot"])[vals].mean().reset_index()  # slot risk (balanced orders)
    meta = cells.drop_duplicates("ctx").set_index("ctx")[["group_id", "task_key", "k", "type_id"]]
    S = S.join(meta, on="ctx")
    last = S[S.slot == S.k].set_index("ctx")[vals]
    mid = S[(S.slot > 1) & (S.slot < S.k)].groupby("ctx")[vals].mean()
    D = meta.copy()
    D["dobs"] = (last.p - mid.p).reindex(D.index)
    for p in PREDS:
        D[f"d_{p}"] = (last[f"q_{p}"] - mid[f"q_{p}"]).reindex(D.index)
    D = D.reset_index()
    assert D.dobs.notna().all()
    return D


def run():
    rows = []
    for gen in GENS:
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        D = eval2._skill_cols(contexts(d))
        sk = eval2.skill(D, ["k"], ["task_key", "ctx"], boot, "last_slot_shift", gen)
        sk = sk[sk.stratum == "macro"]
        obs = estimate(group_table(D, ["dobs"], ["k"], ["task_key", "ctx"]), boot, lambda m: 100 * m["dobs"])
        for cid, comp, cand, _, prim in COMPS:
            r = sk[sk.quantity == f"dmse_{cid}"].iloc[0]
            rows.append({"split": SPLIT, "generator": gen, "comparison": cid, "comparator": comp, "candidate": cand,
                         "primary": prim, "dmse_x1e3": 1e3 * r.est, "lo_x1e3": 1e3 * r["lo"], "hi_x1e3": 1e3 * r["hi"],
                         "obs_shift_pp": obs["est"], "obs_lo_pp": obs["lo"], "obs_hi_pp": obs["hi"],
                         "n_contexts": len(D), "n_pools": D.group_id.nunique()})
        print(gen, "done", flush=True)
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / f"last_slot_shift_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 200):
        print(R[["split", "generator", "comparison", "dmse_x1e3", "lo_x1e3", "hi_x1e3", "obs_shift_pp", "n_pools"]].round(3).to_string())


if __name__ == "__main__":
    run()
