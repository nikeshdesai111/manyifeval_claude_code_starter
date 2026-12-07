"""Correction of 2026-12-07 to the held-out runs of explain_l1.py and explain_p12.py (PRESPEC_position_explanations).

What was wrong. On held-out pools the primary analysis keeps only the original chain lists (10 lists per count).
Both scripts took the registered contrasts from `encompassing.build`, whose hierarchical weights (equal per count k,
then pool, task, list context, pair) are computed over the FULL held-out design (45 / 120 / 210 / 252 / 210 / 120 /
45 / 10 / 1 lists at k = 2..10), then dropped the other lists WITHOUT recomputing the weights. A retained list at
count k therefore kept 1 / C(10, k) of its count's weight instead of 1 / 10, and lists of nine and ten instructions
carried most of the total. The specification (section 3) defines the estimand "with the registered weights (equal
weight per count k, then per pool, task, list and slot pair)". `pilots/behaviour_factors/bf_reg_build.py` does
recompute them, which is why the two pipelines disagreed on held-out pools and agreed on training pools (where every
list is original and the restriction is a no-op).

What this does. Nothing in the frozen scripts is edited. This driver wraps `encompassing.build` so that, for a
held-out run on the original lists, the contrasts are restricted to those lists BEFORE they reach the script and
their weights are recomputed with the registered function; the scripts' own (now redundant) restriction is a no-op.
Everything else (predictions, coefficients, estimators, bootstrap, seeds) is the frozen code path. Outputs carry the
suffix `_reweighted`; the as-run tables are not touched.

  MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_reweight_fix.py l1
  MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b MIFE_EXPLAIN_APPLY=1 PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_reweight_fix.py p12

Status: post hoc correction of an implementation error, run after the as-run results were known. Logged in
results/k10_paper/prespec/CHANGES.md.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
which = sys.argv[1]
assert which in ("l1", "p12")
assert os.environ.get("MIFE_K10_SPLIT") == "test", "the correction concerns held-out runs only"
assert os.environ.get("MIFE_EXPLAIN_LISTS", "original") == "original", "the full design was weighted correctly"
assert os.environ.get("MIFE_EXCL_NONCONV") != "1"

import explain_guard  # noqa: E402
explain_guard.require_named("test", "PRESPEC_position_explanations")      # same guard as the frozen scripts
import numpy as np  # noqa: E402
import explain_convfilter as CF  # noqa: E402
CF.SFX = "_reweighted"                                                    # output suffix only; CF.ON stays False
assert not CF.ON
import encompassing as ENC  # noqa: E402
from mife.k10paper.ev import common  # noqa: E402

HW = {"position": ("k", ["task_key", "ctx", "pair_id"]), "append": ("transition", ["task_key", "pair_id"]),
      "companion": ("k", ["task_key", "ctx", "cmp_id"])}
_build = ENC.build


def build_reweighted(gen):
    F = _build(gen)
    d = common.data(gen)                       # the frame the calling script installed; carries is_original
    orig_lists = set(d.subset_id[d.is_original.astype(bool)])
    orig_prompts = set(d.prompt_id[d.is_original.astype(bool)])
    for factor, (stratum, levels) in HW.items():
        D, cells = F[factor]
        # the registered weights are reproduced exactly by the registered function on the full design
        assert np.allclose(ENC.hier_weights(D, stratum, levels), D.w.values, rtol=1e-10, atol=0), factor
        if factor == "position":
            keep = D.pair_id.str.split("|", expand=True)[2].isin(orig_lists).values
        else:
            a_, b_ = ("prompt_before", "prompt_after") if factor == "append" else ("prompt_a", "prompt_b")
            keep = (D[a_].isin(orig_prompts) & D[b_].isin(orig_prompts)).values
        D = D[keep].copy()
        w_old = D.w.values.copy()
        D["w"] = ENC.hier_weights(D, stratum, levels)
        share_old = (D.assign(w=w_old).groupby(stratum).w.sum() / w_old.sum()).round(4).to_dict()
        share_new = (D.groupby(stratum).w.sum() / D.w.sum()).round(4).to_dict()
        print(f"[reweight] {gen} {factor}: {len(D)} contrasts kept; weight share by {stratum} as run {share_old}; corrected {share_new}", flush=True)
        F[factor] = (D, cells)
    return F


ENC.build = build_reweighted
if which == "l1":
    import explain_l1 as M
    assert M.OSFX == "_reweighted" and M.LISTS == "original"
    M.main()
else:
    assert os.environ.get("MIFE_EXPLAIN_APPLY") == "1"
    import explain_p12 as M
    assert M.APPLY and M.LISTS == "original"
    M.main_apply()
