#!/usr/bin/env python3
"""Scoring-only derived quantities for Figure 2B (author's authorization, 2026-12-06; POST HOC, derived).

Re-runs the frozen scoring path of pilots/results_page_v2/explain_l1.py on the held-out original chain lists with the
corrected weights (identical wrapper to explain_reweight_fix.py, METHODOLOGY 2.21) and adds, inside the same paired
pool bootstrap (10,000 draws, seed 20261203), quantities that are functions of numbers the script already computes:

  share_of_signal_{general,specific}            component's noise-free signal / total noise-free signal
  captured_{general,specific}_of_total|<pred>   (signal_c - error_c) / total signal: captured share on ONE denominator
  uncaptured_of_total|<pred>                    error_total / total signal

No predictor is fitted, no prediction or coefficient changes, no frozen file is edited or overwritten. Output:
paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv. Every quantity that also exists in
pilots/results_page_v2/tables/explain_l1_test_reweighted.csv must reproduce it (checked by check_derived.py).

  MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python paper_acl/tools/derive_fig2_components.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "pilots/results_page_v2"
sys.path.insert(0, str(HERE))
assert os.environ.get("MIFE_K10_SPLIT") == "test"
assert os.environ.get("MIFE_EXPLAIN_LISTS", "original") == "original"
assert os.environ.get("MIFE_EXCL_NONCONV") != "1"

import explain_guard  # noqa: E402
explain_guard.require_named("test", "PRESPEC_position_explanations")
import numpy as np  # noqa: E402
import explain_convfilter as CF  # noqa: E402
CF.SFX = "_reweighted_derived"
assert not CF.ON
import encompassing as ENC  # noqa: E402
from mife.k10paper.ev import common  # noqa: E402

HW = {"position": ("k", ["task_key", "ctx", "pair_id"]), "append": ("transition", ["task_key", "pair_id"]),
      "companion": ("k", ["task_key", "ctx", "cmp_id"])}
_build = ENC.build


def build_reweighted(gen):          # same logic as explain_reweight_fix.build_reweighted
    F = _build(gen)
    d = common.data(gen)
    orig_lists = set(d.subset_id[d.is_original.astype(bool)])
    orig_prompts = set(d.prompt_id[d.is_original.astype(bool)])
    for factor, (stratum, levels) in HW.items():
        D, cells = F[factor]
        assert np.allclose(ENC.hier_weights(D, stratum, levels), D.w.values, rtol=1e-10, atol=0), factor
        if factor == "position":
            keep = D.pair_id.str.split("|", expand=True)[2].isin(orig_lists).values
        else:
            a_, b_ = ("prompt_before", "prompt_after") if factor == "append" else ("prompt_a", "prompt_b")
            keep = (D[a_].isin(orig_prompts) & D[b_].isin(orig_prompts)).values
        D = D[keep].copy()
        D["w"] = ENC.hier_weights(D, stratum, levels)
        F[factor] = (D, cells)
    return F


ENC.build = build_reweighted
import explain_l1 as M  # noqa: E402
assert M.OSFX == "_reweighted_derived" and M.LISTS == "original"
M.HERE = ROOT / os.environ.get("DERIVE_OUT", "paper_acl/derived")            # outputs go to paper_acl/derived/tables, nothing under pilots/
_quantities = M.quantities


def quantities(q, pos):
    out = _quantities(q, pos)
    sig = M.comps(q, "y", pos)
    err = {p: M.comps(q, p, pos) for p in ("B2", "H2", M.TXT, M.PRB)}
    tot = sig["total"]
    for c in ("general", "specific"):
        out[f"share_of_signal_{c}"] = sig[c] / tot
        for p, e in err.items():
            out[f"captured_{c}_of_total|{p}"] = (sig[c] - e[c]) / tot
    for p, e in err.items():
        out[f"uncaptured_of_total|{p}"] = e["total"] / tot
    # ---- sensitivity additions (2026-12-07, owner's request; POST HOC, scoring only)
    # (1) paired change of the advantage when both predictors receive the structure table, per component
    adv = lambda pa, pb, c: err[pa][c] - err[pb][c]
    for c in ("total", "avg", "dep", "general", "specific"):
        out[f"advantage_change_{c}_x1e3|reg_minus_tbl"] = 1e3 * (adv("B2", "H2", c) - adv(M.TXT, M.PRB, c))
    # (2) the split under a task correlation rho = -0.2 (three distinct families drawn from six, all task-specific
    #     variance between families): general = avg - 0.25 dep, specific = 1.25 dep. rho = 0 is 'general/specific',
    #     rho = -0.5 is 'avg/dep'.
    g20 = lambda x: x["avg"] - 0.25 * x["dep"]
    s20 = lambda x: 1.25 * x["dep"]
    for nm, fn in (("general_rho20", g20), ("specific_rho20", s20)):
        out[f"signal_{nm}_x1e3"] = 1e3 * fn(sig)
        out[f"share_of_signal_{nm}"] = fn(sig) / tot
        for p, e in err.items():
            out[f"captured_{nm}|{p}"] = 1 - fn(e) / fn(sig)
        out[f"advantage_{nm}_x1e3|reg"] = 1e3 * (fn(err["B2"]) - fn(err["H2"]))
        out[f"advantage_{nm}_x1e3|tbl"] = 1e3 * (fn(err[M.TXT]) - fn(err[M.PRB]))
    out["advantage_change_general_rho20_x1e3|reg_minus_tbl"] = 1e3 * ((g20(err["B2"]) - g20(err["H2"])) - (g20(err[M.TXT]) - g20(err[M.PRB])))
    out["share_of_signal_dep"] = sig["dep"] / tot
    return out


M.quantities = quantities

# ---- range checks added 2026-12-07 after one saved run produced non-reproducible values in a single hybrid column:
# every predictor column must be a finite probability in (0, 1) and every forecast shift must lie in [-1, 1].
_add_hybrids, _build2 = M.add_hybrids, ENC.build


def add_hybrids_checked(d):
    d = _add_hybrids(d)
    for c in [M.TXT, M.PRB] + M.HY:
        v = d[c].values
        assert np.isfinite(v).all() and (v > 0).all() and (v < 1).all(), f"predictor column {c} outside (0, 1)"
    return d


def build_checked(gen):
    F = _build2(gen)
    for factor in ("position", "append", "companion"):
        D = F[factor][0]
        for c in [c for c in D.columns if c.startswith("x_")] + ["y"]:
            v = D[c].values
            assert np.isfinite(v).all() and np.abs(v).max() <= 1 + 1e-9, f"{factor}: shift column {c} outside [-1, 1]"
    return F


M.add_hybrids, ENC.build = add_hybrids_checked, build_checked
M.main()
