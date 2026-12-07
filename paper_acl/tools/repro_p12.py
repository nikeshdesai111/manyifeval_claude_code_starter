#!/usr/bin/env python3
"""Reproducibility check of pilots/results_page_v2/tables/explain_p12_test_reweighted.csv (scoring only, apply mode).
Runs the same wrapper as explain_reweight_fix.py p12, with every CSV redirected to paper_acl/derived/repeat_p12/ so that
no saved table is touched. Fits nothing: coefficients are read from results/k10_paper/explain/coefs/p12_*.
  MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b MIFE_EXPLAIN_APPLY=1 PYTHONPATH=src:pilots/results_page_v2 .venv/bin/python paper_acl/tools/repro_p12.py
"""
import os, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_acl/derived/repeat_p12"; OUT.mkdir(parents=True, exist_ok=True)
_to_csv = pd.DataFrame.to_csv
def to_csv(self, path=None, *a, **k):
    if path is not None:
        path = OUT / Path(path).name
    return _to_csv(self, path, *a, **k)
pd.DataFrame.to_csv = to_csv
_wt = Path.write_text
def write_text(self, *a, **k):
    return _wt(OUT / self.name, *a, **k)
Path.write_text = write_text
assert os.environ.get("MIFE_K10_SPLIT") == "test" and os.environ.get("MIFE_EXPLAIN_APPLY") == "1"
import explain_guard; explain_guard.require_named("test", "PRESPEC_position_explanations")
import numpy as np
import explain_convfilter as CF; CF.SFX = "_reweighted"; assert not CF.ON
import encompassing as ENC
from mife.k10paper.ev import common
HW = {"position": ("k", ["task_key", "ctx", "pair_id"]), "append": ("transition", ["task_key", "pair_id"]), "companion": ("k", ["task_key", "ctx", "cmp_id"])}
_build = ENC.build
def build_reweighted(gen):
    F = _build(gen); d = common.data(gen)
    ol = set(d.subset_id[d.is_original.astype(bool)]); op = set(d.prompt_id[d.is_original.astype(bool)])
    for factor, (stratum, levels) in HW.items():
        D, cells = F[factor]
        if factor == "position":
            keep = D.pair_id.str.split("|", expand=True)[2].isin(ol).values
        else:
            a_, b_ = ("prompt_before", "prompt_after") if factor == "append" else ("prompt_a", "prompt_b")
            keep = (D[a_].isin(op) & D[b_].isin(op)).values
        D = D[keep].copy(); D["w"] = ENC.hier_weights(D, stratum, levels); F[factor] = (D, cells)
    return F
ENC.build = build_reweighted
import explain_p12 as M
assert M.APPLY and M.LISTS == "original"
M.main_apply()
