"""Position RMS with the between-ordering variance removed (correction made 2026-12-01, after TEST was opened).

Why: `eval2.position` subtracts only binomial noise from each slot-pair difference. But a slot's risk s_j is the mean
over the m_j orderings that put the target in slot j. On TEST, 90% of contexts are all-subsets expansion contexts with
2k Williams orderings (m_j = 2), and COA contexts have m_j = k - 1. Those orderings also differ in where the other rules
sit, and that arrangement effect (7-13 pts SD per prompt) does not cancel within one context. The binomial-only
correction counts it as position effect, so the per-type position RMS was inflated.

Estimator (unbiased, design-based): for a context x slot cell with prompt rates p_1..p_m and weights a_i (sum 1),
    s_j  = sum a_i p_i,
    V_j  = (sum a_i^2) * S_j^2,   S_j^2 = sample variance (ddof = 1) of p_1..p_m.
S_j^2 is unbiased for the average total variance of one prompt's observed rate around the cell's expected risk, which
includes both the arrangement of the other rules and binomial sampling. So E[V_j] = Var(s_j) when the cell's orderings
are exchangeable draws, and for each slot pair (i, j) in a context
    csq = (s_j - s_i)^2 - V_i - V_j
has expectation (true position difference)^2, because cells i and j share no prompt. At k = 2 each cell has one
prompt (m = 1) and there is no arrangement of other rules, so V falls back to the binomial term a^2 p(1-p)/(n-1).
The noise-adjusted RMS is then aggregated exactly as in `eval2.by_type_rms` (equal weight per k, pool, task, context,
pair; 10,000-draw pool bootstrap, seed 20261203; sqrt(max(0, .)) applied once at the end).

Validation (`--placebo`, k >= 3 only): slot labels are shuffled among the prompts of each context, keeping cell sizes.
For a random partition the estimator is exactly unbiased for zero, so the placebo RMS should sit at the noise floor
(corrected squared value near 0), whereas the binomial-only correction stays well above it. k = 2 is excluded from the
placebo because a k = 2 context has two prompts, and swapping them only flips the sign of the difference, so the
shuffle cannot create a null there (at k = 2 the binomial term is the only noise and the observed estimate is exact).

Writes <EVAL_DIR>/tables/position_rms_ordercorr.csv (per type) and position_rms_ordercorr_summary.csv (median over
types, all-type macro, placebo). TEST frozen tables are not modified.
Run: MIFE_K10_SPLIT={test,train} MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python -m
     mife.k10paper.ev.position_rms_ordercorr [--placebo]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .. import kdata
from .common import GENS
from .eval2 import _rms, by_type_rms
from .matches import load
from .paths import EVAL_DIR, SPLIT
from .stats import Boot

T = EVAL_DIR / "tables"
N_RESP = 5


def cells(gen: str) -> pd.DataFrame:
    c = load("position_cells")
    L = kdata.labels_prompt_rule(gen, SPLIT)
    L["p"] = L.v / L.n
    L["binvar"] = L.p * (1 - L.p) / (L.n - 1)
    x = L.set_index(["prompt_id", "rule_id"])
    key = pd.MultiIndex.from_arrays([c.prompt_id, c.rule_id])
    c["p"] = x.p.reindex(key).values
    c["binvar"] = x.binvar.reindex(key).values
    assert c.p.notna().all()
    return c


def placebo_slots(c: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Shuffle slot labels among the prompts of each context (cell sizes kept)."""
    rng = np.random.default_rng(seed)
    c = c.sort_values(["ctx", "slot"]).reset_index(drop=True)
    r = rng.random(len(c))
    order = np.lexsort((r, c.ctx.values))  # rows of each context in random order
    c = c.copy()
    c.loc[order, "slot"] = c.slot.values  # slot labels (sorted within context) assigned to the shuffled rows
    # weights a = 1/m within the new cell (the design weights are equal within a cell)
    c["a"] = 1.0 / c.groupby(["ctx", "slot"]).prompt_id.transform("size")
    return c


def pairs_with_V(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    c["ap"] = c.a * c.p
    c["a2"] = c.a ** 2
    c["a2bin"] = c.a2 * c.binvar
    g = c.groupby(["ctx", "slot"])
    C = g.agg(s=("ap", "sum"), asum=("a", "sum"), a2=("a2", "sum"), a2bin=("a2bin", "sum"), m=("p", "size"),
              S2=("p", "var"))
    assert np.allclose(C.asum, 1.0)
    C["V_bin"] = C.a2bin
    C["V_ord"] = np.where(C.m >= 2, C.a2 * C.S2, C.a2bin)  # m = 1 only at k = 2 (no other-rule arrangement)
    P = load("position_pairs")
    ci = C.reindex(pd.MultiIndex.from_arrays([P.ctx, P.i]))
    cj = C.reindex(pd.MultiIndex.from_arrays([P.ctx, P.j]))
    P["dobs"] = cj.s.values - ci.s.values
    P["base"] = (cj.s.values + ci.s.values) / 2
    P["dsq"] = P.dobs ** 2
    P["V"] = ci.V_ord.values + cj.V_ord.values
    P["csq"] = P.dsq - P.V
    P["csq_bin"] = P.dsq - (ci.V_bin.values + cj.V_bin.values)
    P["m_min"] = np.minimum(ci.m.values, cj.m.values)
    assert P.dobs.notna().all()
    return P


def summarize(P, boot, gen, label):
    lv = ["task_key", "ctx", "pair_id"]
    types = sorted(P.type_id.unique())
    R = by_type_rms(P, boot, lv, gen, "position", types)
    Pb = P.assign(csq=P.csq_bin)
    Rb = by_type_rms(Pb, boot, lv, gen, "position", types)
    R["rms_pp_binomial_only"] = Rb.rms_pp.values
    R["variant"] = label
    # all types together: equal weight per k, then pool, type, task, context, pair
    allr = _rms(P, "csq", ["k"], ["type_id"] + lv, boot)
    allb = _rms(Pb, "csq", ["k"], ["type_id"] + lv, boot)
    S = {"generator": gen, "variant": label, "median_over_types_pp": float(R.rms_pp.median()),
         "median_over_types_binomial_only_pp": float(R.rms_pp_binomial_only.median()),
         "all_types_rms_pp": allr["est"], "all_types_lo": allr["lo"], "all_types_hi": allr["hi"],
         "all_types_binomial_only_pp": allb["est"]}
    return R, S


def main(placebo: bool):
    per, summ = [], []
    for gen in GENS:
        c = cells(gen)
        boot = Boot(sorted(c.group_id.unique()))
        P = pairs_with_V(c)
        R, S = summarize(P, boot, gen, "observed")
        per.append(R)
        summ.append(S)
        if placebo:
            R3, S3 = summarize(P[P.k >= 3], boot, gen, "observed_k3plus")
            per.append(R3)
            summ.append(S3)
        if placebo:
            for s in range(3):
                Pp = pairs_with_V(placebo_slots(c, 9100 + s))
                Rp, Sp = summarize(Pp[Pp.k >= 3], boot, gen, f"placebo_{s}_k3plus")
                per.append(Rp)
                summ.append(Sp)
        print(gen, "done", flush=True)
    T.mkdir(parents=True, exist_ok=True)
    suffix = "_placebo" if placebo else ""
    pd.concat(per, ignore_index=True).to_csv(T / f"position_rms_ordercorr{suffix}.csv", index=False)
    S = pd.DataFrame(summ)
    S.to_csv(T / f"position_rms_ordercorr_summary{suffix}.csv", index=False)
    print(S.round(3).to_string())


if __name__ == "__main__":
    main("--placebo" in sys.argv)
