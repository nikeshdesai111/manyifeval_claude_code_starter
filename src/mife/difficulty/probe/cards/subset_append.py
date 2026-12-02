"""Subset append: position-balanced load curve (exploratory robustness check; spec: PRESPEC_subset_append.md).

For each (pool, task, rule set S): a rule's set-level risk = mean observed violation rate over all prompts whose rules
are exactly S (any order; orders are balanced). For every (S, S + {a}) present in the split, shift = set-level risk in
S + {a} - in S, for each rule in S. Per transition mean (pool bootstrap, B = 10,000, seed 20261203) and slopes.
Observed data only. Runs on the Mac:

  cd ~/Documents/manyifeval_difficulty   (difficulty build; TEST only after its prespec)
  for s in train test; do MIFE_DPROBE_SPLIT=$s MIFE_DPROBE_GENS=llama,gemma2b,gemma9b PYTHONPATH=src \
      .venv/bin/python -m mife.difficulty.probe.cards.subset_append; done

Writes results/difficulty/probe/cards/subset_append_{curve,slopes}_{split}.csv and prints them.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from mife.difficulty.probe.ev.stats import Boot, estimate, group_table

from mife.difficulty.probe.ev.paths import EVAL_DIR as _EV  # noqa: E402
OUT = _EV / "cards"
warnings.filterwarnings("ignore", category=RuntimeWarning)


def subset_pairs(P: pd.DataFrame, L: pd.DataFrame, middle_only: bool = False) -> pd.DataFrame:
    """P: prompt_id, group_id, task_key, rules (ordered tuple). L: prompt_id, rule_id, p. One row per retained rule.
    middle_only: a rule's set-level risk averages only the orders that put it in slots 2..k-1 (needs |S| >= 3)."""
    P = P[["prompt_id", "group_id", "task_key", "rules"]].copy()
    P["set"] = P.rules.map(lambda r: tuple(sorted(r)))
    X = L.merge(P[["prompt_id", "group_id", "task_key", "set", "rules"]], on="prompt_id", how="inner")
    if middle_only:
        pos = [r.index(q) + 1 for r, q in zip(X.rules, X.rule_id)]
        kk = X.rules.map(len).values
        X = X[(np.array(pos) > 1) & (np.array(pos) < kk)]
    R = X.groupby(["group_id", "task_key", "set", "rule_id"], sort=False).p.mean()
    sets = P.drop_duplicates(["group_id", "task_key", "set"])[["group_id", "task_key", "set"]]
    have = set(zip(sets.group_id, sets.task_key, sets.set))
    rows = []
    kmin = 3 if middle_only else 1
    for g, t, Sp in have:
        if len(Sp) < kmin + 1:
            continue
        for a in Sp:
            S = tuple(x for x in Sp if x != a)
            if (g, t, S) not in have:
                continue
            pid = f"{g}|{t}|{'+'.join(S)}>{a}"
            for r in S:
                rows.append((g, t, pid, f"{len(S)}->{len(Sp)}", len(S), r, R[(g, t, Sp, r)] - R[(g, t, S, r)]))
    return pd.DataFrame(rows, columns=["group_id", "task_key", "pair_id", "transition", "k_before", "rule_id", "dobs"])


def curve_and_slopes(D: pd.DataFrame, boot: Boot, gen: str, split: str, version: str):
    tabs = group_table(D, ["dobs"], ["transition"], ["task_key", "pair_id"])
    res = estimate(tabs, boot, lambda m: 100 * m["dobs"], strata_mean=False, with_loo=False)
    C = pd.DataFrame([dict(split=split, generator=gen, version=version, transition=tr, effect_pp=r["est"], lo=r["lo"], hi=r["hi"],
                           n_pairs=int(D[D.transition == tr].pair_id.nunique()))
                      for tr, r in zip(tabs["dobs"].index, res)])
    trs = sorted(tabs["dobs"].index, key=lambda s: int(s.split("->")[0]))
    T = tabs["dobs"].reindex(index=trs, columns=boot.groups)
    X = T.to_numpy(float)
    S = ~np.isnan(X)
    M = {}
    for kind, W in (("pt", boot.one), ("bt", boot.M)):
        M[kind] = 100 * (W @ np.nan_to_num(X).T) / (W @ S.T.astype(float))
    xs = np.array([int(t.split("->")[0]) for t in trs], float)

    def slope(Mx, lo, hi):
        sel = (xs >= lo) & (xs <= hi)
        xx = xs[sel] - xs[sel].mean()
        return (Mx[:, sel] * xx).sum(1) / (xx ** 2).sum()
    rows = []
    for name, f in (("overall_slope_1to10", lambda Mx: slope(Mx, 1, 9)), ("overall_slope_2to9", lambda Mx: slope(Mx, 2, 8)),
                    ("early_slope_2to6", lambda Mx: slope(Mx, 2, 5)), ("late_slope_5to9", lambda Mx: slope(Mx, 5, 8)),
                    ("early_minus_late", lambda Mx: slope(Mx, 2, 5) - slope(Mx, 5, 8))):
        pt, bt = f(M["pt"])[0], f(M["bt"])
        bt = bt[np.isfinite(bt)]
        p = 2 * min((bt <= 0).mean(), (bt >= 0).mean())
        rows.append(dict(split=split, generator=gen, version=version, quantity=name, pp_per_step=pt, lo=np.quantile(bt, 0.025),
                         hi=np.quantile(bt, 0.975), p_boot=max(p, 1 / len(bt))))
    return C, pd.DataFrame(rows)


def run():
    from mife.difficulty.probe import kdata
    from mife.difficulty.probe.ev.common import GENS
    from mife.difficulty.probe.ev.matches import manifest
    from mife.difficulty.probe.ev.paths import SPLIT
    P, _ = manifest()
    curves, slopes = [], []
    for gen in GENS:
        Lr = kdata.labels_prompt_rule(gen, SPLIT)
        L = pd.DataFrame({"prompt_id": Lr.prompt_id.values, "rule_id": Lr.rule_id.values, "p": (Lr.v / Lr.n).values})
        boot = None
        for version, mid in (("all_slots", False), ("middle_slots", True)):
            D = subset_pairs(P, L, middle_only=mid)
            boot = boot or Boot(sorted(D.group_id.unique()))
            c, s = curve_and_slopes(D, boot, gen, SPLIT, version)
            curves.append(c)
            slopes.append(s)
            print(gen, version, "done; set pairs:", D.pair_id.nunique(), "rows:", len(D), flush=True)
    C, S = pd.concat(curves), pd.concat(slopes)
    OUT.mkdir(parents=True, exist_ok=True)
    C.to_csv(OUT / f"subset_append_curve_{SPLIT}.csv", index=False)
    S.to_csv(OUT / f"subset_append_slopes_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(C[["split", "generator", "version", "transition", "effect_pp", "lo", "hi", "n_pairs"]].round(2).to_string(index=False))
        print(S[["split", "generator", "version", "quantity", "pp_per_step", "lo", "hi", "p_boot"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
