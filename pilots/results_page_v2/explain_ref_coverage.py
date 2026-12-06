"""Design-only coverage audit for one- and two-instruction behavioural references (no outcome, label or prediction is
read; prompts and match tables only). For the plan of 2026-12-04 on position, appending and companions.
  MIFE_K10_SPLIT=<train|test> PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_ref_coverage.py
Writes tables/explain_ref_coverage_<split>.csv (quantity, value).
"""
import itertools
from pathlib import Path
import numpy as np, pandas as pd
from mife.k10paper import kdata
from mife.k10paper.ev import matches
from mife.k10paper.ev.paths import SPLIT
P = kdata.prompts(SPLIT)
lst = lambda o: list(o) if not isinstance(o, str) else (o.split("|") if "|" in o else list(eval(o)))
P["rules"] = [tuple(lst(o)) for o in P.ordered_rule_ids]
P["types"] = [tuple(lst(o)) for o in P.ordered_type_ids]
k2 = P[P.k == 2].drop_duplicates(["group_id", "rules"])
S = set((g, frozenset(r)) for g, r in zip(k2.group_id, k2.rules))
rows = []
add = lambda q, v: rows.append({"split": SPLIT, "quantity": q, "value": float(v)})
add("pools", P.group_id.nunique())
add("k1_instructions_per_pool", P[P.k == 1].groupby("group_id").rules.nunique().median())
add("k2_unordered_pairs_per_pool", k2.groupby("group_id").rules.apply(lambda x: len({frozenset(r) for r in x})).median())
add("k2_unordered_pairs_possible_per_pool", 45)
add("k2_ordered_lists_per_pool", k2.groupby("group_id").rules.nunique().median())
tp = k2.groupby("types").group_id.nunique()
add("ordered_type_pairs_present_of_210", len(tp))
add("ordered_type_pairs_pools_median", tp.median())
add("ordered_type_pairs_with_ge6_pools", (tp >= 6).sum())
add("ordered_type_pairs_with_ge10_pools", (tp >= 10).sum())
big = P[P.k >= 3].sample(min((P.k >= 3).sum(), 20000), random_state=0)
add("share_of_within_list_pairs_with_in_pool_k2_list", np.mean([np.mean([(g, frozenset(p)) in S for p in itertools.combinations(r, 2)]) for g, r in zip(big.group_id, big.rules)]))
c = matches.load("companion_pairs"); c = c[c.k >= 3]
ha = np.array([(g, frozenset((r, a))) in S for g, r, a in zip(c.group_id, c.rule_id, c.comp_a)])
hb = np.array([(g, frozenset((r, b))) in S for g, r, b in zip(c.group_id, c.rule_id, c.comp_b)])
add("companion_swaps_k3plus", len(c)); add("companion_swaps_both_exact_pair_refs", (ha & hb).mean()); add("companion_swaps_one_exact_pair_ref", (ha | hb).mean())
a = matches.load("append"); a = a[a.k_before >= 2]
h = np.array([(g, frozenset((r, d))) in S for g, r, d in zip(a.group_id, a.rule_id, a.added_rule_id)])
add("append_targets_kbefore2plus", len(a)); add("append_targets_with_exact_pair_ref", h.mean()); add("append_pools_with_exact_pair_ref", a[h].group_id.nunique())
pd.DataFrame(rows).to_csv(Path(__file__).resolve().parent / "tables" / f"explain_ref_coverage_{SPLIT}.csv", index=False)
print(pd.DataFrame(rows).to_string())
