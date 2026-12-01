"""Main build variant (a): split, K10 configurations, prompt spans, pool coverage (synthetic tasks only)."""
import random

from mife.difficulty import mainbuild as MB


def test_split_balanced():
    seeds = MB.main_seeds()
    sp = MB.make_split(seeds)
    df = seeds.assign(split=seeds.seed_id.map(sp))
    assert (df.split == "test").sum() == 12 and (df.split == "train").sum() == 20
    assert df[df.split == "test"].task_type.value_counts().eq(3).all()
    n = df[df.split == "test"].groupby("domain").size()
    assert sorted(n.tolist()) == [1, 1, 1, 1, 2, 2, 2, 2]
    assert MB.make_split(seeds) == sp   # deterministic


def test_configurations_k10():
    order = [f"r{i}" for i in range(10)]
    random.Random(1).shuffle(order)
    cfgs = MB.configurations(order)
    assert len(cfgs) == 2500
    MB.check_design(cfgs, order)
    per_k = {k: sum(c["k"] == k for c in cfgs) for k in range(1, 11)}
    assert per_k == {1: 10, 2: 20, 3: 60, 4: 120, 5: 200, 6: 300, 7: 420, 8: 560, 9: 720, 10: 90}


def test_serialize_matches_k10():
    text, spans = MB.serialize("Task text.", ["Rule one.", "Rule two."])
    # = mife.source.serialize_prompt (K10): task + PROMPT_HEADER + "\n".join("- " + rule)
    assert text == "Task text.\n\nYour response should follow the instructions below:\n- Rule one.\n- Rule two."
    assert [text[a:b] for a, b in spans] == ["Rule one.", "Rule two."]


def test_pools_cover_all_pairs():
    from mife.difficulty import catalog as K
    old = K.RULES_FILE
    MB.use_final_catalog()
    try:
        _check_pools()
    finally:
        K.use_catalog(old)


def _check_pools():
    seeds = MB.main_seeds()
    sp = MB.make_split(seeds)
    order = [(s, sp[s]) for s in seeds.seed_id]
    texts = {s: [t["task_text"] for t in MB.synthetic_tasks(s)] for s in seeds.seed_id}
    pools, _, _ = MB.sample_pools(order, texts)
    from mife.difficulty.sampler import pair_coverage
    assert pair_coverage(pools)["n_failing"] == 0
    for p in pools:
        assert len({r["type_id"] for r in p["rules"]}) == 10
        assert min(p["level_mix"].values()) >= 3


def test_test_expansion_matches_k10():
    """TEST all-subsets expansion (K10 parity): 932 new subsets per pool, 9,250 configurations per task (williams),
    chains + expansion = all 1,023 non-empty subsets, no subset duplicated, K10's per-k counts."""
    import math
    order = [f"r{i}" for i in range(10)]
    random.Random(2).shuffle(order)
    exp = MB.test_expansion(order, "williams")
    assert len(exp) == 9250
    subs = {}
    for c in exp:
        subs.setdefault(frozenset(c["subset"]), set()).add(tuple(c["ordered"]))
    new_by_k = {k: sum(len(s) == k for s in subs) for k in range(2, 9)}
    assert new_by_k == {2: 35, 3: 110, 4: 200, 5: 242, 6: 200, 7: 110, 8: 35}
    rows_by_k = {2: 2, 3: 6, 4: 8, 5: 10, 6: 12, 7: 14, 8: 16}
    assert all(len(v) == rows_by_k[len(s)] for s, v in subs.items())   # distinct orderings per subset
    chain = {frozenset(c["subset"]) for c in MB.configurations(order)}
    assert not chain & set(subs)
    allsubs = chain | set(subs)
    assert len(allsubs) == 1023
    for k in range(1, 11):
        assert sum(len(s) == k for s in allsubs) == math.comb(10, k)
    assert len(MB.test_expansion(order, "one")) == 932
    assert all(c["is_original"] is False and c["chain_index"] == -1 for c in exp)


def test_williams_rows_balance():
    from collections import Counter
    for k in range(2, 9):
        rows = MB.williams_rows(k)
        assert len(rows) == (2 * k if k > 3 else math_factorial(k))
        for p in range(k):
            assert Counter(r[p] for r in rows) == Counter({s: len(rows) // k for s in range(k)})


def math_factorial(k):
    import math
    return math.factorial(k)


def test_step_rebuild_switch():
    """Step-task rebuild (2026-12-01): 3 reasoning tasks at 2/12/20 steps, own input sets, run names and chunks; the
    frozen build's defaults are untouched until use_steps() is called."""
    import importlib
    mb = importlib.reload(MB)
    assert mb.TASK_KEYS[0] == ("distractors", "easy") and mb.INPUTS_NAME == "inputs" and mb.N_CHUNKS == 32
    mb.use_steps()
    try:
        assert mb.TASK_KEYS == [("reasoning", "s02"), ("reasoning", "s12"), ("reasoning", "s20")]
        assert (mb.INPUTS_NAME, mb.MAIN_INPUTS_NAME, mb.N_CHUNKS) == ("inputs_steps", "inputs_steps", 16)
        assert mb.RUN_NAME != "difficulty_main_a_20261130"
        assert len(mb.synthetic_tasks("sc01")) == 3
        mb.use_expansion()
        assert (mb.INPUTS_NAME, mb.N_CHUNKS) == ("inputs_steps_testexp", 23)
        assert mb.RUN_NAME == "difficulty_main_steps_testexp_20261201"
    finally:
        importlib.reload(MB)
