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
