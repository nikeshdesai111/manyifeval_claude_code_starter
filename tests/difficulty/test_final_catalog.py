"""rule_levels_final: frozen hash, contents, and that the pool sampler can build valid 10-rule pools from it."""
import hashlib
from collections import Counter

import pytest

from mife.difficulty import catalog as K
from mife.difficulty import sampler as S


@pytest.fixture
def final():
    K.use_catalog(K.CFG / "rule_levels_final.yaml")
    yield K.catalog()
    K.use_catalog(K.CFG / "rules.yaml")


def test_final_hash_matches_record():
    rec = (K.CFG / "rule_levels_final.sha256").read_text().split()[0]
    assert hashlib.sha256((K.CFG / "rule_levels_final.yaml").read_bytes()).hexdigest() == rec


def test_final_contents(final):
    ts = set(final["types"])
    assert len(ts) == 12 and "parentheticals" in ts
    assert not ts & {"keyword_sentence", "word_repeats", "stopword_share"}
    assert Counter(v["category"] for v in final["types"].values()) == {
        "counting": 2, "word": 2, "sentence": 3, "position": 1, "markup": 2, "decoration": 2}


def test_sampler_builds_10_rule_pools_under_the_category_cap(final):
    s = S.PoolSampler(2026112900)
    for i in range(40):
        p = s.sample_pool(f"sc{i:02d}", "train" if i < 24 else "test")
        ts = [r["type_id"] for r in p["rules"]]
        assert len(ts) == 10 and len(set(ts)) == 10
        assert max(Counter(K.category_of(t) for t in ts).values()) <= 2
        assert min(p["level_mix"].values()) >= 3


def test_full_design_meets_pair_coverage(final):
    seeds = [(f"sc{i + 1:02d}", "train" if i < 24 else "test") for i in range(40)]
    d = S.search_design(seeds, base_seed=2026112900, n_tries=400)
    assert d["coverage"]["n_failing"] == 0 and d["coverage"]["n_pairs"] == 66
