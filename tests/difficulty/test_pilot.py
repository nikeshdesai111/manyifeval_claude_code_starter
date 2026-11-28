"""Calibration-pilot helpers on SYNTHETIC data (no model, no API)."""
import numpy as np
import pandas as pd

from mife.difficulty import pilot as PL


def test_54_rule_instances_one_per_type_and_level():
    r = PL.rule_instances(1)
    assert len(r) == 54 and len({(x["type_id"], x["designed_difficulty"]) for x in r}) == 54
    assert PL.rule_instances(1) == r  # deterministic


def test_analyze_criteria_on_synthetic_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, "PILOT", tmp_path)
    rng = np.random.default_rng(0)
    rows = []
    true = {"good": {"easy": 0.1, "medium": 0.4, "hard": 0.7}, "flat": {"easy": 0.3, "medium": 0.32, "hard": 0.35}}
    for t, rates in true.items():
        for m in ("gemma2b", "llama", "gemma9b"):
            for task in range(48):
                for lvl, p in rates.items():
                    for s in range(5):
                        rows.append({"model_key": m, "task_id": f"t{task}", "type_id": t, "level": lvl,
                                     "passed": rng.random() > p})
    (tmp_path / "round1").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "round1" / "verification.parquet")
    A = PL.analyze(1, n_boot=300).set_index("type_id")
    assert A.loc["good", "passes"] and not A.loc["flat", "passes"]
    assert not A.loc["flat", "crit_gap_em"] and abs(A.loc["good", "gap_em"] - 0.3) < 0.05


def test_select_levels_rule_on_synthetic_candidates(tmp_path, monkeypatch):
    import yaml
    from mife.difficulty import catalog as K
    monkeypatch.setattr(PL, "PILOT", tmp_path)
    f = tmp_path / "rules.yaml"
    f.write_text(yaml.safe_dump({"version": "t", "categories": ["counting"], "max_per_category": 2, "pool_size": 10,
        "min_per_level": 3, "forbidden_pairs": [],
        "selection_rule": {"target_bands": {"easy": [.05, .15], "medium": [.3, .5], "hard": [.6, .85]}, "tie_pp": 1.0},
        "types": {"conjunctions": {"category": "counting", "param": "n", "levels": {"easy": 1, "medium": 2, "hard": 5},
                                   "candidates": [1, 2, 3, 4, 5]}}}))
    K.use_catalog(f)
    try:
        rng = np.random.default_rng(1)
        true = {"c1": .01, "c2": .10, "c3": .40, "c4": .70, "c5": .95}   # best eligible triple: c2, c3, c4
        rows = [{"model_key": m, "task_id": f"t{i}", "type_id": "conjunctions", "level": l, "passed": rng.random() > p}
                for m in ("a", "b", "c") for i in range(48) for l, p in true.items() for _ in range(5)]
        (tmp_path / "round9").mkdir()
        pd.DataFrame(rows).to_parquet(tmp_path / "round9" / "verification.parquet")
        S = PL.select_levels(9, n_boot=200).set_index("type_id")
        assert S.loc["conjunctions", "passes"] and S.loc["conjunctions", "chosen"] == [2, 3, 4]
    finally:
        K.use_catalog(K.CFG / "rules.yaml")
