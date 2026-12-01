"""Step-controlled reasoning tasks: generator guarantees, answer scorer, pilot analysis on synthetic data."""
import json
import random

import numpy as np
import pandas as pd

from mife.difficulty import steptasks as ST
from mife.difficulty import stepstrength as SS


def test_all_specs_build_and_match(tmp_path):
    s = ST.build([2, 6, 12, 20], out=tmp_path)
    assert not s["failures"], s["failures"]
    for sid in s["seeds"]:
        tasks = json.loads((tmp_path / sid / "tasks.json").read_text())
        assert [t["steps"] for t in tasks] == [2, 6, 12, 20]
        assert len({t["answer"] for t in tasks}) == 1                       # same final answer at every level
        wc = [t["n_words"] for t in tasks]
        assert max(wc) / min(wc) - 1 <= ST.MAX_SPREAD


def test_level_states_exactly_L_relative_items():
    spec = ST.load_spec("pc01")
    ch = ST.chain(spec, random.Random(1))
    for L in (2, 6, 12, 20):
        text, _ = ST.render(spec, ch, L)
        n_rel = sum(" minutes after " in sent for sent in text.split(". "))
        assert n_rel == L, (L, n_rel)


def test_chain_recomputes():
    spec = ST.load_spec("pc03")
    ch = ST.chain(spec, random.Random(3))
    v = spec["start_value"]
    for it, c in zip(spec["items"], ch):
        v = v + c["c"] if it["sign"] == "+" else v - c["c"]
        assert v == c["value"]


def test_answer_scorer():
    assert SS.correct("The confetti finishes at 18:55.", "18:55", "time")
    assert SS.correct("so it ends at 6:55 PM", "18:55", "time")
    assert not SS.correct("ends at 8:55", "18:55", "time")
    assert SS.correct("Final balance: $3,675", "$3,675", "amount")
    assert SS.correct("final balance 3675 dollars", "$3,675", "amount")
    assert not SS.correct("final balance $13,675", "$3,675", "amount")


def test_evaluate_levels_synthetic():
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(8):
        for lv, p in (("s02", 0.3), ("s20", 0.45)):
            for m in ("gemma2b", "llama"):
                for i in range(120):
                    rows.append({"seed": f"sd{seed}", "tlev": lv, "model_key": m, "type_id": f"t{i % 4}",
                                 "prompt_tokens": 500.0, "response_tokens": float(rng.normal(400, 30)),
                                 "viol": float(rng.random() < p)})
    r = SS.evaluate_levels(pd.DataFrame(rows), "s20", n_boot=200)
    assert 10 < r["ame_pp"] < 20 and r["passes"]


def test_main_specs_build_at_rebuild_levels(tmp_path, monkeypatch):
    """Step-task rebuild (2026-12-01): all 32 main-seed specs pass every check at 2 / 12 / 20 steps, keep one final
    answer across levels, and state exactly L relative items at level L."""
    monkeypatch.setattr(ST, "SPECS", ST.ROOT / "configs" / "difficulty" / "step_tasks_main")
    s = ST.build([2, 12, 20], out=tmp_path)
    assert not s["failures"], s["failures"]
    assert len(s["seeds"]) == 32
    for sid in s["seeds"]:
        tasks = json.loads((tmp_path / sid / "tasks.json").read_text())
        assert [t["level"] for t in tasks] == ["s02", "s12", "s20"]
        assert len({t["answer"] for t in tasks}) == 1
        spec = ST.load_spec(sid)
        ch = json.loads((tmp_path / sid / "chain.json").read_text())
        for L in (2, 12, 20):
            _, nums = ST.render(spec, ch, L)
            per_rel, per_anchor = (2, 2) if spec["kind"] == "time" else (1, 1)
            assert len(nums) == 1 + per_anchor * (20 - L) + per_rel * L
