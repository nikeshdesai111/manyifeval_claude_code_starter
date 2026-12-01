"""Main-build verification: the frozen checkers on hand-made responses, Gemma <end_of_turn> cut, TEST guard."""
import json

import pandas as pd
import pytest

from mife.difficulty import verifymain as VM

META = {"p1": {"seed_id": "sc01", "split": "train", "domain": "workplace", "task_type": "explanation",
               "task_id": "sc01-rea-s02", "mechanism": "reasoning", "task_level": "s02", "config_id": "c",
               "subset_id": "s", "chain_index": 1, "coa_row": 0}}
RULES = {"p1": [
    {"k": 2, "position": 1, "rule_id": "sc01-r01", "type_id": "parentheticals", "category": "markup", "level": "easy",
     "kwargs_json": json.dumps({"n": 2})},
    {"k": 2, "position": 2, "rule_id": "sc01-r02", "type_id": "postscript", "category": "position", "level": "easy",
     "kwargs_json": json.dumps({"n": 5})}]}


def frame(text, sid=0):
    return pd.DataFrame([{"response_id": f"m:p1:s{sid:02d}", "prompt_id": "p1", "sample_index": sid,
                          "response_text": text, "n_output_tokens": 10, "hit_max_tokens": False}])


def test_pass_and_fail_rows():
    good = "The plan (as agreed) starts early (very early).\n\nP.S. Please confirm the plan by Friday."
    bad = "The plan starts early.\n\nThanks."
    V = VM.verify_frame(pd.concat([frame(good, 0), frame(bad, 1)]), RULES, META, None)
    assert len(V) == 4
    assert V[V.sample_index == 0].passed.tolist() == [True, True]
    assert V[V.sample_index == 1].passed.tolist() == [False, False]
    assert set(V.checker_version) == {VM.C.CHECKER_VERSION}


def test_gemma_eot_cut():
    text = "Short (a) (b).\n\nP.S. Here are five more words.<end_of_turn>\n\nA new paragraph without any postscript."
    V = VM.verify_frame(frame(text), RULES, META, VM.EOT)
    assert V.passed.all() and V.eot_cut.all()
    V2 = VM.verify_frame(frame(text), RULES, META, None)   # without the cut the last paragraph is not the P.S.
    assert not V2.passed.all()


def test_empty_response_fails_every_rule():
    V = VM.verify_frame(frame(""), RULES, META, None)
    assert (~V.passed).all() and V.empty_response.all()


def test_expansion_requires_test_split(monkeypatch):
    monkeypatch.setattr("sys.argv", ["verifymain", "gemma2b", "--steps", "--test-expansion"])
    with pytest.raises(SystemExit):
        VM.main()
