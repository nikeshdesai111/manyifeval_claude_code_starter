"""Offline tests of the task-side code: keyword screen, judge schemas, code acceptance (no API calls)."""
import jsonschema
import pytest

from mife.difficulty import tasks as TK


def _verdict(mech, level, d=(), i=(), fail=None):
    checks = {c: {"pass": c != fail, "reason": "n/a" if c != fail else "bad"} for c in TK.CHECK_NAMES}
    return {"task_id": f"x-{TK.MECH_SHORT[mech]}-{TK.LEVEL_SHORT[level]}", "mechanism": mech, "level": level,
            "distractors_found": list(d), "inferences_found": list(i), "checks": checks, "length_note": ""}


def _task(mech, level, text="My bill rose. Why?", hits=()):
    return {"task_id": f"x-{TK.MECH_SHORT[mech]}-{TK.LEVEL_SHORT[level]}", "mechanism": mech, "level": level,
            "task_text": text, "screen_hits": list(hits)}


def test_screen_flags_form_words_only():
    assert TK.screen("Explain it in three sentences, at least.") == ["at least", "sentences"]
    assert TK.screen("Keep it under 200 words") == ["keep it under", "words"]
    assert TK.screen("My rent rose by 40 dollars in March. Why did my balance drop?") == []


def test_judge_schema_accepts_well_formed_and_rejects_missing_fields():
    good = {"seed_id": "x", "core_objective": "c", "tasks": [_verdict("distractors", "easy")]}
    jsonschema.validate(good, TK.TASK_JUDGE_SCHEMA)
    bad = {"seed_id": "x", "core_objective": "c", "tasks": [{**_verdict("distractors", "easy")}]}
    del bad["tasks"][0]["checks"]["count_correct"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, TK.TASK_JUDGE_SCHEMA)


def test_accept_counts_lists_itself():
    ok, _ = TK.accept_task(_task("distractors", "medium"), _verdict("distractors", "medium", d=["a", "b"]), None)
    assert ok
    ok, why = TK.accept_task(_task("distractors", "medium"), _verdict("distractors", "medium", d=["a"]), None)
    assert not ok and "designed 2" in why[0]
    ok, why = TK.accept_task(_task("reasoning", "hard"), _verdict("reasoning", "hard", i=["1", "2", "3"], d=["z"]), None)
    assert not ok and "must be 0" in why[0]
    ok, why = TK.accept_task(_task("reasoning", "easy"), _verdict("reasoning", "easy", i=["1"], fail="count_correct"), None)
    assert not ok and why[0].startswith("count_correct")


def test_accept_hard_must_contain_medium_distractors_and_screen():
    t = _task("distractors", "hard", text="A. B. C. D. Why?")
    ok, _ = TK.accept_task(t, _verdict("distractors", "hard", d=list("abcd")), ["A.", "B."])
    assert ok
    ok, why = TK.accept_task(t, _verdict("distractors", "hard", d=list("abcd")), ["A.", "E."])
    assert not ok and "missing medium" in why[0]
    t2 = _task("reasoning", "easy", hits=["words"])
    ok, why = TK.accept_task(t2, _verdict("reasoning", "easy", i=["1"]), None)
    assert not ok and "keyword screen" in why[0]


def test_compat_schema():
    v = {"pass": False, "conflicting_rules": ["R1", "R2"], "reason": "x"}
    jsonschema.validate({"pool_id": "p", "rules_jointly_satisfiable": v,
                         "tasks": [{"task_id": "t", "reasonably_possible": v}]}, TK.COMPAT_SCHEMA)


def test_rewrite_feedback_keeps_accepted_and_pins_medium_distractors():
    prev = [{"task_id": f"x-dis-{TK.LEVEL_SHORT[l]}", "level": l, "mechanism": "distractors", "task_text": f"T {l}",
             "distractors": ["D1.", "D2."] if l == "medium" else []} for l in TK.LEVELS]
    res = {"x-dis-hard": {"why": ["judge found 5 distractors (designed 4)"]}}
    fb = TK.rewrite_feedback(prev, ["hard"], res)
    assert "Rewrite only the hard version" in fb and "keep easy exactly:\nT easy" in fb
    assert "keep medium exactly:\nT medium" in fb and "D1. | D2." in fb and "designed 4" in fb


def test_compat_prompt_contains_definitions_and_every_checker_spec():
    import random
    from mife.difficulty import catalog as K, checkers as C, text as T
    rng = random.Random(3)
    rules = [K.rule_record(t, "hard", K.instantiate(t, "hard", rng, "train", set())) for t in K.types()[:10]]
    rules += [K.rule_record(t, "easy", K.instantiate(t, "easy", rng, "train", set())) for t in K.types()[10:]]
    tasks = [{"task_id": "x-dis-easy", "task_text": "Why did my bill rise?"}]
    p = TK.compat_prompt("pool1", rules, tasks)
    assert T.DEFINITIONS in p
    for key in ("SECTION header lines are not sentences", "digit runs outside SECTION markers and hashtags",
                "emoji may follow a sentence's end punctuation", "ignore case", "Paragraphs are blocks",
                "Words are runs of letters"):
        assert key in p
    for i, r in enumerate(rules):
        assert f"R{i + 1}: {r['rule_text']}" in p
        assert C.spec(r["type_id"], r["kwargs"]) in p
    assert "{" not in p.split("The 10 rules")[0].replace("{ }", "")  # no unfilled template fields


def test_task_levels_v2_length_band_and_counts():
    import importlib
    from mife.difficulty import tasks as TK2
    TK2 = importlib.reload(TK2)
    TK2.configure_task_levels("v2")
    try:
        assert TK2.DESIGN == {"distractors": {"easy": 0, "medium": 4, "hard": 8}, "reasoning": {"easy": 1, "medium": 3, "hard": 6}}
        assert TK2.length_band() == (240, 216, 264)
        assert "answerability_unchanged" in TK2.CHECK_NAMES
        checks = {c: {"pass": True, "reason": "n/a"} for c in TK2.CHECK_NAMES}
        v = {"distractors_found": list("abcdefgh"), "inferences_found": [], "checks": checks}
        ok_task = {"mechanism": "distractors", "level": "hard", "task_text": "x", "screen_hits": [], "n_words": 240}
        assert TK2.accept_task(ok_task, v, None)[0]
        long_task = dict(ok_task, n_words=270)
        ok, why = TK2.accept_task(long_task, v, None)
        assert not ok and "outside 216-264" in why[0]
        short = dict(ok_task, n_words=215)
        assert not TK2.accept_task(short, v, None)[0]
        v4 = dict(v, distractors_found=list("abcd"))
        assert not TK2.accept_task(ok_task, v4, None)[0]        # hard needs 8 in v2
        # same sentence count across distractor levels
        mk = lambda lvl, txt: {"task_id": f"x-dis-{lvl}", "level": lvl, "task_text": txt}
        s3 = "We pay rent. The bill rose. Why did it rise?"
        tasks = {"distractors": [mk("easy", s3), mk("medium", s3), mk("hard", "The fee is new. " + s3)]}
        out = TK2.cross_level_checks(tasks)
        assert list(out) == ["x-dis-hard"] and "4 sentences" in out["x-dis-hard"][0]
    finally:
        importlib.reload(TK2)


def test_task_levels_v1_unchanged():
    import importlib
    from mife.difficulty import tasks as TK1
    TK1 = importlib.reload(TK1)
    assert TK1.DESIGN["distractors"] == {"easy": 0, "medium": 2, "hard": 4} and TK1.length_band() is None
    assert TK1.cross_level_checks({"distractors": []}) == {}


def test_v2_replacements_never_touch_the_v1_log(tmp_path, monkeypatch):
    import importlib
    import pandas as pd
    from mife.difficulty import seeds as SD, tasks as TK3
    SD = importlib.reload(SD)
    v1_log, v1_seeds = SD.REPLACEMENTS, SD.SEEDS_FILE
    TK3 = importlib.reload(TK3)
    TK3.configure_task_levels("v2")
    try:
        assert SD.REPLACEMENTS.name == "seed_replacements_v2.yaml" and SD.SEEDS_FILE.name == "seeds_taskstrength_v2.parquet"
        assert SD.REPLACEMENTS != v1_log and SD.SEEDS_FILE != v1_seeds
        # a replacement written through step_replace lands only in the (redirected) v2 files
        log2, seeds2 = tmp_path / "v2.yaml", tmp_path / "v2.parquet"
        pd.DataFrame([{"seed_id": "pcX", "role": "calibration", "domain": "home", "task_type": "explanation",
                       "user_hash": "u1", "conversation_hash": "c1", "source": None}]).to_parquet(seeds2)
        SD.use_replacement_log(log2, seeds2)
        monkeypatch.setattr(SD, "pick_replacement", lambda out, sid, cell=None: {"source": "wildchat", "conversation_hash": "c2"})
        monkeypatch.setattr(SD, "apply_replacements", lambda out: out)
        before = v1_log.read_text()
        SD.step_replace("pcX", "test under task_levels_v2")
        assert log2.exists() and "pcX" in log2.read_text() and v1_log.read_text() == before
    finally:
        importlib.reload(SD)
        importlib.reload(TK3)


def test_task_levels_v2b_definitions():
    import importlib
    from mife.difficulty import tasks as TKb
    TKb = importlib.reload(TKb)
    TKb.configure_task_levels("v2b")
    try:
        assert TKb.TASK_LEVELS["version"] == "task_levels_v2b"
        assert TKb.DESIGN["reasoning"] == {"easy": 1, "medium": 3, "hard": 5}
        assert TKb.DESIGN["distractors"] == {"easy": 0, "medium": 4, "hard": 8}
        assert TKb.length_band() == (240, 216, 264)
        import yaml
        m = yaml.safe_load((TKb.PROMPTS / TKb.TASK_LEVELS["prompts"]["mechanisms"]).read_text())
        assert "exactly 5 dependent" in m["reasoning"] and "exactly 8 near-miss" in m["distractors"]
        assert "1/3/5" in (TKb.PROMPTS / TKb.TASK_LEVELS["prompts"]["judge"]).read_text()
        assert TKb.TASK_LEVELS["replacement_log"] == "seed_replacements_v2.yaml"
    finally:
        importlib.reload(TKb)


def test_replacement_ids_never_collide_with_existing_seed_ids(tmp_path, monkeypatch):
    import importlib
    import pandas as pd
    from mife.difficulty import seeds as SDc
    SDc = importlib.reload(SDc)
    log, seeds = tmp_path / "log.yaml", tmp_path / "s.parquet"
    rows = [{"seed_id": i, "role": "calibration" if i == "pc07b" else "replaced", "domain": "travel",
             "task_type": "planning", "user_hash": i, "conversation_hash": i, "source": None} for i in ("pc07", "pc07b")]
    pd.DataFrame(rows).to_parquet(seeds)
    SDc.use_replacement_log(log, seeds)
    monkeypatch.setattr(SDc, "pick_replacement", lambda out, sid, cell=None: {"source": "wildchat", "conversation_hash": "z"})
    monkeypatch.setattr(SDc, "apply_replacements", lambda out: out)
    rep = SDc.step_replace("pc07b", "test")     # the log is empty, but pc07b exists: the new id must be pc07c
    assert rep["new_seed_id"] == "pc07c"
    importlib.reload(SDc)


def test_task_levels_v2c_comparison_definition_only_for_comparison_seeds():
    import importlib, yaml
    from mife.difficulty import tasks as TKc
    TKc = importlib.reload(TKc)
    TKc.configure_task_levels("v2c")
    try:
        assert TKc.TASK_LEVELS["version"] == "task_levels_v2c" and TKc.DESIGN["reasoning"] == {"easy": 1, "medium": 3, "hard": 5}
        m = yaml.safe_load((TKc.PROMPTS / TKc.TASK_LEVELS["prompts"]["mechanisms"]).read_text())
        assert "sequential elimination" in m["reasoning_comparison"] and "exactly 5 dependent" in m["reasoning"]
        assert TKc.TASK_LEVELS["comparison_reasoning_key"] == "reasoning_comparison"
    finally:
        importlib.reload(TKc)
