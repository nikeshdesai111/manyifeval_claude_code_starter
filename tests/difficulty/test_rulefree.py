"""Rule-free awkwardness pipeline (pilots/difficulty_rulefree): SYNTHETIC texts and cells only; no response, label or
prediction is read. The pools file (frozen design input) is read for the rules' exact parameters."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "pilots" / "difficulty_rulefree" / "code"
POOLS = ROOT / "data" / "difficulty" / "main" / "inputs_steps" / "pools.jsonl"
sys.path.insert(0, str(CODE))


def mods():
    import build
    import gate
    import measures
    import score
    return [importlib.reload(m) for m in (measures, score, gate, build)]


TEXTS = [
    "",
    "Hi.",
    "Short answer without much in it.",
    "Why did it start? Was it late? Who knew? What now? When? Where? How? Really? Truly?",
    "Wow! Great! Amazing! Superb! Fantastic! Brilliant! Incredible! Marvellous! Splendid!",
    "First part; second part. Third; fourth. Fifth; sixth. Seventh; eighth. Ninth; tenth. A; b. C; d. E; f. G; h.",
    "It ran (as planned) and (mostly) on time (we think) with (some) help (from Ana) and (later) (nested (inner)) notes.",
    "Party time 🎉🎈🎂🥳🍰🎁🎊🍾🥂🎶🎵🎤🎸🎹 with 😀😃😄.",
    "| Step | Time |\n|---|---|\n| a | 1 |\n| b | 2 |\n| c | 3 |\n| d | 4 |\n| e | 5 |\n| f | 6 |\n| g | 7 |\n| h | 8 |\n| i | 9 |\n| j | 10 |\n| k | 11 |\n| l | 12 |\n| m | 13 |",
    "Body text here.\n\nP.S. " + " ".join(["word"] * 120),
    "Body text here.\n\nP.S. just a few words",
    "Para one.\n\n---\n\nPara two.\n\n---\n\nPara three.",
    "Para one.\n\nPara two.\n\n---\n\nPara three.",
    "Single paragraph only.",
    "Extraordinarily incomprehensibilities notwithstanding.",
    "a cat bit dogs. eel fish go home. ice jam kit lamp.",
    "Big bad bears bring berries. Then they talk.",
    "and but or so yet nor for and but",
    " ".join(f"word{chr(97 + i % 26)}{chr(97 + (i // 26) % 26)}" for i in range(400)).replace("0", ""),
    "We met; then (briefly) we left! Did it work? Yes.\n\n---\n\nThe table:\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nP.S. done",
]


def all_rules():
    if not POOLS.exists():
        pytest.skip("frozen pools file not present")
    return [r for l in POOLS.open() for r in json.loads(l)["rules"]]


def test_distance_agrees_with_checker_on_every_rule():
    M, *_ = mods()
    from mife.difficulty import checkers as C
    rules = all_rules()
    assert {r["type_id"] for r in rules} == set(M.TYPES)
    bad = []
    for r in rules:
        for t in TEXTS:
            passed = C.check(r["type_id"], t, r["kwargs"]).passed
            d = M.distance(r["type_id"], t, r["kwargs"])
            if (d <= 0) != passed:
                bad.append((r["type_id"], r["kwargs"], t[:40], d, passed))
    assert not bad, bad[:5]


def test_distance_directions():
    M, *_ = mods()
    assert M.distance("questions", "Why? How?", {"n": 3}) > 0 > M.distance("questions", "A? B? C? D?", {"n": 3})
    assert M.distance("longest_word", "tiny words", {"n": 8}) < 0 < M.distance("longest_word", "extraordinarily", {"n": 8})
    assert M.distance("divider_lines", "One.\n\nTwo.\n\nThree.", {"scope": "every_paragraph"}) == 1.0
    assert M.distance("divider_lines", "One.\n\n---\n\nTwo.\n\nThree.", {"scope": "every_paragraph"}) == 0.5
    assert M.distance("no_consecutive_initial", "Solo", {"scope": "whole"}) == 0.0


def test_aggregate_and_halves():
    _, S, *_ = mods()
    rows = [{"seed_id": "sc01", "split": "train", "task_id": "t1", "level": "s02", "rule_id": "r1", "type_id": "questions",
             "designed_difficulty": "easy", "sample_index": i, "passed": int(i < 5), "dist": float(i)} for i in range(20)]
    a = S.aggregate(pd.DataFrame(rows)).iloc[0]
    assert a.n == 20 and a.passes == 5 and np.isclose(a.c, 5.5 / 21) and np.isclose(a.a_bin, np.log((1 - a.c) / a.c))
    assert np.isclose(a.dist, 9.5) and a.n_a == 10 and np.isclose(a.dist_a, np.mean(range(0, 20, 2)))


def _cells(noise, rng):
    rows = []
    for p in range(8):
        aw = rng.normal(size=(3, 10))
        for t in range(3):
            for r in range(10):
                base = aw[t, r] + 2 * t + r
                rows.append({"seed_id": f"p{p}", "split": "train", "task_id": f"p{p}t{t}", "rule_id": f"p{p}r{r}",
                             "type_id": f"T{r % 4}", "dist": base,
                             "dist_a": base + noise * rng.normal(), "dist_b": base + noise * rng.normal()})
    return pd.DataFrame(rows)


def test_gate_reliability_bounds():
    *_, G, _ = mods()
    rng = np.random.default_rng(0)
    hi, _ = G.reliability(_cells(0.05, rng))
    lo, _ = G.reliability(_cells(50.0, rng))
    assert hi["spearman_brown"] > 0.95 and hi["passes"]
    assert lo["spearman_brown"] < 0.3 and not lo["passes"]


def test_build_tables():
    *_, B = mods()
    if not POOLS.exists():
        pytest.skip("frozen pools file not present")
    T = B.task_table()
    assert len(T) == 96 and T.prompt_id.str.startswith("rf-").all()
    W = B.worklist(T.prompt_id.tolist(), "gemma2b")
    assert len(W) == 1920 and set(W.chunk) == {0}
    assert W.equals(B.worklist(T.prompt_id.tolist(), "gemma2b"))
    assert not W.seed.equals(B.worklist(T.prompt_id.tolist(), "llama").seed)


# --- floor rules and the instance minimum (owner sign-off 2026-12-03) -------------------------------------------------

def _plant_floor(df, types, rng):
    """Make every instance of `types` constant across its pool's tasks (all halves equal), as when no rule-free
    response shows the feature."""
    df = df.copy()
    m = df.type_id.isin(types)
    const = df[m].groupby(["seed_id", "rule_id"]).dist.transform(lambda s: rng.normal())
    for c in ("dist", "dist_a", "dist_b"):
        df.loc[m, c] = const
    return df


def test_at_floor_helper():
    M, *_ = mods()
    assert M.at_floor("distinct_emoji", 0) == 1.0 and M.at_floor("distinct_emoji", 3) == 0.0
    assert M.at_floor("divider_lines", 1.0) == 1.0 and M.at_floor("divider_lines", 0.5) == 0.0
    assert np.isnan(M.at_floor("longest_word", 7)) and np.isnan(M.at_floor("no_consecutive_initial", 0.1))
    q = M.quantity("postscript", "Body.\n\nNo postscript here.", {"n": 10})
    assert M.at_floor("postscript", q) == 1.0


def test_floor_flags_table_and_residual():
    *_, G, _ = mods()
    rng = np.random.default_rng(1)
    c = _plant_floor(_cells(0.05, rng), ["T0"], rng)
    f = G.floor_flags(c)
    assert f[c.type_id == "T0"].all() and not f[c.type_id != "T0"].any()
    t = G.floor_table(c).set_index("type_id")
    assert t.loc["T0", "floor_share"] == 1.0 and not t.loc["T0", "measurable"]
    assert (t.drop("T0").floor_share == 0).all() and t.drop("T0").measurable.all()
    r = G.awkwardness_residual(c, "dist")
    assert (r[c.type_id == "T0"] == 0).all() and r[c.type_id != "T0"].abs().sum() > 0


def test_gate_floor_type_left_out_of_correlation():
    """Floor cells are left out of the split-half correlation (F2); kept in, their mirrored rows would change it."""
    *_, G, _ = mods()
    rng = np.random.default_rng(2)
    c = _plant_floor(_cells(1.0, rng), ["T0"], rng)               # T0 = rules 0, 4, 8 of each of 8 pools
    res, tab = G.reliability(c)
    assert res["train_instances"] == 80 and res["nonfloor_train_instances"] == 56
    assert tab[tab.type_id == "T0"].empty
    nf = ~G.floor_flags(c)
    ra, rb = (G.awkwardness_residual(c, f"dist_{h}") for h in "ab")
    assert np.isclose(res["split_half_r"], np.corrcoef(ra[nf], rb[nf])[0, 1])
    za, zb = (G.double_center(c.assign(_z=G.zscore(c, f"dist_{h}", "dist")), "_z") for h in "ab")
    assert not np.isclose(res["split_half_r"], np.corrcoef(za, zb)[0, 1])   # the uncorrected version differs


def test_gate_minimum_nonfloor_instances():
    *_, G, _ = mods()
    rng = np.random.default_rng(3)
    c = _plant_floor(_cells(0.05, rng), ["T0", "T1", "T2"], rng)   # only T3 left: 8 pools x 2-3 rules < 60
    res, _ = G.reliability(c)
    assert res["nonfloor_train_instances"] < G.MIN_NONFLOOR
    assert res["spearman_brown"] > 0.9 and not res["passes"] and "not measurable" in res["reason"]
