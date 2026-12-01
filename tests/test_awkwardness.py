"""Awkwardness analysis (pilots/awkwardness): SYNTHETIC data only; no real response, label or prediction is read."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1] / "pilots" / "awkwardness" / "code"
sys.path.insert(0, str(CODE))


@pytest.fixture(autouse=True)
def simple_counts(monkeypatch):
    monkeypatch.setenv("MIFE_AWK_SIMPLE_COUNTS", "1")


def mods():
    import measures
    import score
    import analysis
    return importlib.reload(measures), importlib.reload(score), importlib.reload(analysis)


def test_distance_directions():
    M, _, _ = mods()
    short, long_ = "one two three.", " ".join(["word"] * 400) + "."
    kw_least = {"num_words": 300, "relation": "at least"}
    kw_less = {"num_words": 50, "relation": "less than"}
    assert M.distance("length_constraints:number_words", kw_least, short) > M.distance("length_constraints:number_words", kw_least, long_)
    assert M.distance("length_constraints:number_words", kw_less, long_) > M.distance("length_constraints:number_words", kw_less, short)
    assert M.distance("punctuation:no_comma", {}, "a, b, c") > M.distance("punctuation:no_comma", {}, "a b c") == 0
    assert M.distance("change_case:english_lowercase", {}, "abc") == 0 and M.distance("change_case:english_lowercase", {}, "ABC") == 1
    assert M.distance("change_case:english_capital", {}, "ABC") == 0
    assert M.distance("keywords:existence", {"keywords": ["cat", "dog"]}, "a Cat sat") == 0.5
    assert M.distance("keywords:forbidden_words", {"forbidden_words": ["cat", "dog"]}, "dogma only") == 0
    assert M.distance("keywords:letter_frequency", {"letter": "z", "let_frequency": 3, "let_relation": "at least"}, "zzz") < \
        M.distance("keywords:letter_frequency", {"letter": "z", "let_frequency": 3, "let_relation": "at least"}, "abc")
    assert M.distance("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* a\n* b") == 0
    assert M.distance("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "p1\n\np2") == 0
    assert M.distance("detectable_format:title", {}, "x") is None and M.distance("startend:quotation", {}, "x") is None
    for t, kw in [("keywords:frequency", {"keyword": "x", "frequency": 2, "relation": "at least"}),
                  ("length_constraints:number_sentences", {"num_sentences": 3, "relation": "less than"}),
                  ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}),
                  ("detectable_content:number_placeholders", {"num_placeholders": 2})]:
        assert np.isfinite(M.distance(t, kw, "Some TEXT with [a] x x."))


def test_scorer_refuses_simple_counts():
    _, S, _ = mods()
    with pytest.raises(SystemExit):
        S.main("llama", 1)


def test_aggregate_binary_and_halves():
    _, S, _ = mods()
    task = {"group_id": "g01", "split": "train", "task_key": 7, "task_text": "t"}
    rules = [{"rule_id": "g01-r1", "type_id": "punctuation:no_comma", "kwargs": {}},
             {"rule_id": "g01-r2", "type_id": "detectable_format:title", "kwargs": {}}]
    resp = [(i, "a, b" if i < 5 else "a b") for i in range(20)]
    fake_verify = lambda text, rl, task_text: [int("," in text), 1]
    out = S.aggregate(pd.DataFrame(S.response_rows(task, rules, resp, fake_verify))).set_index("rule_id")
    assert out.loc["g01-r1", "passes"] == 15 and out.loc["g01-r1", "n"] == 20
    assert np.isclose(out.loc["g01-r1", "c"], 15.5 / 21)
    assert np.isclose(out.loc["g01-r1", "a_bin"], np.log((1 - 15.5 / 21) / (15.5 / 21)))
    assert out.loc["g01-r1", "passes_a"] + out.loc["g01-r1", "passes_b"] == 15
    assert np.isnan(out.loc["g01-r2", "dist"]) and out.loc["g01-r2", "passes"] == 0


def test_clean_cuts_at_end_of_turn():
    _, S, _ = mods()
    assert S.clean("hello<end_of_turn>\n<eos>") == "hello" and S.clean("plain") == "plain"


def synthetic(seed=0, probe_uses_awk=True, n_pools=10):
    """Pools of 3 tasks x 4 rules, configurations = all rule pairs. B2 knows only main effects (plus noise); H2 knows
    the true interaction, which is the awkwardness (probe_uses_awk) or a signal unrelated to awkwardness."""
    rng = np.random.default_rng(seed)
    cells, rows = {}, []
    types = ["punctuation:no_comma", "keywords:existence", "detectable_format:title", "length_constraints:number_words"]
    for g in range(n_pools):
        gid = f"g{g:02d}"
        split = "train" if g < n_pools - 3 else "test"
        tasks = [100 * g + i for i in range(3)]
        rules = [f"{gid}-r{j}" for j in range(4)]
        awk = rng.normal(size=(3, 4))
        other = rng.normal(size=(3, 4))
        b2_noise = rng.normal(size=(3, 4))
        for i, t in enumerate(tasks):
            for j, r in enumerate(rules):
                for m in ("llama", "gemma2b", "gemma9b"):
                    a = awk[i, j] + (0.1 * rng.normal() if m != "llama" else 0)
                    cells.setdefault(m, []).append({"group_id": gid, "split": split, "task_key": t, "rule_id": r,
                                                    "type_id": types[j], "dist": a, "a_bin": a,
                                                    "dist_a": a + 0.3 * rng.normal(), "dist_b": a + 0.3 * rng.normal(),
                                                    "a_bin_a": a, "a_bin_b": a})
        c = 0
        for j1 in range(4):
            for j2 in range(j1 + 1, 4):
                cid = f"{gid}-c{c}"
                c += 1
                for i, t in enumerate(tasks):
                    for j in (j1, j2):
                        main = 0.3 + 0.05 * i + 0.1 * j
                        inter = 0.05 * (awk[i, j] if probe_uses_awk else other[i, j])  # the true interaction
                        rows.append({"group_id": gid, "config_id": cid, "task_key": t, "rule_id": rules[j],
                                     "type_id": types[j], "k": 2, "prompt_id": f"{cid}-t{t}",
                                     "po": main + inter + 0.005 * rng.normal(), "q_B2": main + 0.01 * b2_noise[i, j],
                                     "q_H2": main + inter})
    cells = {m: pd.DataFrame(v) for m, v in cells.items()}
    return cells, pd.DataFrame(rows)


@pytest.mark.parametrize("uses", [True, False])
def test_share_explained_end_to_end(uses):
    _, _, A_ = mods()
    from mife.k10paper.ev.stats import Boot
    cells, R = synthetic(probe_uses_awk=uses)
    A = A_.awk_table(cells, "llama")
    assert set(A.columns) >= {"A_primary", "A_binary", "A_continuous", "A_cross", "A_primary_a"}
    assert A[A.type_id == "detectable_format:title"].A_continuous.isna().all()
    Rtr = R[R.group_id.isin(set(A[A.split == "train"].group_id))]
    fog = {g: i % 5 for i, g in enumerate(sorted(Rtr.group_id.unique()))}
    D = A_.stack_oof(A_.residual_table(Rtr, A, "primary"), fog)
    rel = A_.reliability(D)
    assert rel.loc[rel.type_id == "ALL", "split_half_r"].iloc[0] > 0.5
    S = pd.DataFrame(A_.score(D, Boot(sorted(D.group_id.unique()), b=200), "llama", "train", "primary")).set_index("metric")
    share = S.loc["b_share_explained", "est"]
    assert S.loc["pct_cut_H2c_vs_B2c", "lo"] > 50  # the probe has an edge in both worlds
    if uses:
        assert share > 0.8 and S.loc["a_corr_A_obs", "est"] > 0.8 and abs(S.loc["pct_cut_H2A_vs_H2c", "est"]) < 5
    else:
        assert abs(share) < 0.2 and abs(S.loc["a_corr_A_obs", "est"]) < 0.3 and S.loc["pct_cut_H2A_vs_B2A", "lo"] > 50
    # TEST path: coefficients fitted on all TRAIN, applied unchanged
    CO = A_.coef_frame(A_.residual_table(Rtr, A, "primary"), "llama", "primary")
    Rte = R[~R.group_id.isin(set(Rtr.group_id))]
    Dt = A_.stack_apply(A_.residual_table(Rte, A, "primary"), CO, "llama", "primary")
    St = pd.DataFrame(A_.score(Dt, Boot(sorted(Dt.group_id.unique()), b=200), "llama", "test", "primary")).set_index("metric")
    assert (St.loc["b_share_explained", "est"] > 0.8) == uses


def test_continuous_variant_drops_types_without_measure():
    _, _, A_ = mods()
    cells, R = synthetic()
    A = A_.awk_table(cells, "llama")
    D = A_.residual_table(R, A, "continuous")
    assert "detectable_format:title" not in set(D.type_id)
    assert np.allclose(D.groupby(["group_id", "config_id", "task_key"]).r_obs.sum(), 0, atol=1e-12)


def test_zscore_uses_train_constants_only():
    _, _, A_ = mods()
    df = pd.DataFrame({"type_id": ["t"] * 4, "split": ["train", "train", "test", "test"], "v": [0.0, 2.0, 100.0, 200.0]})
    z = A_.zscore_train(df, "v")
    assert np.isclose(z.iloc[0], -1 / np.std([0, 2], ddof=1)) and z.iloc[3] > 100


def test_cells_from_pairs_one_row_per_cell():
    _, _, A_ = mods()
    t = pd.DataFrame({"group_id": ["g"] * 2, "config_id": ["c"] * 2, "k": [1, 1], "slot": [1, 1], "rule_id": ["r", "r"],
                      "type_id": ["x", "x"], "prompt_a": ["p1", "p1"], "task_a": [1, 1], "prompt_b": ["p2", "p3"],
                      "task_b": [2, 3]})
    C = A_.cells_from_pairs(t)
    assert sorted(C.task_key) == [1, 2, 3] and len(C) == 3
