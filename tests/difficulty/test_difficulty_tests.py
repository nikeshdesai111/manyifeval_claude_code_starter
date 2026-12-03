"""Synthetic known-answer tests for ev/difficulty_tests.py (D1-D7; draft difficulty prespec section 13): a planted
level effect within type, a planted level x step interaction, the D5 noise formulas, planted overlap shares of
0, 1/2 and 1, Holm, and the TEST refusal. No real label, feature or prediction is read."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mife.difficulty.probe.ev import difficulty_tests as DT

LV = np.array(DT.LEVELS)


def _pool_rules(G=20, n_types=12, per_pool=10, seed=0):
    """Each pool: 10 of 12 types, one instance each, level drawn per (pool, type); type baselines differ a lot."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(G):
        for ty in rng.choice(n_types, per_pool, replace=False):
            rows.append((f"g{g:02d}", f"t{ty:02d}", LV[rng.integers(0, 3)], f"g{g:02d}_t{ty:02d}"))
    return pd.DataFrame(rows, columns=["group_id", "type_id", "level", "rule_id"])


def test_fe_recovers_planted_level_effect_despite_type_confounding():
    rr = _pool_rules()
    rng = np.random.default_rng(1)
    type_base = {f"t{t:02d}": 10 * t for t in range(12)}            # large type effects
    pool_base = {g: rng.normal(0, 5) for g in rr.group_id.unique()}
    eff = {"easy": 0.0, "medium": 2.0, "hard": 5.0}
    rr["y"] = [type_base[t] + pool_base[g] + eff[l] + rng.normal(0, 0.5)
               for g, t, l in zip(rr.group_id, rr.type_id, rr.level)]
    R = DT.Resampler(rr.group_id.unique(), b=200)
    res = DT.fe_test(rr, "y", ["group_id"], R, True)
    assert abs(res["beta_hard"]["est"] - 5.0) < 0.5 and abs(res["beta_med"]["est"] - 2.0) < 0.5
    assert res["beta_hard"]["lo"] > 0 and res["beta_hard"]["p"] < 0.001
    assert DT.types_varying(rr, R) >= 8


def test_fe_null_level_effect_is_not_significant_often():
    hits = 0
    for s in range(20):
        rr = _pool_rules(seed=100 + s)
        rng = np.random.default_rng(s)
        rr["y"] = [10 * int(t[1:]) + rng.normal(0, 1) for t in rr.type_id]
        R = DT.Resampler(rr.group_id.unique(), b=50)
        hits += DT.fe_test(rr, "y", ["group_id"], R, True)["beta_hard"]["p"] < 0.05
    assert hits <= 4  # nominal 1 of 20


def _step_table(G=20, seed=2, inter=4.0):
    """Matched cells: configurations (subsets of the pool's rules), observed shift = config effect + type effect +
    inter x [hard] + noise."""
    rr = _pool_rules(G=G, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for g, d in rr.groupby("group_id"):
        rules = d.to_dict("records")
        for c in range(60):
            k = int(rng.integers(1, 8))
            pick = rng.choice(len(rules), k, replace=False)
            ceff = rng.normal(0, 3)
            for i in pick:
                r = rules[i]
                y = ceff + int(r["type_id"][1:]) * 0.3 + inter * (r["level"] == "hard") + rng.normal(0, 1)
                rows.append((g, f"c{c}", r["rule_id"], r["type_id"], r["level"], k, y / 100))
    return pd.DataFrame(rows, columns=["group_id", "config_id", "rule_id", "type_id", "level", "k", "dobs"])


def test_d3_recovers_planted_interaction():
    t = _step_table(inter=4.0)
    R = DT.Resampler(t.group_id.unique(), b=200)
    res = DT.d3(t, R)
    assert abs(res["beta_hard"]["est"] - 4.0) < 0.4 and res["beta_hard"]["lo"] > 0
    t0 = _step_table(inter=0.0)
    res0 = DT.d3(t0, DT.Resampler(t0.group_id.unique(), b=200))
    assert abs(res0["beta_hard"]["est"]) < 0.4


def test_d5_noise_formulas_are_unbiased():
    """With the true shift as the predictor, its MSE on each part equals the stated noise on average."""
    rng = np.random.default_rng(3)
    rows = []
    for g in range(6):
        for c in range(400):
            k = int(rng.integers(3, 11))
            for r in range(k):
                pa, pb = rng.uniform(0.1, 0.9, 2)
                va, vb = rng.binomial(5, pa) / 5, rng.binomial(5, pb) / 5
                rows.append((f"g{g}", f"c{c}", f"r{r}", "t", "easy", k, vb - va, pb - pa, pb - pa,
                             va * (1 - va) / 4 + vb * (1 - vb) / 4))
    t = pd.DataFrame(rows, columns=["group_id", "config_id", "rule_id", "type_id", "level", "k", "dobs", "d_B2",
                                    "d_H2", "V"])
    for name, D in DT.d5_parts(t).items():
        mse = np.average((D.x_H2 - D.y) ** 2, weights=D.w)
        noise = np.average(D.V, weights=D.w)
        assert abs(mse / noise - 1) < 0.05, (name, mse, noise)


def _stack_data(mode: str, G=10, n_rows=60000, seed=4, a=0.35):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, G, n_rows)
    df = pd.DataFrame({"group_id": [f"g{x:02d}" for x in g], "fold": g % 5,
                       "type_id": [f"t{x}" for x in rng.integers(0, 3, n_rows)],
                       "level": LV[rng.integers(0, 3, n_rows)], "task_level": np.array(["s02", "s12", "s20"])[rng.integers(0, 3, n_rows)],
                       "k": rng.integers(1, 4, n_rows), "n": 5})
    s = df.level.map({"easy": -1.0, "medium": 0.0, "hard": 1.0}).to_numpy()
    D = a * s
    u = rng.normal(0, a * np.sqrt(2 / 3), n_rows)               # Var(u) = Var(D)
    base = -0.3 + 0.2 * df.type_id.str[1].astype(int).to_numpy()
    sig = lambda x: 1 / (1 + np.exp(-x))
    truth, h = {"one": (base + D, base + D), "zero": (base + D + u, base + u), "half": (base + D + u, base + D + u)}[mode]
    df["v"] = rng.binomial(5, sig(truth))
    df["B2"], df["H2"] = sig(base), sig(h)
    return df


@pytest.mark.parametrize("mode,target,tol", [("zero", 0.0, 0.15), ("half", 0.5, 0.15), ("one", 1.0, 0.15)])
def test_overlap_share_recovers_planted_value(mode, target, tol):
    df = _stack_data(mode)
    R = DT.Resampler(df.group_id.unique(), b=100)
    d4, d6 = DT.d4_d6(df, R)
    assert d6["_denominator_B2c_minus_H2c"] > 0
    assert abs(d6["overlap_share"]["est"] - target) < tol, d6["overlap_share"]["est"]
    if mode == "zero":   # the probe has information beyond the design
        assert d4["B2+D_minus_H2+D"]["est"] > 0
    if mode == "one":    # the design reproduces the probe: no edge left once the baseline knows it
        assert d4["B2+D_minus_H2+D"]["est"] == pytest.approx(0, abs=2e-3)


def test_d6_undefined_without_probe_edge():
    df = _stack_data("zero")
    df["H2"] = df["B2"]
    d4, d6 = DT.d4_d6(df, DT.Resampler(df.group_id.unique(), b=50))
    assert not d6["overlap_share"]["defined"] or d6["_denominator_B2c_minus_H2c"] > 0
    if not d6["overlap_share"]["defined"]:
        assert d6["overlap_share"]["p"] == 1.0


def test_holm():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(DT.holm(p), [0.04, 0.09, 0.09, 0.2])


def test_refuses_test_split_without_frozen_prespec():
    from mife.difficulty.probe import kdata
    md = kdata.PRESPEC / f"{kdata.PRESPEC_STEM}.md"
    if md.exists():
        pytest.skip("a frozen TEST prespec exists")
    with pytest.raises(PermissionError):
        DT.load("llama", split="test")


def test_d6_is_secondary_and_outside_holm():
    rows = []
    for g in ("a", "b"):
        for t in DT.FAMILY:
            rows.append({"generator": g, "test": t, "family": DT.FAMILY[t], "est": 1.0, "se": 0.1, "p": 0.001,
                         "defined": True, "direction_ok": True})
    V = DT.finish_verdict(rows, G=20)
    d6 = V[V.test == "D6"]
    assert d6.p_holm.isna().all() and not d6.passes.any() and d6.passes_unadjusted.all()
    assert (V[V.family == "E"].shape[0] == 8)  # D4, D5a, D5b, D7 x 2 models


def test_shared_stacking_is_default_and_one_model():
    df = _stack_data("zero", n_rows=20000)
    p_shared, info = DT.stack_oof(df, "B2", True)
    p_type, info_t = DT.stack_oof(df, "B2", True, per_type=True)
    assert info["fits"] == 5 and info_t["fits"] == 15
    assert not np.allclose(p_shared, p_type)


def test_robust_d5_kmin3_matches_main_construction():
    from mife.difficulty.probe.ev import difficulty_robust as RB
    rng = np.random.default_rng(7)
    rows = []
    for g in range(4):
        for c in range(50):
            k = int(rng.integers(2, 8))
            for r in range(k):
                pa, pb = rng.uniform(.1, .9, 2)
                rows.append((f"g{g}", f"c{c}", f"r{r}", k, pb - pa, pb - pa + rng.normal(0, .05), pb - pa, 0.01))
    t = pd.DataFrame(rows, columns=["group_id", "config_id", "rule_id", "k", "dobs", "d_B2", "d_H2", "V"])
    A, Bp = DT.d5_parts(t), RB.orig_k(t, 3)
    for part in ("shared", "rule_specific"):
        cols = ["y", "x_B2", "x_H2", "V", "w"]
        assert np.allclose(A[part][cols].to_numpy(), Bp[part][cols].to_numpy())
    assert len(RB.orig_k(t, 2)["shared"]) > len(Bp["shared"])
