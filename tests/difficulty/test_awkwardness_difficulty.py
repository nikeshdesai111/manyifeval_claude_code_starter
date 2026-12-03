"""Synthetic known-answer tests for ev/awkwardness.py (draft difficulty prespec, Part IV): double-centring, the F2 floor
rule, planted W1 overlap shares of 0 and 1, and the TRAIN-only guard. No real data are read."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mife.difficulty.probe.ev import awkwardness as AW
from mife.difficulty.probe.ev import difficulty_tests as DT

STEPS = ["s02", "s12", "s20"]


def _synthetic(mode: str, G=10, n_types=6, seed=0):
    """Pools of n_types rules (one per type); rule lists of k = 2..6 rules shown at all three step levels.
    Awkwardness a(task, rule) drives the true interaction; the probe sees a (mode 'one') or something else ('zero')."""
    rng = np.random.default_rng(seed)
    rows, arows = [], []
    for g in range(G):
        gid = f"g{g:02d}"
        rules = [(f"{gid}_r{t}", f"t{t}", ["easy", "medium", "hard"][rng.integers(0, 3)]) for t in range(n_types)]
        awk = {(st, r): rng.normal() for st in STEPS for r, _, _ in rules}
        other = {(st, r): rng.normal() for st in STEPS for r, _, _ in rules}
        for (st, r), a in awk.items():
            ty = r.split("_r")[1]
            arows.append((gid, st, r, f"t{ty}", a, a, a, False, 0.0))
        for c in range(60):
            k = int(rng.integers(2, 7))
            pick = rng.choice(n_types, k, replace=False)
            for st in STEPS:
                for i in pick:
                    r, ty, lv = rules[i]
                    sig = 0.03 * (awk[(st, r)] + other[(st, r)])
                    p = 0.4 + sig + rng.normal(0, 0.01)
                    h = 0.4 + 0.03 * (awk[(st, r)] if mode == "one" else other[(st, r)])
                    rows.append((gid, f"c{c}", st, r, ty, lv, k, p, 0.4, h, g % 5))
    d = pd.DataFrame(rows, columns=["group_id", "config_id", "task_level", "rule_id", "type_id", "level", "k", "p_obs", "B2", "H2", "fold"])
    A = pd.DataFrame(arows, columns=["group_id", "task_level", "rule_id", "type_id", "A", "A_bin", "A_cross", "floor", "dist"])
    return d, A


def test_double_center_removes_margins():
    d, A = _synthetic("zero")
    D = AW.residual_cells(d, A)
    g = D.groupby(["group_id", "config_id", "task_level"]).r_obs.mean().abs().max()
    r = D.groupby(["group_id", "config_id", "rule_id"]).r_obs.mean().abs().max()
    assert g < 1e-12 and r < 1e-12


def test_floor_rule_gets_zero_and_its_constant_does_not_matter():
    """A floor rule's constant row cancels in the other rules' residuals, whatever the constant."""
    d, A = _synthetic("zero")
    out = []
    for const in (1.7, -3.0):
        A2 = A.copy()
        tgt = A2.rule_id.str.endswith("_r0")
        A2.loc[tgt, "A"] = const
        A2.loc[tgt, "floor"] = True
        out.append(AW.residual_cells(d, A2))
    for D2 in out:
        assert (D2.loc[D2.rule_id.str.endswith("_r0"), "r_A"] == 0).all()
    m = ~out[0].rule_id.str.endswith("_r0")
    assert np.allclose(out[0].loc[m, "r_A"].to_numpy(), out[1].loc[m, "r_A"].to_numpy())


@pytest.mark.parametrize("mode,target", [("zero", 0.0), ("one", 1.0)])
def test_w1_recovers_planted_share(mode, target):
    d, A = _synthetic(mode)
    D = AW.stack_oof(AW.residual_cells(d, A))
    R = DT.Resampler(D.group_id.unique(), b=50)
    m = AW.metrics(D, R)
    assert m["_den"] > 0
    assert abs(m["W1_overlap_share"]["est"] - target) < 0.15, m["W1_overlap_share"]["est"]


def test_run_refuses_test_split(monkeypatch):
    from mife.difficulty.probe.ev import paths
    monkeypatch.setattr(paths, "SPLIT", "test")
    with pytest.raises(AssertionError):
        AW.run(["llama"])
