"""Synthetic tests (known answers) for the fold-respecting ordering estimators of the K10 strength-versus-ordering
correction (pilots/behaviour_factors/bf_order_folds.py, 2026-12-06). Synthetic data only.

  null              no ordering effect, unrelated predictors -> no effect and no correlation
  leaky probe       a probe that learned the type table from other folds' pools: the fold-respecting estimate recovers
                    its real error; K10's four-group product across folds understates it (the bias being corrected)
  fixed predictor   predictions that contain no outcome of the scored pools (the held-out situation): K10's
                    four-group product is unbiased, so held-out values need no correction
  constant share    probe 90% / text 10% of every effect: absolute advantage tracks sensitivity, relative does not
  strength rows     strength thirds are formed from other folds and run end to end
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilots" / "behaviour_factors"))
import bf_order_folds as OF  # noqa: E402

T, NP = 15, 50
OFF = ~np.eye(T, dtype=bool)


def _tables(rng, true, noise, text_share, probe, P=None):
    fold = np.arange(NP) % 5
    obs = true[None] + noise * rng.standard_normal((NP, T, T))
    tb = {"D_obs": obs, "D_B2": np.broadcast_to(text_share * true, obs.shape).copy()}
    if probe == "leaky":
        tb["D_H2"] = np.stack([obs[fold != fold[i]].mean(0) for i in range(NP)])
    else:
        tb["D_H2"] = np.broadcast_to(probe * true, obs.shape).copy()
    if P is not None:
        tb["P"] = P[None] + noise * rng.standard_normal((NP, T, T))
    return tb, fold


def _est(tb, fold, seed=0, nsplit=60, keep=OFF):
    return OF.summarise(OF.fold_tables(tb, fold, np.random.default_rng(seed), nsplit, keep), keep)


def _four_group_err(tb, rng, nsplit=60):
    e = []
    for _ in range(nsplit):
        g = rng.permutation(NP) % 4
        d2 = tb["D_obs"][g == 2].mean(0) - tb["D_H2"][g == 2].mean(0)
        d3 = tb["D_obs"][g == 3].mean(0) - tb["D_H2"][g == 3].mean(0)
        e.append((d2 * d3)[OFF].mean())
    return 1e4 * np.mean(e)


def test_null_has_no_effect_and_no_correlation():
    rng = np.random.default_rng(1)
    r = []
    for s in range(10):
        tb, fold = _tables(rng, np.zeros((T, T)), 0.05, 0.0, 0.0)
        tb["D_B2"] = 0.02 * rng.standard_normal(tb["D_obs"].shape)
        tb["D_H2"] = 0.02 * rng.standard_normal(tb["D_obs"].shape)
        r.append(_est(tb, fold, s))
    m = lambda q: np.mean([x[q] for x in r])
    assert abs(m("spearman ordering vs probe advantage on ordering")) < 0.06
    assert abs(m("spearman ordering vs probe advantage, within target")) < 0.06
    assert abs(m("all pairs: ordering effect, mean square x1e4")) < 0.5


def test_leaky_probe_error_recovered_and_four_group_understates_it():
    rng = np.random.default_rng(2)
    true = 0.04 * rng.standard_normal((T, T))
    noise = 0.08
    fr, k10 = [], []
    for s in range(12):
        tb, fold = _tables(rng, true, noise, 0.0, "leaky")
        fr.append(_est(tb, fold, s)["all pairs: probe error on ordering, mean square x1e4"])
        k10.append(_four_group_err(tb, rng))
    truth = 1e4 * noise ** 2 / (NP * 4 / 5)          # variance of a mean over the 40 fitting pools
    assert abs(np.mean(fr) - truth) < 0.35 * truth
    assert np.mean(k10) < 0.5 * truth


def test_fixed_predictor_four_group_is_unbiased():
    """Held-out situation: the predictor never saw the scored pools. True squared error = mean((1 - a)^2 true^2)."""
    rng = np.random.default_rng(4)
    true = 0.05 * rng.standard_normal((T, T))
    a = 0.6
    k10 = [_four_group_err(_tables(rng, true, 0.08, 0.0, a)[0], rng) for _ in range(30)]
    truth = 1e4 * ((1 - a) ** 2 * true[OFF] ** 2).mean()
    assert abs(np.mean(k10) - truth) < 0.15 * truth


def test_constant_share_gives_absolute_but_not_relative_gain():
    rng = np.random.default_rng(3)
    true = 0.06 * rng.standard_normal((T, T)) * rng.uniform(0.2, 2.0, (T, T))
    r = [_est(_tables(rng, true, 0.05, 0.1, 0.9)[0], np.arange(NP) % 5, s) for s in range(6)]
    m = lambda q: np.mean([x[q] for x in r])
    assert m("spearman ordering vs probe advantage on ordering") > 0.5
    assert m("thirds of ordering sensitivity: absolute advantage, strong minus weak x1e4") > 0
    assert abs(m("strong third of ordering sensitivity: probe advantage as a share of the ordering effect") - 0.80) < 0.05
    assert abs(m("thirds of ordering sensitivity: relative advantage (share of effect), strong minus middle")) < 0.08


def test_strength_rows_run_and_track_strength():
    rng = np.random.default_rng(5)
    P = 0.05 * rng.standard_normal((T, T))
    true = 2 * P * rng.uniform(0.5, 1.5, (T, T))       # ordering grows with strength
    tb, fold = _tables(rng, true, 0.05, 0.1, 0.9, P=P)
    r = _est(tb, fold)
    assert r["strong third of strength: ordering effect, mean square x1e4"] > r["weak third of strength: ordering effect, mean square x1e4"]
    assert r["spearman strength vs probe advantage on ordering"] > 0.3


def test_bootstrap_never_puts_a_pool_on_both_sides():
    """Multiplicity weights: a resampled pool sits in one half only, so a replicate's product has no shared noise."""
    rng = np.random.default_rng(6)
    inn = np.arange(10)
    for _ in range(50):
        A, B = OF.halves(inn, rng)
        assert not set(A) & set(B)
