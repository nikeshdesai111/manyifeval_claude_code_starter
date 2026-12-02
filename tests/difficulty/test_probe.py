"""Difficulty probe pipeline (mife.difficulty.probe): folds, TEST seal, recipe fidelity to K10, design matches, the
designed-level contrasts and the BF16 feature decode. Uses the real frozen manifest (metadata only); no labels."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from mife.difficulty.probe import folds, kdata, paths

pytestmark = pytest.mark.skipif(not (paths.INP / "prompts.parquet").exists(), reason="frozen difficulty inputs not present")


def test_folds_frozen_and_balanced():
    f = json.loads(paths.FOLDS.read_text())
    assert f == folds.make(write=False) | {"created": f["created"]}
    assert sorted(f["fold_of_group"]) == sorted(kdata.train_groups())
    assert not set(f["fold_of_group"]) & kdata.test_groups()
    assert f["fold_group_counts"] == [4] * 5
    for tt in f["task_types_per_fold"]:
        assert tt == sorted(["explanation", "planning", "prioritization", "troubleshooting"])


def test_test_split_is_sealed():
    assert not (paths.PRESPEC / f"{kdata.PRESPEC_STEM}.md").exists()
    with pytest.raises(PermissionError):
        kdata.prompts("test")
    with pytest.raises(PermissionError):
        kdata.labels_prompt_rule("llama", "test")


def test_train_loaders_only_train():
    P, PR = kdata.prompts(), kdata.prompt_rules()
    assert len(P) == paths.N_TRAIN_PROMPTS and set(P.group_id) == kdata.train_groups()
    assert len(PR) == P.k.sum() and set(PR.group_id) <= kdata.train_groups()
    assert set(P.family) == set(paths.TASK_LEVELS) and (P.task_key == P.task_id).all()


def test_recipe_is_k10_recipe():
    from mife.difficulty.probe import cv
    r = cv.recipe()
    o = r["objective1"]
    assert o["prompt_lambda_grid"] == o["rule_lambda_grid"] == [1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
    assert o["structure_lambda"] == 10.0 and o["tie_precision"] == 1e-6
    assert o["fallback"] == {"min_violated": 50, "min_compliant": 50, "min_groups_with_violation": 5,
                             "prediction": "(v + 0.5) / (n + 1)"}
    assert o["hidden_rows"] == paths.HIDDEN_ROWS
    assert r["version"] == "v2-2026-11-20"   # the recipe text is K10's (itself the V2 recipe)


def test_task_pairs_are_step_contrasts():
    from mife.difficulty.probe.ev import matches
    P, PR = matches.manifest()
    tp, _ = matches.task(P[P.group_id == sorted(P.group_id.unique())[0]], matches.type_of(PR))
    assert (tp.family_a < tp.family_b).all()
    assert set(zip(tp.family_a, tp.family_b)) == {("s02", "s12"), ("s02", "s20"), ("s12", "s20")}


def test_level_contrast_arithmetic():
    from mife.difficulty.probe.ev import levels
    from mife.difficulty.probe.ev.stats import Boot
    g = [f"g{i}" for i in range(6)]
    tab = pd.DataFrame([[0.5] * 6, [0.2] * 6, [0.3, 0.3, 0.3, np.nan, 0.3, 0.3]], index=["hard", "easy", "medium"], columns=g)
    r = levels._contrast("m", "hard - easy", tab, "hard", "easy", Boot(g, b=200))
    assert r["est_pp"] == pytest.approx(30.0) and r["lo"] == pytest.approx(30.0) and r["n_pools"] == 6
    r = levels._contrast("m", "medium - easy", tab, "medium", "easy", Boot(g, b=200))
    assert r["est_pp"] == pytest.approx(10.0) and r["n_pools"] == 5


def test_bf16_decode_is_exact():
    torch = pytest.importorskip("torch")
    x = torch.randn(64, dtype=torch.float32).to(torch.bfloat16)
    bits = x.contiguous().view(torch.int16).numpy().view(np.uint16)
    back = (bits.astype(np.uint32) << 16).view(np.float32)   # the decode in features.build_hidden_attn
    assert np.array_equal(back, x.float().numpy())


def test_recipe_recorded_guard(tmp_path, monkeypatch):
    from mife.difficulty.probe import cv
    monkeypatch.setattr(cv, "RESULTS_V2", tmp_path)
    rec = cv.record_recipe()
    assert rec["sha256"] and (tmp_path / "recipe_recorded.json").exists()
    assert cv.record_recipe()["sha256"] == rec["sha256"]


def test_recipe_yaml_parses():
    y = yaml.safe_load((paths.ROOT / "src" / "mife" / "difficulty" / "probe" / "recipe_difficulty.yaml").read_text()
                       if not __import__("os").environ.get("MIFE_DPROBE_ROOT") else
                       (paths._REPO / "src" / "mife" / "difficulty" / "probe" / "recipe_difficulty.yaml").read_text())
    assert "objective1" in y and "common" in y
