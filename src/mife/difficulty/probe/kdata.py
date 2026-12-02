"""Difficulty step-task tables by split (the K10 kdata module re-pointed; same function names so the carried-over
evaluation code runs unchanged).

TRAIN: the 20 TRAIN seed groups of data/difficulty/main/split.json. TEST: the 12 TEST groups, sealed. Every TEST read
calls check_test(), which refuses until results/difficulty/prespec/DIFFICULTY_TEST_PRESPEC.md exists with a matching
.sha256 file (written only after the owner authorises unblinding). The manifest's own `split` column is the difficulty
split (it is not the ManyIFEval S3 split), and it is checked against split.json on every read.

Column aliases added for the K10 code: task_key = task_id, family = task_level (s02 / s12 / s20, the designed step
level that varies across a group's three tasks), subset_key = subset_id. Labels: violated = 1 - passed (verifymain).
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import pandas as pd

from .paths import FOLDS, INP, N_POOLS, N_SAMPLES, N_TEST_POOLS, N_TEST_PROMPTS, N_TRAIN_PROMPTS, PRESPEC, VERIF, _REPO

SPLIT_FILE = _REPO / "data" / "difficulty" / "main" / "split.json"
PRESPEC_STEM = "DIFFICULTY_TEST_PRESPEC"


@lru_cache(maxsize=1)
def split_map() -> dict:
    return json.loads(SPLIT_FILE.read_text())["split"]


def test_groups() -> set:
    return {g for g, s in split_map().items() if s == "test"}


def train_groups() -> set:
    return {g for g, s in split_map().items() if s == "train"}


def check_test(model: str | None = None) -> None:
    """TEST guard: the frozen difficulty TEST prespec must exist and match its recorded hash."""
    md, sh = PRESPEC / f"{PRESPEC_STEM}.md", PRESPEC / f"{PRESPEC_STEM}.sha256"
    if not (md.exists() and sh.exists()):
        raise PermissionError("difficulty TEST is sealed: no frozen TEST prespec (results/difficulty/prespec/)")
    assert hashlib.sha256(md.read_bytes()).hexdigest() == sh.read_text().split()[0], "TEST prespec changed"


def _check_split(df: pd.DataFrame, split: str, model: str | None = None) -> pd.DataFrame:
    assert df["split"].eq(split).all()
    assert (df["group_id"].map(split_map()) == split).all(), "manifest split disagrees with split.json"
    if split == "train":
        assert not (set(df["group_id"]) & test_groups()), "a TEST group reached a TRAIN loader"
    else:
        check_test(model)
        assert set(df["group_id"]) == test_groups()
    return df


@lru_cache(maxsize=2)
def _prompts(split: str) -> pd.DataFrame:
    if split != "train":
        check_test()
    P = pd.read_parquet(INP / "prompts.parquet")
    P = P[P["split"] == split].reset_index(drop=True)
    _check_split(P, split)
    if split == "train":
        fog = fold_of_group()
        assert set(P.group_id) == set(fog) and len(P) == N_TRAIN_PROMPTS and P.group_id.nunique() == N_POOLS
    else:
        assert len(P) == N_TEST_PROMPTS and P.group_id.nunique() == N_TEST_POOLS
    P = P.sort_values(["group_id", "task_id", "k", "chain_index", "coa_row", "prompt_id"]).reset_index(drop=True)
    P["task_key"] = P["task_id"]
    P["family"] = P["task_level"]
    P["subset_key"] = P["subset_id"]
    for c in ("ordered_rule_ids", "ordered_type_ids", "ordered_levels"):
        P[c] = P[c].map(list)
    return P


def prompts(split: str = "train") -> pd.DataFrame:
    return _prompts(split).copy()


def prompt_ids(split: str = "train") -> list[str]:
    return _prompts(split)["prompt_id"].tolist()


def allowed_ids(split: str = "train") -> set:
    return set(_prompts(split)["prompt_id"])


@lru_cache(maxsize=2)
def _prompt_rules(split: str) -> pd.DataFrame:
    if split != "train":
        check_test()
    PR = pd.read_parquet(INP / "prompt_rules.parquet")
    PR = PR[PR["split"] == split].rename(columns={"seed_id": "group_id"})
    _check_split(PR, split)
    order = {p: i for i, p in enumerate(_prompts(split)["prompt_id"])}
    PR = PR.assign(_o=PR["prompt_id"].map(order)).sort_values(["_o", "position"]).drop(columns="_o").reset_index(drop=True)
    assert len(PR) == int(_prompts(split)["k"].sum())
    return PR


def prompt_rules(split: str = "train") -> pd.DataFrame:
    return _prompt_rules(split).copy()


@lru_cache(maxsize=6)
def _labels(model: str, split: str) -> pd.DataFrame:
    if split != "train":
        check_test(model)
    V = pd.read_parquet(VERIF / f"{model}_{split}.parquet",
                        columns=["prompt_id", "sample_index", "position", "rule_id", "seed_id", "split", "passed"])
    V = V.rename(columns={"seed_id": "group_id"})
    _check_split(V, split, model)
    V["violated"] = (~V["passed"].astype(bool)).astype(int)
    L = V.groupby(["prompt_id", "position", "rule_id"], sort=False).agg(v=("violated", "sum"), n=("violated", "size")).reset_index()
    assert (L["n"] == N_SAMPLES).all(), "a prompt-rule row does not have exactly 5 verified responses"
    assert len(L) == len(_prompt_rules(split)), "verification does not cover every prompt-rule row"
    return L


def labels_prompt_rule(model: str, split: str = "train") -> pd.DataFrame:
    PR = _prompt_rules(split)[["prompt_id", "position", "rule_id", "type_id", "level"]]
    return PR.merge(_labels(model, split), on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")


def fold_of_group() -> dict:
    return json.loads(FOLDS.read_text())["fold_of_group"]
