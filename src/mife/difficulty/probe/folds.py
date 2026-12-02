"""Grouped 5-fold CV over the 20 difficulty TRAIN groups (the K10 role of results/cv_s3/folds.json).

Rule (fixed before any label is read; uses manifest metadata only): each of the 4 task types has exactly 5 TRAIN
groups, so every fold gets one group of each task type (4 groups per fold). Within each task type the 5 groups are
put in a seeded random order (numpy default_rng(SEED), task types in sorted order) and dealt to folds 0..4. Domains
are not constrained (8 domains over 20 groups cannot be balanced exactly); their per-fold counts are recorded.

    PYTHONPATH=src python -m mife.difficulty.probe.folds          # writes results/difficulty/cv/folds.json (once)
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .paths import FOLDS, INP

SEED = 20261201
N_FOLDS = 5


def make(write: bool = True) -> dict:
    P = pd.read_parquet(INP / "prompts.parquet", columns=["group_id", "split", "task_type", "domain", "k"])
    from .kdata import split_map, train_groups
    G = P.drop_duplicates("group_id").set_index("group_id")
    assert (G["split"] == G.index.map(split_map())).all()
    G = G[G["split"] == "train"]
    assert set(G.index) == train_groups() and len(G) == 20
    rng = np.random.default_rng(SEED)
    fog = {}
    for tt in sorted(G.task_type.unique()):
        gs = sorted(G.index[G.task_type == tt])
        assert len(gs) == N_FOLDS, (tt, gs)
        for f, g in enumerate(rng.permutation(gs)):
            fog[str(g)] = f
    folds = [sorted(g for g, f in fog.items() if f == i) for i in range(N_FOLDS)]
    n_prompts = P[P.split == "train"].group_id.map(fog).value_counts().sort_index().tolist()
    out = {"version": "difficulty-cv-2026-12-01", "seed": SEED, "rule": __doc__.split("\n\n")[1].replace("\n", " "),
           "n_groups": len(fog), "fold_group_counts": [len(f) for f in folds], "folds": folds, "fold_of_group": fog,
           "n_prompts_per_fold": n_prompts,
           "task_types_per_fold": [sorted(G.loc[f, "task_type"].tolist()) for f in folds],
           "domains_per_fold": [G.loc[f, "domain"].value_counts().sort_index().to_dict() for f in folds],
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if write:
        if FOLDS.exists():
            prev = json.loads(FOLDS.read_text())
            assert prev["fold_of_group"] == fog, "folds.json exists and differs: folds are frozen"
            return prev
        FOLDS.parent.mkdir(parents=True, exist_ok=True)
        FOLDS.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(make(), indent=1))
