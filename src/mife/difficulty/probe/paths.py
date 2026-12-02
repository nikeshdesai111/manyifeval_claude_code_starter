"""Paths and design constants for the difficulty step-task probes (K10 recipe carried over; see __init__.py).

MIFE_DPROBE_ROOT (tests only) moves every input and output under one scratch folder holding synthetic labels and
features, so the pipeline can be exercised end to end without real data. Never set it for real results.
"""
from __future__ import annotations

import os
from pathlib import Path

from ...config import ROOT as _REPO

_SCRATCH = os.environ.get("MIFE_DPROBE_ROOT")
ROOT = Path(_SCRATCH) if _SCRATCH else _REPO

INP = (ROOT if _SCRATCH else _REPO) / "data" / "difficulty" / "main" / "inputs_steps"   # frozen step-task build
RUNS = ROOT / "data" / "difficulty" / "main" / "betty_steps"   # fetched from Betty (generations/, features/)
FEAT_SRC = RUNS / "features"                                   # raw feature shards (features.py on Betty)
VERIF = RUNS / "verification"                                  # verifymain.py output (<model>_train.parquet)
FEAT = ROOT / "data" / "difficulty" / "probe_features"         # decoded feature blocks (features.py here)
OUT = ROOT / "results" / "difficulty" / "probe"                # selections, OOF predictions, tables, figures
FOLDS = (ROOT if _SCRATCH else _REPO) / "results" / "difficulty" / "cv" / "folds.json"
PRESPEC = _REPO / "results" / "difficulty" / "prespec"         # TEST prespec (not written yet: TEST stays sealed)

GENS = ("llama", "gemma2b", "gemma9b")
OTHER = {"llama": "gemma2b", "gemma2b": "llama", "gemma9b": "gemma2b"}   # other-generator reference (off by default)
# Same models and the same feature pass as K10, so the same candidate rows (depths .25/.375/.5/.75 + pre-final-norm).
HIDDEN_ROWS = {"llama": [8, 12, 16, 24, 33], "gemma2b": [7, 10, 13, 20, 27], "gemma9b": [11, 16, 21, 32, 43]}
N_LAYERS = {"llama": 32, "gemma2b": 26, "gemma9b": 42}
N_SAMPLES = 5
K_MAX = 10
N_POOLS = 20                  # TRAIN groups (seeds); 12 TEST groups are sealed
N_TEST_POOLS = 12
N_TRAIN_PROMPTS = 150_000     # 20 groups x 3 step tasks x 2,500 configurations
N_TEST_PROMPTS = 90_000
LEVELS = ("easy", "medium", "hard")            # rule difficulty level (designed)
TASK_LEVELS = ("s02", "s12", "s20")            # dependent steps in the reasoning task (designed)
