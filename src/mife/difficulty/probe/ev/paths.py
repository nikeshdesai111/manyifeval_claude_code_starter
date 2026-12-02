"""Paths for the difficulty exhibits (TRAIN grouped-CV OOF predictions; TEST sealed until its prespec is frozen)."""
from __future__ import annotations

from ..paths import OUT, N_POOLS as _NTR, N_TEST_POOLS as _NTE

import os

# MIFE_DPROBE_OUT: pipeline tests only (synthetic predictions in a scratch folder); never set for real results
EVAL_DIR = __import__("pathlib").Path(os.environ["MIFE_DPROBE_OUT"]) if os.environ.get("MIFE_DPROBE_OUT") else OUT
SPLIT = os.environ.get("MIFE_DPROBE_SPLIT", "train")  # "test": only after the difficulty TEST prespec (kdata.check_test)
if SPLIT == "test" and not os.environ.get("MIFE_DPROBE_OUT"):
    EVAL_DIR = OUT / "test"
N_POOLS = _NTR if SPLIT == "train" else _NTE
TRAIN_OOF_DIR = OUT / "v2" / "predictions"
