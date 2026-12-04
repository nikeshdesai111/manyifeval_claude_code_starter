"""Baseline switch for the task-explanation analyses (owner's decision 2026-12-04: use the table-augmented pair throughout).

MIFE_EXPLAIN_BASE=table  -> the columns "B2" and "H2" returned by mife.k10paper.ev.common.data are replaced by the
table-augmented predictors B2+T and H2+T (PRESPEC_table_baseline_ADDENDUM.md): TRAIN out-of-fold predictions from
explain_fit.py, held-out predictions from the all-TRAIN fits of explain_fit_test.py. Every table and coefficient file
gets the suffix "_tbl", so the original files are never overwritten. Unset: nothing changes.
On the held-out pools the table mode additionally requires PRESPEC_table_throughout_ADDENDUM.md to be hashed.
"""
import hashlib, os
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
TABLE = os.environ.get("MIFE_EXPLAIN_BASE", "") == "table"
SUF = "_tbl" if TABLE else ""
MAP = {"B2": "B2+T", "H2": "H2+T"}


def install():
    if not TABLE:
        return
    from mife.k10paper.ev import common
    from mife.k10paper.ev.paths import SPLIT
    from mife.k10paper.paths import OUT as KOUT
    if SPLIT == "test":
        spec, sha = HERE / "PRESPEC_table_throughout_ADDENDUM.md", HERE / "PRESPEC_table_throughout_ADDENDUM.sha256"
        if not (spec.exists() and sha.exists()) or hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
            raise SystemExit("TEST refused: PRESPEC_table_throughout_ADDENDUM.md is not hashed or has changed")
    pdir = KOUT / "explain" / ("predictions" if SPLIT == "train" else "predictions_test")
    orig = common.data
    if getattr(orig, "_tbl", False):
        return

    def data(gen):
        d = orig(gen)
        key = pd.MultiIndex.from_frame(d[["prompt_id", "position", "rule_id"]])
        for old, new in MAP.items():
            x = pd.read_parquet(pdir / gen / f"{new}.parquet", columns=["prompt_id", "position", "rule_id", "selected"])
            s = x.set_index(["prompt_id", "position", "rule_id"]).selected
            assert s.index.is_unique
            v = s.reindex(key).values
            assert not pd.isna(v).any(), (gen, new)
            d[old] = v
        return d
    data._tbl = True
    common.data = data
    print("BASELINE: table-augmented pair (B2 := B2+T, H2 := H2+T)", flush=True)
