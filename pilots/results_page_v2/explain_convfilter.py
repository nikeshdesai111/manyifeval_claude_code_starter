"""Sensitivity switch for the non-converged per-type heads (exploratory).
With MIFE_EXCL_NONCONV=1 contrasts served by a head that hit the iteration cap are dropped and outputs get the suffix
`_convcheck`. Default: no change.
  TRAIN     heads of the out-of-fold fits (tables/explain_blocks_nonconverged_train.csv: T, S+T*, B2+T*, H2+T): a contrast
            is dropped if its target (instruction type, pool fold) had such a head in any of these fits of that model.
  held-out  heads of the all-TRAIN fits used for the held-out predictions (tables/explain_fit_test_convergence.csv,
            column `heads`): a contrast is dropped if its target instruction type had such a head in T, B2+T or H2+T
            of that model. (Read only inside a held-out run; the table holds fit diagnostics, no outcomes.)"""
import os
from pathlib import Path
import pandas as pd
ON = os.environ.get("MIFE_EXCL_NONCONV") == "1"
SFX = "_convcheck" if ON else ""
SPLIT = os.environ.get("MIFE_K10_SPLIT", "train")
_TB = Path(__file__).resolve().parent / "tables"
_N = pd.read_csv(_TB / ("explain_blocks_nonconverged_train.csv" if SPLIT == "train" else "explain_fit_test_convergence.csv")) if ON else None


def bad_types_heldout(gen):
    n = _N[(_N.generator == gen) & _N.predictor.isin(["T", "B2+T", "H2+T"]) & _N.heads.notna()]
    return {t for h in n.heads for t in str(h).split(";") if t}


def drop(D, gen):
    if not ON:
        return D
    if SPLIT != "train":
        return D[~D.type_id.isin(bad_types_heldout(gen))]
    from mife.k10paper import kdata
    fog = kdata.fold_of_group()
    n = _N[(_N.generator == gen) & ~_N.spec.str.startswith("XH2")]
    bad = set(zip(n.type_id, n.fold))
    keep = [(t, fog[g]) not in bad for t, g in zip(D.type_id, D.group_id)]
    return D[keep]
