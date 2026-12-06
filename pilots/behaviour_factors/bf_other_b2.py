"""Task-instruction decomposition (context-averaged / context-dependent; pilots/results_page_v2/explain_b2.py, unchanged)
with another model's hidden state substituted for one of the two predictors. Isolated outputs. TRAIN: per-type slopes
fitted out of fold and saved; HELD-OUT (only under the hashed PRESPEC_other_model): saved all-training slopes applied.
  pairing text_vs_other : "H2" := other-model state  -> edge = text error - other-state error
  pairing other_vs_own  : "B2" := other-model state  -> edge = other-state error - own-state error
Writes pilots/behaviour_factors/tables/explain_b2_train_<pairing>.csv (slopes under tables/coefs/).
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/behaviour_factors python pilots/behaviour_factors/bf_other_b2.py <pairing>
"""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bf_guard2
bf_guard2.require_named(os.environ.get("MIFE_K10_SPLIT", "train"), "PRESPEC_other_model")   # before any data import
import pandas as pd
sys.path.insert(0, str(HERE.parent / "results_page_v2"))
import explain_base as XB
import explain_b2 as B2
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
import bf_other as BO   # only for PRIMARY and xfile; importing does not run it
pairing = sys.argv[1]
col = {"text_vs_other": "H2", "other_vs_own": "B2"}[pairing]
orig = common.data


def data(gen):
    d = orig(gen)
    x = pd.read_parquet(BO.xfile(gen, BO.PRIMARY[gen]), columns=["prompt_id", "position", "rule_id", "selected"])
    s = x.set_index(["prompt_id", "position", "rule_id"]).selected
    v = s.reindex(pd.MultiIndex.from_frame(d[["prompt_id", "position", "rule_id"]])).values
    assert not pd.isna(v).any()
    d[col] = v
    return d


common.data = data
XB.install = lambda: None
XB.SUF = "_" + pairing
B2.OUT = HERE / "tables"
B2.COEF = HERE / "tables" / "coefs"
if __name__ == "__main__":
    B2.main()
