"""Held-out counterpart of bf_build.py for PRESPEC_strength_order (only under the hashed specification).
One row per (instruction list, slot) of the 22 held-out pools; the pool's three tasks as columns:
obs = violation rate over the five responses, B2 / H2 = held-out probabilities of the frozen all-training fits.
  MIFE_K10_SPLIT=test PYTHONPATH=src:pilots/behaviour_factors python pilots/behaviour_factors/bf_build_test.py llama gemma2b gemma9b
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bf_guard2
bf_guard2.require_named("test", "PRESPEC_strength_order")
import numpy as np, pandas as pd
from mife.k10paper import kdata
from mife.k10paper.paths import OUT


def build(gen):
    kdata.check_test_model(gen)
    P = kdata.prompts("test")
    P["list"] = P.prompt_id.str.rsplit("-t", n=1).str[0]
    P["tix"] = P.groupby("group_id").task_key.transform(lambda s: pd.factorize(s, sort=True)[0])
    d = kdata.labels_prompt_rule(gen, "test")[["prompt_id", "position", "rule_id", "type_id", "v", "n"]]
    d["obs"] = d.v / d.n
    for name in ("B2", "H2"):
        x = pd.read_parquet(OUT / "test" / "predictions" / gen / "obj1" / f"{name}.parquet", columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": name})
        d = d.merge(x, on=["prompt_id", "position", "rule_id"], validate="one_to_one")
    d = d.merge(P[["prompt_id", "list", "tix", "group_id", "k", "subset_id", "is_original"]], on="prompt_id", validate="many_to_one")
    assert d.tix.isin([0, 1, 2]).all()
    w = d.pivot_table(index=["list", "position", "group_id", "k", "subset_id", "is_original", "rule_id", "type_id"], columns="tix", values=["obs", "B2", "H2"])
    assert len(w) * 3 == len(d) and not w.isna().any().any()
    w.columns = [f"{a}{b}" for a, b in w.columns]
    w = w.reset_index()
    T = P[P.tix == 0][["list", "ordered_type_ids"]].copy()
    T["types"] = T.ordered_type_ids.map(lambda x: "|".join(x))
    w = w.merge(T[["list", "types"]], on="list", validate="many_to_one")
    w.to_parquet(HERE / "cache" / f"wide_{gen}_test.parquet")
    print(gen, len(w), "rows;", w.group_id.nunique(), "pools", flush=True)


if __name__ == "__main__":
    for g in sys.argv[1:]:
        build(g)
