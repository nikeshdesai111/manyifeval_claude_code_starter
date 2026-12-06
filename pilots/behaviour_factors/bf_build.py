"""Behaviour-of-factors investigation (TRAIN only, exploratory, 2026-12-05). Isolated: reads frozen inputs and saved
out-of-fold predictions, writes only under pilots/behaviour_factors/.

Builds, per model, one wide table: a row is (instruction list, slot); the three tasks of the pool are columns.
  ya, yb   violation rate in responses {0,1} and {2,3,4}  (n,3)      y = all five
  B2, H2, B2T, H2T   out-of-fold predicted probabilities            (n,3)
  PYTHONPATH=src .venv/bin/python pilots/behaviour_factors/bf_build.py llama gemma2b gemma9b
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from mife.k10paper import kdata
from mife.k10paper.paths import OUT, VERIF
from mife import splits
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"


def build(gen):
    P = kdata.prompts("train")
    assert not (set(P.group_id) & splits.test_groups())
    P["list"] = P.prompt_id.str.rsplit("-t", n=1).str[0]
    tk = P.groupby("group_id").task_key.transform(lambda s: pd.factorize(s, sort=True)[0])
    P["tix"] = tk
    PR = kdata.prompt_rules("train")[["prompt_id", "position", "rule_id", "type_id"]]
    V = pd.read_parquet(VERIF / f"{gen}_train.parquet", columns=["prompt_id", "sample_index", "position", "rule_id", "violated"])
    V["h"] = np.where(V.sample_index < 2, "va", "vb")
    L = V.pivot_table(index=["prompt_id", "position", "rule_id"], columns="h", values="violated", aggfunc="sum").reset_index()
    d = PR.merge(L, on=["prompt_id", "position", "rule_id"], validate="one_to_one")
    for name, f in {"B2": OUT / "v2/predictions" / gen / "obj1/B2.parquet", "H2": OUT / "v2/predictions" / gen / "obj1/H2.parquet",
                    "B2T": OUT / "explain/predictions" / gen / "B2+T.parquet", "H2T": OUT / "explain/predictions" / gen / "H2+T.parquet"}.items():
        x = pd.read_parquet(f, columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": name})
        d = d.merge(x, on=["prompt_id", "position", "rule_id"], validate="one_to_one")
    d = d.merge(P[["prompt_id", "list", "tix", "group_id", "k", "subset_id"]], on="prompt_id", validate="many_to_one")
    assert len(d) == 2746500 and d.tix.isin([0, 1, 2]).all()
    d["ya"], d["yb"] = d.va / 2.0, d.vb / 3.0
    key = ["list", "position"]
    w = d.pivot_table(index=key + ["group_id", "k", "subset_id", "rule_id", "type_id"], columns="tix", values=["ya", "yb", "B2", "H2", "B2T", "H2T"])
    assert len(w) == len(d) // 3 and not w.isna().any().any()
    w.columns = [f"{a}{b}" for a, b in w.columns]
    w = w.reset_index()
    T = P[P.tix == 0][["list", "ordered_type_ids"]].copy()
    T["types"] = T.ordered_type_ids.map(lambda x: "|".join(x))
    w = w.merge(T[["list", "types"]], on="list", validate="many_to_one")
    w.to_parquet(CACHE / f"wide_{gen}.parquet")
    print(gen, len(w), "rows;", w.group_id.nunique(), "pools; mean rate", round(float((d.va + d.vb).sum() / (5 * len(d))), 4), flush=True)


if __name__ == "__main__":
    print(list(kdata.prompts("train").columns))
    for g in sys.argv[1:]:
        build(g)
