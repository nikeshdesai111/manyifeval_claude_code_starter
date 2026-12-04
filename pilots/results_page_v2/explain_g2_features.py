"""G2 features (TRAIN only): single-instruction behaviour of each (task, exact instruction) cell, from the stored k = 1
responses (one prompt, 5 responses per cell). Nothing is generated or verified again; the checker's count / distance is
recomputed on the stored text with the awkwardness spec's measures.

  s_rate   k = 1 violation rate (stored verifier outcome), 5 responses
  s_shr    s_rate shrunk towards its type mean (beta-binomial, method of moments within type, TRAIN cells)
  s_dist   mean distance to compliance of the k = 1 responses (measures.distance; none for title, quotation)
  *_a/_b   responses {0,1} / {2,3,4}, for reliability
Writes results/k10_paper/explain/features/g2_cell_<model>.parquet and tables/g2_feature_reliability.csv.
  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_g2_features.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HK = ROOT / "pilots" / "high_k" / "data"
FEAT = ROOT / "results" / "k10_paper" / "explain" / "features"
sys.path.insert(0, str(ROOT / "pilots" / "awkwardness" / "code"))
import measures as M  # noqa: E402
from mife import source as _S  # noqa: E402,F401
GENS = ("llama", "gemma2b", "gemma9b")
import os
SPLIT = os.environ.get("MIFE_K10_SPLIT", "train")
sys.path.insert(0, str(HERE)); import explain_guard; explain_guard.require_freeze(SPLIT)
SFX = "" if SPLIT == "train" else "_test"
EOT = "<end_of_turn>"

rules = {}
for l in (HK / "inputs" / "pools.jsonl").open():
    e = json.loads(l)
    for r in e["rules"]:
        rules[r["rule_id"]] = r
rel = []
for g in GENS:
    V = pd.read_parquet(HK / "verification" / f"{g}_{SPLIT}.parquet",
                        columns=["prompt_id", "sample_index", "group_id", "task_key", "k", "rule_id", "type_id", "violated"])
    V = V[V.k == 1]
    want = set(V.prompt_id)
    parts = []
    for f in sorted((HK / "generations" / g).glob("shard_*.parquet")):
        t = pq.read_table(f, columns=["prompt_id", "sample_index", "response_text"]).to_pandas()
        t = t[t.prompt_id.isin(want)]
        if len(t):
            parts.append(t)
    T = pd.concat(parts).drop_duplicates(["prompt_id", "sample_index"])
    V = V.merge(T, on=["prompt_id", "sample_index"], how="left", validate="one_to_one")
    assert V.response_text.notna().all() and len(V) == V.task_key.nunique() * 50, (len(V), V.response_text.isna().sum())
    def dist(r):
        d = M.distance(r.type_id, rules[r.rule_id]["kwargs"], r.response_text.split(EOT, 1)[0])
        return np.nan if d is None else float(d)
    V["dist"] = [dist(r) for r in V.itertuples()]
    V["h"] = np.where(V.sample_index < 2, "a", "b")
    key = ["group_id", "task_key", "rule_id", "type_id"]
    C = V.groupby(key).agg(s_rate=("violated", "mean"), s_dist=("dist", "mean")).reset_index()
    for h in "ab":
        C = C.merge(V[V.h == h].groupby(key).agg(**{f"s_rate_{h}": ("violated", "mean"), f"s_dist_{h}": ("dist", "mean")}).reset_index(), on=key)
    # beta-binomial shrinkage within type (n = 5)
    C["s_shr"] = np.nan
    REF = C if SPLIT == "train" else pd.read_parquet(FEAT / f"g2_cell_{g}.parquet")  # shrinkage constants from TRAIN cells
    for ty, d in C.groupby("type_id"):
        ref = REF[REF.type_id == ty]
        m, v, n = ref.s_rate.mean(), ref.s_rate.var(), 5
        bin_v = m * (1 - m) / n
        w = 0.0 if v <= 0 else float(np.clip((v - bin_v) / (v * (1 - 1 / n)) if v > 0 else 0, 0, 1))  # share of variance that is signal
        C.loc[d.index, "s_shr"] = m + w * (d.s_rate - m)
        for f in ("s_rate", "s_dist"):
            a = d[f + "_a"] - d.groupby("rule_id")[f + "_a"].transform("mean")
            b = d[f + "_b"] - d.groupby("rule_id")[f + "_b"].transform("mean")
            ok = a.notna() & b.notna()
            r = np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 3 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan
            rel.append({"model": g, "type_id": ty, "feature": f, "n_cells": int(ok.sum()), "mean": d[f].mean(),
                        "within_rule_sd": float((d[f] - d.groupby("rule_id")[f].transform("mean")).std()),
                        "split_r_2v3": r, "shrink_weight": w if f == "s_rate" else np.nan})
    C.to_parquet(FEAT / f"g2_cell_{g}{SFX}.parquet")
    print(g, "done", len(C), flush=True)
R = pd.DataFrame(rel)
R.to_csv(HERE / "tables" / f"g2_feature_reliability{SFX}.csv", index=False)
with pd.option_context("display.width", 220):
    print(R.pivot_table(index="type_id", columns=["feature", "model"], values="split_r_2v3").round(2).to_string())
    print(R[R.feature == "s_rate"].pivot(index="type_id", columns="model", values="shrink_weight").round(2).to_string())
