"""Score rule-free responses into awkwardness cells (draft difficulty TEST pre-spec, 9.3). On the Mac, after the fetch:

    python pilots/difficulty_rulefree/code/score.py gemma2b      # then llama, gemma9b (PYTHONPATH=src:.pydeps)

For every task and every one of the 10 exact rules of its pool, on each of the task's 20 rule-free responses: the
frozen checker (pass / fail) and the continuous distance (measures.py). Gemma text is cut at the first literal
"<end_of_turn>", as in verification. Every row is checked: distance <= 0 exactly when the checker passes; any
mismatch stops the run. Also records, per response, whether the feature is absent (at_floor; sign-off F3). Writes data/difficulty/rulefree/scores/<model>_cells.parquet, one row per (task, exact rule)
with full-sample and even / odd half-sample values, and <model>_score_summary.json (also copied to
results/difficulty/rulefree/). Reads no rule-bearing response, label or feature.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate as GT  # noqa: E402
import measures as MS  # noqa: E402

from mife.config import ROOT  # noqa: E402

RF = ROOT / "data" / "difficulty" / "rulefree"
INP = RF / "inputs"
GEN = Path(os.environ.get("RF_GENERATIONS", RF / "betty" / "generations"))
OUT = RF / "scores"
RES = ROOT / "results" / "difficulty" / "rulefree"
MAIN = ROOT / "data" / "difficulty" / "main" / "inputs_steps"
EOT = "<end_of_turn>"
N_SAMPLES = 20


def pool_rules() -> dict[str, list[dict]]:
    return {json.loads(l)["seed_id"]: json.loads(l)["rules"] for l in (MAIN / "pools.jsonl").open()}


def rows_for(args):
    task, rules, responses = args
    from mife.difficulty import checkers as C
    out = []
    for i, text in responses:
        for r in rules:
            passed = bool(C.check(r["type_id"], text, r["kwargs"]).passed)
            d = MS.distance(r["type_id"], text, r["kwargs"])
            fl = MS.at_floor(r["type_id"], MS.quantity(r["type_id"], text, r["kwargs"]))
            out.append({"seed_id": task["seed_id"], "split": task["split"], "task_id": task["task_id"],
                        "level": task["level"], "rule_id": r["rule_id"], "type_id": r["type_id"],
                        "designed_difficulty": r["designed_difficulty"], "sample_index": int(i),
                        "passed": int(passed), "dist": float(d), "at_floor": fl})
    return out


def aggregate(R: pd.DataFrame) -> pd.DataFrame:
    """Per (task, exact rule): a_bin = logit(1 - c), c = (passes + 0.5) / (n + 1); mean distance; even / odd halves."""
    keys = ["seed_id", "split", "task_id", "level", "rule_id", "type_id", "designed_difficulty"]
    R = R.assign(half=np.where(R.sample_index % 2 == 0, "a", "b"))

    def summ(d, sfx):
        agg = dict(n=("passed", "size"), passes=("passed", "sum"), dist=("dist", "mean"))
        if "at_floor" in d:
            agg["floor_share"] = ("at_floor", "mean")
        g = d.groupby(keys, sort=True).agg(**agg)
        c = (g.passes + 0.5) / (g.n + 1)
        g["c"], g["a_bin"] = c, np.log((1 - c) / c)
        return g.add_suffix(sfx)
    out = summ(R, "")
    for h in ("a", "b"):
        out = out.join(summ(R[R.half == h], f"_{h}"))
    return out.reset_index()


def main(model: str, workers: int) -> None:
    T = pd.read_parquet(INP / "tasks.parquet")
    G = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_index", "response_text", "settings_hash",
                                               "hit_max_tokens", "n_output_tokens"])
                   for f in sorted((GEN / model).glob("shard_*.parquet"))])
    assert G.settings_hash.nunique() == 1, "mixed generation settings"
    assert not G.duplicated(["prompt_id", "sample_index"]).any(), "duplicate records"
    assert set(G.prompt_id) == set(T.prompt_id) and G.groupby("prompt_id").size().eq(N_SAMPLES).all(), "incomplete"
    cut = model.startswith("gemma")
    pools = pool_rules()
    jobs = []
    for t in T.to_dict("records"):
        g = G[G.prompt_id == t["prompt_id"]].sort_values("sample_index")
        texts = [x.split(EOT, 1)[0] if cut else x for x in g.response_text]
        jobs.append((t, pools[t["seed_id"]], list(zip(g.sample_index, texts))))
    with Pool(workers) as p:
        R = pd.DataFrame([r for rows in p.map(rows_for, jobs, chunksize=2) for r in rows])
    assert len(R) == len(T) * N_SAMPLES * 10
    bad = R[(R.dist <= 0) != (R.passed == 1)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows where distance and checker disagree, e.g.\n{bad.head(10).to_string()}")
    cells = aggregate(R).assign(model_key=model)
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(OUT / f"{model}_cells.parquet")
    info = {"model": model, "cells": len(cells), "responses": len(G),
            "eot_in_text": int(G.response_text.str.contains(EOT, regex=False).sum()),
            "hit_max_tokens": int(G.hit_max_tokens.sum()), "mean_output_tokens": float(G.n_output_tokens.mean()),
            "distance_checker_agreement": "all rows",
            "natural_pass_rate_by_type": cells.groupby("type_id").c.mean().round(3).to_dict(),
            "natural_pass_rate_by_level": cells.groupby("designed_difficulty").c.mean().round(3).to_dict(),
            # sign-off F3 (2026-12-03): share of rule-free responses showing none of the feature, and of TRAIN rule
            # instances at floor (awkwardness identical across the pool's three tasks); descriptive
            "floor_share_responses_by_type": R.groupby("type_id").at_floor.mean().round(3).dropna().to_dict(),
            "floor_share_train_instances_by_type": GT.floor_table(cells).set_index("type_id").floor_share.round(3).to_dict()}
    (OUT / f"{model}_score_summary.json").write_text(json.dumps(info, indent=1))
    shutil.copy2(OUT / f"{model}_score_summary.json", RES / f"{model}_score_summary.json")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["gemma2b", "llama", "gemma9b"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    main(a.model, a.workers)
