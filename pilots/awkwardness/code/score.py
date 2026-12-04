"""Score rule-free responses into awkwardness cells (PRESPEC_awkwardness.md). Run on the Mac from the repo root:

    PYTHONPATH=src python pilots/awkwardness/code/score.py llama      # then gemma2b, gemma9b

For every task and every one of the 10 exact rules of its K10 pool: the official verifier and the continuous distance
(code/measures.py) on each of the task's 20 rule-free responses. Writes pilots/awkwardness/data/scores/<model>_cells.parquet,
one row per (task, exact rule), with full-sample and even/odd half-sample values. Reads no K10 rule-bearing response,
label or feature.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measures as M  # noqa: E402

EOT = "<end_of_turn>"
N_SAMPLES = 20


def awk_root() -> Path:
    from mife.config import ROOT
    return ROOT / "pilots" / "awkwardness"


def k10_pool_rules() -> dict[str, list[dict]]:
    from mife.config import ROOT
    out = {}
    for l in (ROOT / "pilots" / "high_k" / "data" / "inputs" / "pools.jsonl").open():
        e = json.loads(l)
        out[e["group_id"]] = e["rules"]
    return out


def clean(text: str) -> str:
    """Same cut as K10 verification for gemma9b: the text before the first literal <end_of_turn> (no-op otherwise)."""
    return text.split(EOT, 1)[0]


def response_rows(task: dict, rules: list[dict], responses: list[tuple[int, str]], verify) -> list[dict]:
    """One row per (response, rule): violated (official verifier) and the continuous distance."""
    rows = []
    rl = [(r["type_id"], r["kwargs"]) for r in rules]
    for i, text in responses:
        v = verify(text, rl, task_text=task["task_text"])
        for r, x in zip(rules, v):
            rows.append({"group_id": task["group_id"], "split": task["split"], "task_key": task["task_key"],
                         "rule_id": r["rule_id"], "type_id": r["type_id"], "sample_index": int(i), "violated": int(x),
                         "dist": M.distance(r["type_id"], r["kwargs"], text)})
    return rows


def aggregate(R: pd.DataFrame) -> pd.DataFrame:
    """Per (task, exact rule): binary awkwardness logit(1 - c), c = (passes + 0.5)/(n + 1), and the mean distance;
    the same on even and odd sample indices (halves for the reliability check)."""
    R = R.assign(passed=1 - R.violated, dist=R.dist.astype(float), half=np.where(R.sample_index % 2 == 0, "a", "b"))
    keys = ["group_id", "split", "task_key", "rule_id", "type_id"]

    def summ(d: pd.DataFrame, sfx: str) -> pd.DataFrame:
        g = d.groupby(keys, sort=True).agg(n=("passed", "size"), passes=("passed", "sum"), dist=("dist", "mean"))
        c = (g.passes + 0.5) / (g.n + 1)
        g["c"] = c
        g["a_bin"] = np.log((1 - c) / c)
        return g.add_suffix(sfx)
    out = summ(R, "")
    for h in ("a", "b"):
        out = out.join(summ(R[R.half == h], f"_{h}"))
    return out.reset_index()


def _score_task(args):
    task, rules, responses = args
    from mife.verifier import verify
    return response_rows(task, rules, responses, verify)


def main(model: str, workers: int) -> None:
    if M.simple_counts():
        raise SystemExit("MIFE_AWK_SIMPLE_COUNTS is for tests only; unset it for real scoring")
    root = awk_root()
    T = pd.read_parquet(root / "data" / "inputs" / "tasks.parquet")
    summary = json.loads((root / "data" / "inputs" / "build_summary.json").read_text())
    G = pd.concat([pd.read_parquet(f, columns=["prompt_id", "task_key", "sample_index", "response_text", "settings_hash",
                                               "hit_max_tokens", "n_output_tokens"])
                   for f in sorted((root / "data" / "generations" / model).glob("shard_*.parquet"))])
    assert G.settings_hash.nunique() == 1, "mixed generation settings"
    assert not G.duplicated(["task_key", "sample_index"]).any()
    n = summary["models"][model]["n_samples"]
    assert n == N_SAMPLES and G.groupby("task_key").size().eq(n).all() and set(G.task_key) == set(T.task_key)
    pools = k10_pool_rules()
    jobs = []
    for t in T.to_dict("records"):
        g = G[G.task_key == t["task_key"]].sort_values("sample_index")
        jobs.append((t, pools[t["group_id"]], [(i, clean(x)) for i, x in zip(g.sample_index, g.response_text)]))
    with Pool(workers) as p:
        R = pd.DataFrame([r for rows in p.map(_score_task, jobs, chunksize=4) for r in rows])
    assert len(R) == len(T) * n * 10
    out = aggregate(R).assign(model_key=model)
    d = root / "data" / "scores"
    d.mkdir(parents=True, exist_ok=True)
    out.to_parquet(d / f"{model}_cells.parquet")
    info = {"model": model, "cells": len(out), "responses": len(G), "eot_cut": int(G.response_text.str.contains(EOT, regex=False).sum()),
            "hit_max_tokens": int(G.hit_max_tokens.sum()), "mean_output_tokens": float(G.n_output_tokens.mean()),
            "natural_pass_rate_by_type": out.groupby("type_id").c.mean().round(3).to_dict()}
    (d / f"{model}_score_summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["gemma2b", "llama", "gemma9b"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    main(a.model, a.workers)
