"""Step-strength pilot analysis (configs/difficulty/step_strength_test.yaml). Run once, after `pilot verify`:

    PYTHONPATH=src:.pydeps python -m mife.difficulty.stepstrength --run stepstrength_v1

Reuses the task-strength logit / AME / seed-cluster bootstrap (taskstrength.py) with step levels in place of the
easy/medium/hard task levels, plus the pre-registered manipulation check (task accuracy) and level-selection rule.
"""
from __future__ import annotations

import argparse
import glob
import json
import re

import numpy as np
import pandas as pd

from . import taskstrength as TS
from .catalog import ROOT

MAX_NEW = 2048
MODELS = ("gemma2b", "llama", "gemma9b")


def answer_forms(ans: str, kind: str) -> list[str]:
    if kind == "time":
        h, m = map(int, ans.split(":"))
        h12 = h % 12 or 12
        ap = "pm" if h >= 12 else "am"
        return [f"{h}:{m:02d}", f"{h:02d}:{m:02d}", f"{h12}:{m:02d} {ap}", f"{h12}:{m:02d}{ap}", f"{h12}:{m:02d} {ap[0]}.{ap[1]}."]
    v = re.sub(r"[^\d]", "", ans)
    return [f"{int(v):,}", v]


def correct(response: str, ans: str, kind: str) -> bool:
    r = response.lower()
    for f in answer_forms(ans, kind):
        if re.search(r"(?<![\d:,.])" + re.escape(f.lower()) + r"(?![\d,]*\d)", r):
            return True
    return False


def evaluate_levels(D: pd.DataFrame, hard: str, base: str = "s02", n_boot: int = 2000, seed: int = 2026113015,
                    with_response_tokens: bool = True) -> dict:
    d = D[D.tlev.isin([base, hard])].copy()
    d["tlev"] = d.tlev.map({base: "easy", hard: "hard"})
    if not with_response_tokens:
        d["response_tokens"] = 0.0
    r = TS.evaluate(d, n_boot=n_boot, seed=seed)
    return {"ame_pp": round(100 * r["ame"], 2), "ci90_pp": [round(100 * x, 2) for x in r["ci90"]],
            "se_pp": round(100 * r["se"], 2), "passes": r["passes"]}


def analyze(run: str = "stepstrength_v1", n_boot: int = 2000) -> dict:
    base = ROOT / "data" / "difficulty" / "pilot" / run
    V = pd.read_parquet(base / "verification.parquet")
    shards = glob.glob(str(base / "betty" / "generations" / "*" / "shard_*.parquet"))
    G = pd.concat([pd.read_parquet(f) for f in shards])
    G = G[["prompt_id", "model_key", "sample_index", "n_output_tokens", "response_text"]].copy()
    G["text"] = G.pop("response_text").str.split("<end_of_turn>", n=1).str[0]   # as pilot.verify (Gemma EOT cut)
    tok = pd.concat([pd.read_parquet(base / "inputs" / f"tokenized_{m}.parquet", columns=["prompt_id", "n_input_tokens"])
                     .assign(model_key=m) for m in MODELS])
    P = pd.read_parquet(base / "inputs" / "prompts.parquet")[["prompt_id", "seed_id", "task_id", "task_level", "level",
                                                             "type_id"]].rename(columns={"level": "rule_level"})
    tasks = {}
    for f in glob.glob(str(ROOT / "data" / "difficulty" / "tasks_steps" / "*" / "tasks.json")):
        for t in json.load(open(f)):
            tasks[t["task_id"]] = t
    D = (V.drop(columns=["type_id", "level", "task_id"], errors="ignore")
          .merge(G, on=["prompt_id", "model_key", "sample_index"]).merge(tok, on=["prompt_id", "model_key"])
          .merge(P, on="prompt_id"))
    D = D.assign(seed=D.seed_id, tlev=D.task_level, viol=(~D.passed).astype(float),
                 prompt_tokens=D.n_input_tokens, response_tokens=D.n_output_tokens,
                 truncated=(D.n_output_tokens >= MAX_NEW))
    D["correct"] = [correct(str(x), tasks[t]["answer"], tasks[t]["kind"]) for x, t in zip(D.text, D.task_id)]
    levels = sorted(D.tlev.unique(), key=lambda s: int(s[1:]))
    by = lambda col: {m: {l: round(100 * float(D[(D.model_key == m) & (D.tlev == l)][col].mean()), 1) for l in levels}
                      for m in sorted(D.model_key.unique())}
    acc, trunc = by("correct"), by("truncated")
    ok20 = "s20" in levels and all(trunc[m]["s20"] < 5 for m in trunc) and acc.get("llama", {}).get("s20", 0) >= 10
    hard = "s20" if ok20 else "s12"
    final_levels = ["s02", "s06", hard]
    out = {"label": "pre-registered step-strength analysis", "n_rows": len(D), "levels": levels,
           "manipulation_check_accuracy_pct": acc, "truncation_pct": trunc,
           "mean_response_tokens": {m: {l: round(float(D[(D.model_key == m) & (D.tlev == l)].response_tokens.mean()), 1)
                                        for l in levels} for m in sorted(D.model_key.unique())},
           "level_selection": {"hard": hard, "final_levels": final_levels, "s20_passed_rule": bool(ok20)},
           "raw_violation_pct": {l: round(100 * float(D[D.tlev == l].viol.mean()), 1) for l in levels},
           "raw_violation_pct_by_model": by("viol"),
           "primary": evaluate_levels(D, hard, n_boot=n_boot),
           "primary_without_response_tokens": evaluate_levels(D, hard, n_boot=n_boot, with_response_tokens=False),
           "per_model": {m: evaluate_levels(D[D.model_key == m], hard, n_boot=n_boot) for m in sorted(D.model_key.unique())},
           "violation_by_rule_level_x_step": {rl: {l: round(100 * float(D[(D.rule_level == rl) & (D.tlev == l)].viol.mean()), 1)
                                                   for l in levels} for rl in ("easy", "medium", "hard")}}
    (ROOT / "results" / "difficulty" / f"{run}_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="stepstrength_v1")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    analyze(a.run, a.n_boot)
