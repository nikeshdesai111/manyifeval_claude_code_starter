"""Verify every distractor-pilot response on every included rule with the repo's OFFICIAL verifier (unchanged).

    PYTHONPATH=src .venv/bin/python pilots/distractors/code/verify.py llama qwen     # from the repo root
Same call as the main run (src/mife/verify_stage.run -> mife.verifier.verify(response, [(type_id, kwargs)], task_text)).
Reads pilots/distractors/data/{inputs,generations}/ and writes only pilots/distractors/data/verification/<model>.parquet.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from mife import verifier
from mife.config import ROOT

PILOT = ROOT / "pilots" / "distractors"
INP = PILOT / "data" / "inputs"
OUT = PILOT / "data" / "verification"
N_SAMPLES = 10


def load_gens(m: str) -> pd.DataFrame:
    cols = ["prompt_id", "sample_index", "response_text", "hit_max_tokens", "settings_hash"]
    g = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted((PILOT / "data/generations" / m).glob("shard_*.parquet"))])
    assert g.settings_hash.nunique() == 1
    assert not g.duplicated(["prompt_id", "sample_index"]).any()
    return g


def run(m: str) -> pd.DataFrame:
    P = pd.read_parquet(INP / "prompts.parquet").set_index("prompt_id")
    R = pd.read_parquet(INP / "prompt_rules.parquet").sort_values(["prompt_id", "position"])
    rl = {p: list(zip(d.type_id, d.kwargs_json.map(json.loads), d.position, d.is_format)) for p, d in R.groupby("prompt_id")}
    g = load_gens(m)
    assert len(g) == len(P) * N_SAMPLES, len(g)
    rows = []
    for r in g.itertuples():
        rules = rl[r.prompt_id]
        v = verifier.verify(r.response_text, [(t, kw) for t, kw, _, _ in rules], P.at[r.prompt_id, "task_text"])
        assert len(v) == P.at[r.prompt_id, "k"]
        for (t, _, pos, fmt), vi in zip(rules, v):
            rows.append((r.prompt_id, r.sample_index, pos, t, fmt, not bool(vi), bool(r.hit_max_tokens)))
    out = pd.DataFrame(rows, columns=["prompt_id", "sample_index", "position", "type_id", "is_format", "followed",
                                      "hit_max_tokens"])
    out.insert(1, "base_prompt_id", out.prompt_id.map(P.base_prompt_id))
    out.insert(2, "distractor_level", out.prompt_id.map(P.distractor_level))
    out["verifier_version"] = verifier.VERIFIER_VERSION
    assert len(out) == len(R) * N_SAMPLES
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / f"{m}.parquet")
    return out


def summarise(m: str, v: pd.DataFrame) -> None:
    v = v.assign(viol=~v.followed, rule_class=v.is_format.map({True: "format", False: "other"}))
    lv = ["d0", "d1k", "d4k"]
    a = v.pivot_table(index="rule_class", columns="distractor_level", values="viol", aggfunc="mean")[lv]
    t = v[v.is_format].pivot_table(index="type_id", columns="distractor_level", values="viol", aggfunc="mean")[lv]
    n = v[v.is_format].groupby("type_id").size().rename("n_checks")
    hm = v.drop_duplicates(["prompt_id", "sample_index"]).groupby("distractor_level").hit_max_tokens.mean()[lv]
    print(f"== {m}: violation rate by rule class and level (response x rule checks)\n{a.round(4)}")
    print(f"-- {m}: format types\n{t.round(4).join(n)}")
    print(f"-- {m}: share of responses at max_new_tokens\n{hm.round(4).to_dict()}")


if __name__ == "__main__":
    for m in sys.argv[1:] or ["llama", "qwen"]:
        summarise(m, run(m))
