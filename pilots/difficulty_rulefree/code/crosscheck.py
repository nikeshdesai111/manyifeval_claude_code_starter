"""Cross-check the distances against the frozen checkers on real model text (TRAIN responses only).

    python pilots/difficulty_rulefree/code/crosscheck.py --per-model 3000

Samples TRAIN responses of the main step build (chunks 0-9 are TRAIN prompts; the split column is also checked),
runs every rule of each response's prompt through the frozen checker and through measures.distance, and reports any
pair where "distance <= 0" and "checker passes" disagree. Reads response text and the rules' parameters only; no
outcome is summarised or saved beyond the agreement count. Writes results/difficulty/rulefree/crosscheck.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measures as MS  # noqa: E402

from mife.config import ROOT  # noqa: E402

MAIN = ROOT / "data" / "difficulty" / "main"
EOT = "<end_of_turn>"


def main(per_model: int) -> None:
    from mife.difficulty import checkers as C
    PR = pd.read_parquet(MAIN / "inputs_steps" / "prompt_rules.parquet",
                         columns=["prompt_id", "type_id", "kwargs_json", "split"])
    train_ids = set(PR.loc[PR.split == "train", "prompt_id"])
    rules = PR.groupby("prompt_id")[["type_id", "kwargs_json"]].apply(lambda d: list(zip(d.type_id, d.kwargs_json)))
    out, rng = {}, np.random.default_rng(20261202)
    for m in ("gemma2b", "llama", "gemma9b"):
        files = sorted(f for f in (MAIN / "betty_steps" / "generations" / m).glob("shard_c0*.parquet")
                       if re.match(r"shard_c0\d_", f.name))
        files = list(rng.choice(files, size=min(12, len(files)), replace=False))
        G = pd.concat([pd.read_parquet(f, columns=["prompt_id", "response_text"]) for f in files])
        G = G[G.prompt_id.isin(train_ids)]
        G = G.sample(n=min(per_model, len(G)), random_state=20261202)
        n, bad = 0, []
        for p, text in zip(G.prompt_id, G.response_text):
            text = text.split(EOT, 1)[0] if m.startswith("gemma") else text
            for ty, kw in rules[p]:
                kw = json.loads(kw)
                n += 1
                if (MS.distance(ty, text, kw) <= 0) != C.check(ty, text, kw).passed:
                    bad.append({"prompt_id": p, "type_id": ty, "kwargs": kw})
        out[m] = {"responses": int(len(G)), "rule_checks": n, "disagreements": len(bad), "examples": bad[:5]}
        print(m, out[m]["responses"], "responses,", n, "rule checks,", len(bad), "disagreements", flush=True)
    res = ROOT / "results" / "difficulty" / "rulefree"
    res.mkdir(parents=True, exist_ok=True)
    (res / "crosscheck.json").write_text(json.dumps(out, indent=1))
    assert all(v["disagreements"] == 0 for v in out.values()), "distance and checker disagree on real text"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-model", type=int, default=3000)
    main(ap.parse_args().per_model)
