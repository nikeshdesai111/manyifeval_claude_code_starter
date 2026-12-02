"""SYNTHETIC test data for the difficulty probe pipeline (tests only; never a result).

Writes, under MIFE_DPROBE_ROOT (refuses without it): a link to the real frozen inputs, a copy of the real folds,
synthetic verification labels for TRAIN prompts (5 responses per prompt-rule row, risk driven by rule level, task
step level, k, position and a per-rule offset), and raw feature shards in the exact features.py format (BF16 bits,
tiny widths) whose hidden state carries a noisy copy of the latent risk. Shared BGE blocks are written directly
(small width) so CV can run without the encoder.

    MIFE_DPROBE_ROOT=/tmp/x PYTHONPATH=src python -m mife.difficulty.probe.synth llama
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

D_H, L_A, H_A, D_E = 12, 2, 3, 10


def _bits(x: np.ndarray) -> np.ndarray:
    import torch
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def main(models: list[str], seed: int = 7) -> None:
    root = os.environ.get("MIFE_DPROBE_ROOT")
    assert root, "synthetic data only under MIFE_DPROBE_ROOT"
    from ...config import ROOT as REPO
    from . import paths
    inp = paths.INP
    inp.parent.mkdir(parents=True, exist_ok=True)
    if not inp.exists():
        inp.symlink_to(REPO / "data" / "difficulty" / "main" / "inputs_steps")
    paths.FOLDS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "results" / "difficulty" / "cv" / "folds.json", paths.FOLDS)
    from . import kdata
    P, PR = kdata.prompts("train"), kdata.prompt_rules("train")
    rng = np.random.default_rng(seed)
    rules = PR.rule_id.unique()
    roff = dict(zip(rules, rng.normal(0, 0.8, len(rules))))
    tl = P.set_index("prompt_id").task_level
    lvl = {"easy": -1.6, "medium": -0.9, "hard": -0.2}
    stp = {"s02": 0.0, "s12": 0.15, "s20": 0.3}
    z = (PR.level.map(lvl).values + PR.prompt_id.map(tl).map(stp).values + 0.08 * PR.k.values
         + 0.15 * (PR.position.values == PR.k.values) + PR.rule_id.map(roff).values)
    risk = 1 / (1 + np.exp(-z))
    for m in models:
        out = paths.VERIF
        out.mkdir(parents=True, exist_ok=True)
        R = PR.loc[PR.index.repeat(5), ["prompt_id", "position", "rule_id", "group_id", "split", "type_id", "level"]].copy()
        R["sample_index"] = np.tile(np.arange(5), len(PR))
        R["passed"] = rng.random(len(R)) >= np.repeat(risk, 5)
        R["response_id"] = m + ":" + R.prompt_id + ":s" + R.sample_index.map("{:02d}".format)
        R.rename(columns={"group_id": "seed_id"}).to_parquet(out / f"{m}_train.parquet")
        # raw feature shards (features.py format); prompt-level latent = mean rule risk logit of the prompt
        fdir = paths.FEAT_SRC / m
        fdir.mkdir(parents=True, exist_ok=True)
        tok = pd.read_parquet(inp / f"tokenized_{m}.parquet", columns=["prompt_id", "rule_token_spans", "rendered_sha256", "n_input_tokens"]).set_index("prompt_id")
        zp = pd.Series(z, index=PR.index).groupby(PR.prompt_id).mean().reindex(P.prompt_id).values
        zr = {}
        for (pid, pos), v in zip(zip(PR.prompt_id, PR.position), z):
            zr[(pid, pos)] = v
        for s0 in range(0, len(P), 5000):
            sp = P.prompt_id.values[s0:s0 + 5000]
            n = len(sp)
            H = rng.normal(0, 1, (n, 5, D_H)).astype(np.float32)
            H[:, :, 0] += zp[s0:s0 + n, None] * 1.5
            MX = rng.normal(0, 1, (n, L_A, H_A, 10)).astype(np.float32)
            MK = np.zeros((n, 10), bool)
            ks = P.k.values[s0:s0 + n]
            for i, (pid, k) in enumerate(zip(sp, ks)):
                MK[i, :k] = True
                for j in range(k):
                    MX[i, 0, 0, j] += zr[(pid, j + 1)]
            name = f"c00_jsynth_{s0 // 5000:04d}"
            np.save(fdir / f"hidden_{name}.npy", _bits(H))
            np.savez(fdir / f"attn_{name}.npz", max_bits=_bits(MX), sum_fp16=MX.astype(np.float16), mask=MK)
            idx = pd.DataFrame({"prompt_id": sp, "row": np.arange(n), "rendered_sha256": tok.loc[sp, "rendered_sha256"].values,
                                "n_input_tokens": tok.loc[sp, "n_input_tokens"].values,
                                "rule_token_spans": [[list(x) for x in t] for t in tok.loc[sp, "rule_token_spans"]]})
            idx.assign(shard=name, model_key=m).to_parquet(fdir / f"index_{name}.parquet")
    # shared BGE blocks, written directly (tiny width, prompt latent visible to B1/B2 only weakly)
    from . import features as F
    sd = F.d(None)
    EP = rng.normal(0, 1, (len(P), D_E)).astype(np.float32)
    EP[:, 0] += 0.5 * pd.Series(z, index=PR.index).groupby(PR.prompt_id).mean().reindex(P.prompt_id).values
    np.save(sd / "EP.npy", EP)
    rk = PR.drop_duplicates("rule_id")[["rule_id", "rule_text"]].sort_values("rule_id").reset_index(drop=True)
    ER = rng.normal(0, 1, (len(rk), D_E)).astype(np.float32)
    ER[:, 0] += rk.rule_id.map(roff).values
    np.save(sd / "ER.npy", ER)
    rk.to_parquet(sd / "ER_keys.parquet")
    (sd / "EP.npy.meta.json").write_text(json.dumps({"synthetic": True}))
    print(json.dumps({"root": root, "models": models, "prompts": len(P), "rule_rows": len(PR)}))


if __name__ == "__main__":
    main(sys.argv[1].split(","))
