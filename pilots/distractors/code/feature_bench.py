"""Time the run-main pre-generation feature extractor (mife.introspect: HF eager, BF16, Apple MPS) on pilot prompts.

    PYTHONPATH=src .venv/bin/python pilots/distractors/code/feature_bench.py llama [--n 10]   # from the repo root
Cost check only: no features are saved. The per-prompt work is the body of mife.introspect.run (one forward pass with
hidden states + eager attentions, final-token hidden stack to BF16 bits, final-token attention sum/mean over each rule
span and the task span, row-sum check), using the model loader and helpers imported unchanged from mife.introspect.
Reads pilots/distractors/data/inputs/tokenized_<model>.parquet; writes only pilots/distractors/data/feature_bench/.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time

import numpy as np
import pandas as pd

from mife import introspect as I
from mife.config import ROOT

PILOT = ROOT / "pilots" / "distractors"
INP = PILOT / "data" / "inputs"
OUT = PILOT / "data" / "feature_bench"
LEVELS = ("d0", "d1k", "d4k")
SEED = 20261126


def one(model, r, device, captured, n_layers, lean=False, keep=None):
    """lean=False: exactly mife.introspect.run (output_attentions=True keeps every layer's full attention tensor).
    lean=True: same eager forward pass, but a hook on each self_attn module keeps only the final-token attention row
    of the weights that module computed (HF eager attention always returns them; the decoder layer discards them),
    so the full tensors are freed layer by layer. The returned statistics are computed identically."""
    import torch
    ids = torch.tensor([list(r.input_ids)], device=device)
    last = ids.shape[1] - 1
    t1 = time.time()
    rows = captured.setdefault("rows", [])
    rows.clear()
    with torch.no_grad():
        o = model(input_ids=ids, output_hidden_states=True, output_attentions=not lean, use_cache=False)
    hs = o.hidden_states
    assert len(hs) == n_layers + 1
    stack = torch.stack([h[0, last] for h in hs] + [captured["pre"][0, last]])
    H = I._bf16_bits(stack)
    if lean:
        assert len(rows) == n_layers
        att = torch.stack(rows).float()
    else:
        assert len(o.attentions) == n_layers
        att = torch.stack([a[0, :, last, :] for a in o.attentions]).float()
    stats = []
    for a, b in [tuple(x) for x in r.rule_token_spans]:
        s = att[:, :, a:b].sum(-1)
        stats += [s.cpu().numpy(), (s / (b - a)).cpu().numpy()]
    ta, tb = r.task_token_span
    ts = att[:, :, ta:tb].sum(-1)
    stats += [ts.cpu().numpy(), (ts / (tb - ta)).cpu().numpy()]
    if keep is not None:
        keep.append((H, stats))
    rowsum = att.sum(-1)
    assert torch.allclose(rowsum, torch.ones_like(rowsum), atol=2e-2), float((rowsum - 1).abs().max())
    I._sync(device)
    el = time.time() - t1
    drv = torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else None
    cur = torch.mps.current_allocated_memory() / 1e9 if device == "mps" else None
    del o, hs, att
    rows.clear()
    return el, drv, cur


def main(m: str, n: int, lean: bool = False) -> dict:
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    tok = pd.read_parquet(INP / f"tokenized_{m}.parquet")
    lv = pd.read_parquet(INP / "prompts.parquet", columns=["prompt_id", "distractor_level"]).set_index("prompt_id").distractor_level
    tok["level"] = tok.prompt_id.map(lv)
    rng = random.Random(SEED)
    pick = {L: rng.sample(sorted(tok[tok.level == L].prompt_id), n) for L in LEVELS}
    tok = tok.set_index("prompt_id")
    device = I.torch_device()
    t0 = time.time()
    model = I.load_torch_model(m, device)
    load_s = time.time() - t0
    captured = {}
    hook = model.model.norm.register_forward_hook(lambda mod, i, o: captured.update(pre=i[0], post=o))
    n_layers = model.config.num_hidden_layers
    tag = "lean" if lean else "orig"
    equiv = None
    if lean:
        for layer in model.model.layers:
            layer.self_attn.register_forward_hook(
                lambda mod, i, o: captured["rows"].append(o[1][0, :, captured["last"], :].clone()))
        # exact-equivalence check against the original path on 3 d0 + 3 d1k prompts
        equiv = []
        for pid in pick["d0"][:3] + pick["d1k"][:3]:
            r = tok.loc[pid]
            captured["last"] = len(r.input_ids) - 1
            ka, kb = [], []
            one(model, r, device, captured, n_layers, lean=False, keep=ka)
            one(model, r, device, captured, n_layers, lean=True, keep=kb)
            (Ha, Sa), (Hb, Sb) = ka[0], kb[0]
            equiv.append({"prompt_id": pid, "hidden_bits_equal": bool(np.array_equal(Ha.cpu().numpy() if hasattr(Ha, "cpu") else Ha,
                                                                                      Hb.cpu().numpy() if hasattr(Hb, "cpu") else Hb)),
                          "attn_stats_equal": all(np.array_equal(x, y) for x, y in zip(Sa, Sb)),
                          "attn_stats_max_abs_diff": float(max(np.abs(x - y).max() for x, y in zip(Sa, Sb)))})
            print(f"[{m}] equivalence {equiv[-1]}", flush=True)
        if device == "mps":
            torch.mps.empty_cache()
    captured["last"] = len(tok.loc[pick["d0"][0]].input_ids) - 1
    one(model, tok.loc[pick["d0"][0]], device, captured, n_layers, lean=lean)  # warm-up (not timed in results)
    rows, status = [], {}
    for L in LEVELS:
        try:
            for pid in pick[L]:
                r = tok.loc[pid]
                captured["last"] = len(r.input_ids) - 1
                el, drv, cur = one(model, r, device, captured, n_layers, lean=lean)
                rows.append({"model_key": m, "level": L, "prompt_id": pid, "n_input_tokens": int(r.n_input_tokens),
                             "seconds": el, "mps_driver_allocated_gb": drv, "mps_current_allocated_gb": cur})
                print(f"[{m}] {L} {pid} {int(r.n_input_tokens)} tok {el:.2f}s driver {drv:.1f} GB", flush=True)
            status[L] = "ok"
        except Exception as e:  # e.g. MPS out of memory at long prompts
            status[L] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[{m}] {L} FAILED: {status[L]}", flush=True)
        if device == "mps":
            torch.mps.empty_cache()
    hook.remove()
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"bench_{m}_{tag}.parquet")
    n_per_level = 2460
    per = df.groupby("level").agg(n=("seconds", "size"), mean_s=("seconds", "mean"), median_s=("seconds", "median"),
                                  max_s=("seconds", "max"), mean_tokens=("n_input_tokens", "mean"),
                                  peak_driver_gb=("mps_driver_allocated_gb", "max")).reindex(list(LEVELS))
    proj = {L: float(per.loc[L, "mean_s"] * n_per_level / 3600) if per.loc[L, "n"] == per.loc[L, "n"] else None
            for L in LEVELS}
    summary = {"model_key": m, "mode": tag, "equivalence_vs_original": equiv, "device": device, "backend": f"transformers+torch-{device}", "attn": "eager",
               "dtype": "bfloat16", "n_per_level": n, "seed": SEED, "model_load_s": load_s, "status": status,
               "per_level": json.loads(per.round(3).to_json(orient="index")),
               "projected_hours_per_level_2460_prompts": proj,
               "projected_hours_total_7380": float(sum(v for v in proj.values() if v is not None))
               if all(v is not None for v in proj.values()) else None,
               "torch_version": torch.__version__, "transformers_version": __import__("transformers").__version__,
               "platform": platform.platform(), "created_unix": time.time()}
    (OUT / f"bench_{m}_{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["llama", "qwen"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--lean", action="store_true", help="final-token attention rows via per-layer hooks")
    a = ap.parse_args()
    main(a.model, a.n, a.lean)
