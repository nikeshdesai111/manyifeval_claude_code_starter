"""Pre-generation features for the distractor pilot (Mac, Apple MPS, HF eager, BF16), lean attention capture.

    PYTHONPATH=src .venv/bin/python pilots/distractors/code/extract.py llama      # from the repo root; resumable
Same per-prompt arrays and shard layout as mife.introspect.run (run main), with two differences:
  * attention: a forward hook on every self_attn module keeps only the final-token row of the attention weights that
    module computed (HF eager always returns them), instead of output_attentions=True holding every layer's full
    tensor (~40 GB at 4.3k tokens, does not fit on the 64 GB Mac). Bit-identical to the original path on d0/d1k
    prompts for both models (data/feature_bench/bench_<model>_lean.json, equivalence_vs_original);
  * no diagnostic full-attention dumps (they need the full tensors this mode avoids).
Reads pilots/distractors/data/inputs/tokenized_<model>.parquet; writes only pilots/distractors/data/features/<model>/.
Order: all d0, then d1k, then d4k prompts. Shards are committed by their index_NNNNN.parquet (written last).
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time

import numpy as np
import pandas as pd

from mife import introspect as I
from mife.config import ROOT
from mife.storage import write_json, write_npy, write_parquet

PILOT = ROOT / "pilots" / "distractors"
INP = PILOT / "data" / "inputs"
LEVELS = ("d0", "d1k", "d4k")
SCHEMA = "features/v1+pilot-distractors-lean"
VERSION = "pilot-distractors-2026-11-25"
K_MAX = I.K_MAX


def done(out) -> tuple[set[str], int]:
    idx = sorted(out.glob("index_[0-9]*.parquet"))
    have = set()
    for f in idx:
        have |= set(pd.read_parquet(f, columns=["prompt_id"]).prompt_id)
    return have, (int(idx[-1].stem.split("_")[1]) + 1 if idx else 0)


def run(m: str, shard_size: int = 256) -> dict:
    import torch
    s = json.loads((INP / "build_summary.json").read_text())[f"worklist_{m}"]
    got = hashlib.sha256((INP / f"tokenized_{m}.parquet").read_bytes()).hexdigest()
    assert got == s["tokenized_sha256"], "tokenized inputs changed since the build"
    tok = pd.read_parquet(INP / f"tokenized_{m}.parquet")
    P = pd.read_parquet(INP / "prompts.parquet", columns=["prompt_id", "distractor_level", "prompt_sha256"])
    tok = tok.merge(P, on="prompt_id")
    tok["lvl"] = tok.distractor_level.map({L: i for i, L in enumerate(LEVELS)})
    order = tok.sort_values(["lvl", "prompt_id"]).prompt_id.tolist()
    tok = tok.set_index("prompt_id")
    out = PILOT / "data" / "features" / m
    out.mkdir(parents=True, exist_ok=True)
    device = I.torch_device()
    assert device == "mps", device
    have, shard = done(out)
    todo = [p for p in order if p not in have]
    print(f"[extract {m}] {len(have)} done, {len(todo)} to do", flush=True)
    if not todo:
        return {"n_done": len(have)}
    t0 = time.time()
    model = I.load_torch_model(m, device)
    load_s = time.time() - t0
    cfg = model.config
    n_layers, n_heads = cfg.num_hidden_layers, cfg.num_attention_heads
    cap = {"rows": []}
    hooks = [model.model.norm.register_forward_hook(lambda mod, i, o: cap.update(pre=i[0], post=o))]
    for layer in model.model.layers:
        hooks.append(layer.self_attn.register_forward_hook(
            lambda mod, i, o: cap["rows"].append(o[1][0, :, cap["last"], :].clone())))
    convention, per_s = None, []
    for s0 in range(0, len(todo), shard_size):
        pids = todo[s0:s0 + shard_size]
        rows_idx = []
        H = np.zeros((len(pids), n_layers + 2, cfg.hidden_size), dtype=np.uint16)
        A_sum = np.full((len(pids), n_layers, n_heads, K_MAX), np.nan, dtype=np.float32)
        A_mean = np.full_like(A_sum, np.nan)
        T_sum = np.zeros((len(pids), n_layers, n_heads), dtype=np.float32)
        T_mean = np.zeros_like(T_sum)
        mask = np.zeros((len(pids), K_MAX), dtype=bool)
        for i, pid in enumerate(pids):
            r = tok.loc[pid]
            ids = torch.tensor([list(r.input_ids)], device=device)
            last = ids.shape[1] - 1
            cap["last"] = last
            cap["rows"].clear()
            t1 = time.time()
            with torch.no_grad():
                o = model(input_ids=ids, output_hidden_states=True, output_attentions=False, use_cache=False)
            hs = o.hidden_states
            assert len(hs) == n_layers + 1 and len(cap["rows"]) == n_layers
            if convention is None:
                convention = ("hidden_states[-1] is AFTER final norm" if torch.equal(hs[-1][0, last], cap["post"][0, last])
                              else "hidden_states[-1] is BEFORE final norm")
            H[i] = I._bf16_bits(torch.stack([h[0, last] for h in hs] + [cap["pre"][0, last]]))
            att = torch.stack(cap["rows"]).float()  # (L, heads, seq)
            spans = [tuple(x) for x in r.rule_token_spans]
            for j, (a, b) in enumerate(spans):
                sm = att[:, :, a:b].sum(-1)
                A_sum[i, :, :, j] = sm.cpu().numpy()
                A_mean[i, :, :, j] = (sm / (b - a)).cpu().numpy()
                mask[i, j] = True
            ta, tb = r.task_token_span
            ts = att[:, :, ta:tb].sum(-1)
            T_sum[i] = ts.cpu().numpy()
            T_mean[i] = (ts / (tb - ta)).cpu().numpy()
            rowsum = att.sum(-1)
            assert torch.allclose(rowsum, torch.ones_like(rowsum), atol=2e-2), float((rowsum - 1).abs().max())
            I._sync(device)
            per_s.append(time.time() - t1)
            rows_idx.append({"prompt_id": pid, "base_prompt_id": pid.rsplit("-", 1)[0],
                             "distractor_level": r.distractor_level, "model_key": m, "shard": shard, "row": i,
                             "prompt_sha256": r.prompt_sha256, "rendered_sha256": r.rendered_sha256,
                             "n_input_tokens": int(r.n_input_tokens), "final_token_index": last,
                             "final_token_id": int(r.input_ids[-1]), "rule_token_spans": [list(x) for x in spans],
                             "rule_span_lengths": [b - a for a, b in spans], "task_token_span": list(r.task_token_span),
                             "schema": SCHEMA, "version": VERSION})
            del o, hs, att
            cap["rows"].clear()
        write_npy(H, out / f"hidden_{shard:05d}.npy")
        I._write_npz(out / f"attn_{shard:05d}.npz", rule_sum=A_sum, rule_mean=A_mean, rule_mask=mask,
                     task_sum=T_sum, task_mean=T_mean)
        write_parquet(pd.DataFrame(rows_idx), out / f"index_{shard:05d}.parquet")  # commit marker, last
        n_done = len(have) + s0 + len(pids)
        print(f"[extract {m}] shard {shard}: {len(pids)} prompts ({rows_idx[0]['distractor_level']}-"
              f"{rows_idx[-1]['distractor_level']}), {n_done}/{len(order)} done, "
              f"{np.mean(per_s[-len(pids):]):.2f} s/prompt, driver {torch.mps.driver_allocated_memory() / 1e9:.1f} GB",
              flush=True)
        shard += 1
        torch.mps.empty_cache()
    for h in hooks:
        h.remove()
    all_done, _ = done(out)
    write_parquet(pd.concat([pd.read_parquet(f) for f in sorted(out.glob("index_[0-9]*.parquet"))], ignore_index=True),
                  out / "index.parquet")
    prev = json.loads((out / "features_meta.json").read_text()) if (out / "features_meta.json").exists() else {}
    meta = {"model_key": m, "schema": SCHEMA, "version": VERSION, "backend": "transformers+torch-mps",
            "device": device, "attn_implementation": "eager", "dtype": "bfloat16",
            "attention_capture": "self_attn forward hook, final-token row only (bit-identical to output_attentions path)",
            "n_layers": n_layers, "n_heads": n_heads, "n_kv_heads": getattr(cfg, "num_key_value_heads", None),
            "hidden_size": cfg.hidden_size,
            "hidden_rows": f"0=embeddings, 1..{n_layers}=hidden_states[1..{n_layers}], {n_layers + 1}=pre-final-norm last-layer output",
            "hidden_states_convention": convention, "n_prompts": len(all_done), "n_expected": len(order),
            "sessions": prev.get("sessions", []) + [{"started_unix": t0, "model_load_s": load_s, "n_prompts": len(per_s),
                                                    "wall_s": time.time() - t0,
                                                    "per_prompt_s_quantiles": {str(q): float(np.quantile(per_s, q)) for q in (0, .5, .9, 1)}}],
            "torch_version": torch.__version__, "transformers_version": __import__("transformers").__version__,
            "platform": platform.platform(), "tokenized_sha256": got}
    write_json(meta, out / "features_meta.json")
    print(f"[extract {m}] COMPLETE {len(all_done)}/{len(order)}", flush=True)
    return meta


if __name__ == "__main__":
    m = sys.argv[1]
    assert m in ("llama", "qwen")
    run(m)
