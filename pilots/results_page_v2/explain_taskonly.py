"""Task-only representations for T2 / T4 of the task-explanation plan (owner go-ahead 2026-12-03).

A NEW extraction, not a re-extraction: the 216 task-only prompts of the awkwardness build (task text alone, K10 chat
template; pilots/awkwardness/data/inputs/tokenized_<model>.parquet), one forward pass each, final prompt token, every
row of hidden_states plus the pre-final-norm output (the K10 row numbering). No generation, no K10 feature is touched.

Backend differs from the K10 full-prompt states (Betty, CUDA, BF16): these are computed on this Mac. They are stored as
their own block and are never mixed into a full-prompt block.

  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_taskonly.py <model> [cpu|mps]     (default cpu)
  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_taskonly.py bge                    (BGE-M3, CPU)
Writes results/k10_paper/explain/features/taskonly_H_<model>.npy (216, rows, hidden) float32, taskonly_PT.npy (216, 1024),
taskonly_keys.parquet and a meta json each.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AWK = ROOT / "pilots" / "awkwardness" / "data" / "inputs"
FEAT = ROOT / "results" / "k10_paper" / "explain" / "features"
sys.path.insert(0, str(ROOT / "pilots" / "high_k" / "code"))


def keys() -> pd.DataFrame:
    T = pd.read_parquet(AWK / "tasks.parquet").sort_values("task_key").reset_index(drop=True)
    FEAT.mkdir(parents=True, exist_ok=True)
    T[["task_key", "group_id", "split"]].to_parquet(FEAT / "taskonly_keys.parquet")
    return T


def run_model(model_key: str, dev: str):
    import torch
    from transformers import AutoModelForCausalLM
    import generate as GEN
    T = keys()
    tok = pd.read_parquet(AWK / f"tokenized_{model_key}.parquet").set_index("task_key")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(str(GEN.model_path(model_key)), torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to(dev).eval()
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    cap = {}
    model.model.norm.register_forward_hook(lambda m, i, o: cap.update(pre=i[0]))
    H = np.zeros((len(T), L + 2, D), dtype=np.float32)
    for i, tk in enumerate(T.task_key):
        ids = torch.tensor([list(tok.loc[tk].input_ids)], device=dev)
        with torch.no_grad():
            o = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = list(o.hidden_states) + [cap["pre"]]
        assert len(hs) == L + 2
        H[i] = torch.stack([h[0, -1] for h in hs]).float().cpu().numpy()
        if i % 50 == 0:
            print(model_key, i, round(time.time() - t0, 1), flush=True)
    assert np.isfinite(H).all()
    np.save(FEAT / f"taskonly_H_{model_key}.npy", H)
    (FEAT / f"taskonly_H_{model_key}.json").write_text(json.dumps({
        "model_key": model_key, "backend": f"transformers+torch-{dev}", "dtype": "bfloat16 (stored float32)",
        "attn_implementation": "eager", "rows": "hidden_states rows 0..L, then pre-final-norm last-layer output (row L+1)",
        "n_layers": L, "hidden_size": D, "n_tasks": len(T), "torch": torch.__version__, "wall_s": round(time.time() - t0, 1),
        "inputs": f"pilots/awkwardness/data/inputs/tokenized_{model_key}.parquet", "position": "final prompt token"}))
    print(model_key, "done", H.shape, round(time.time() - t0, 1), flush=True)


def run_bge():
    from mife.probing import encoder
    T = keys()
    m = encoder.load_model(dev="cpu")
    E = encoder.encode(T.task_text.tolist(), m, dev="cpu")
    np.save(FEAT / "taskonly_PT.npy", E.astype(np.float32))
    (FEAT / "taskonly_PT.json").write_text(json.dumps({"encoder": encoder.cfg(), "device": "cpu", "text": "task_text alone",
                                                        "n_tasks": len(T)}))
    print("bge done", E.shape, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "bge":
        run_bge()
    else:
        run_model(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cpu")
