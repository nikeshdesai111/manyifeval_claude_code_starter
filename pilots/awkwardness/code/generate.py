"""Generate the rule-free responses for one model on Betty (vLLM, BF16, per-sample seeds; PRESPEC_awkwardness.md).

    python pilots/awkwardness/code/generate.py generate gemma2b     # from ~/mife/repo, PYTHONPATH=src
    python pilots/awkwardness/code/generate.py check gemma2b
Same weights snapshot, backend, decoding and record schema as K10 (pilots/high_k/code/generate.py, whose model-path,
weight-hash and engine helpers are reused). One difference: for both Gemmas, <end_of_turn> (107) is added as a stop
token (K10's gemma9b run lacked it and K10 verification cuts the text there instead; the scorer applies the same cut).
4,320 records per model (216 tasks x 20); resumable per (task, sample). Writes only pilots/awkwardness/data/generations/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from mife import generate_vllm as GV
from mife.config import ROOT, derive_seed, load_config
from mife.generate_mlx import GEN_SCHEMA, SAMPLER_SEMANTICS

sys.path.insert(0, str(ROOT / "pilots" / "high_k" / "code"))
import generate as HG  # noqa: E402  (K10 helpers: model_path, weights, eos_token_ids, load_llm)

AWK = ROOT / "pilots" / "awkwardness"
INP = AWK / "data" / "inputs"
RUN_NAME = "awkwardness_rulefree_20261201"
VERSION = "awkwardness-2026-12-01"


def summary() -> dict:
    return json.loads((INP / "build_summary.json").read_text())


def gen_settings(model_key: str) -> dict:
    s, cfg = summary()["models"][model_key], load_config()
    return {"model_key": model_key, "hf_id": s["hf_id"], "revision": s["revision"], "precision": cfg["precision"],
            "quantization": None, "backend": "vllm", "chat_template_kwargs": s["chat_template_kwargs"],
            **s["decoding"], "n_samples": s["n_samples"], "sampler_semantics": SAMPLER_SEMANTICS["vllm"],
            "prompt": "task text only, no rules"}


def settings_hash(model_key: str) -> str:
    return hashlib.sha256(json.dumps(gen_settings(model_key), sort_keys=True).encode()).hexdigest()[:16]


def stop_ids(model_key: str) -> list[int]:
    ids = set(HG.eos_token_ids(model_key))
    if model_key.startswith("gemma"):
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(str(HG.model_path(model_key)), local_files_only=True)
        eot = t.convert_tokens_to_ids("<end_of_turn>")
        assert isinstance(eot, int) and eot != t.unk_token_id
        ids.add(int(eot))
    return sorted(ids)


def load(model_key: str):
    s = summary()["models"][model_key]
    k10 = HG.spec(model_key)
    assert (s["hf_id"], s["revision"]) == (k10["hf_id"], k10["revision"]), "revision differs from K10"
    for f, key in ((f"worklist_{model_key}.parquet", "worklist_sha256"), (f"tokenized_{model_key}.parquet", "tokenized_sha256")):
        got = hashlib.sha256((INP / f).read_bytes()).hexdigest()
        if got != s[key]:
            raise SystemExit(f"{f}: sha256 {got} != recorded {s[key]}")
    work = pd.read_parquet(INP / f"worklist_{model_key}.parquet")
    tok = pd.read_parquet(INP / f"tokenized_{model_key}.parquet").set_index("prompt_id")
    return work, tok, s


def done(out_dir: Path, shash: str) -> set[tuple[str, int]]:
    have = set()
    for f in out_dir.glob("shard_*.parquet"):
        d = pd.read_parquet(f, columns=["prompt_id", "sample_index", "settings_hash"])
        have |= {(p, int(i)) for p, i, h in zip(d.prompt_id, d.sample_index, d.settings_hash) if h == shash}
    return have


def generate(model_key: str, gpu_mem: float = 0.85, max_num_seqs: int = 512, max_records: int | None = None) -> dict:
    from vllm import SamplingParams

    work, tok, s = load(model_key)
    out_dir = AWK / "data" / "generations" / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    st, shash = gen_settings(model_key), settings_hash(model_key)
    max_model_len = summary()["max_model_len"]
    assert int(tok.n_input_tokens.max()) + st["max_new_tokens"] <= max_model_len
    have = done(out_dir, shash)
    todo = work[[(p, int(i)) not in have for p, i in zip(work.prompt_id, work.sample_index)]]
    if max_records is not None:
        todo = todo.iloc[:max_records]
    stop = stop_ids(model_key)
    wsha = HG.weights(model_key)["safetensors_sha256"]
    engine_seed = derive_seed(load_config()["seeds"]["generation"], "vllm", model_key, RUN_NAME) % (1 << 31)
    tag = f"j{os.environ.get('SLURM_JOB_ID', 'local')}_{int(time.time())}"
    t0 = time.time()
    llm, info = HG.load_llm(model_key, max_model_len, gpu_mem, max_num_seqs, engine_seed)
    load_s = time.time() - t0
    skw = GV.sampling_kwargs(st)
    tokz = llm.get_tokenizer()
    reqs, params, meta = [], [], []
    for p, i, seed in zip(todo.prompt_id, todo.sample_index, todo.seed):
        reqs.append({"prompt_token_ids": [int(x) for x in tok.loc[p, "input_ids"]]})
        params.append(SamplingParams(n=1, seed=int(seed), stop_token_ids=stop, skip_special_tokens=False,
                                     detokenize=False, **skw))
        meta.append((p, int(i), int(seed)))
    t1 = time.time()
    with GV.GpuMemSampler() as mem:
        outs = llm.generate(reqs, params, use_tqdm=False) if reqs else []
    wall = time.time() - t1
    rows = []
    for (p, i, seed), o in zip(meta, outs):
        c = o.outputs[0]
        ids = GV.strip_stop(list(c.token_ids), c.finish_reason, set(stop))
        rows.append({"response_id": f"{model_key}:{p}:s{i:02d}", "prompt_id": p, "task_key": int(tok.loc[p, "task_key"]),
                     "model_key": model_key, "sample_index": i, "response_text": tokz.decode(ids),
                     "output_token_ids": ids, "n_output_tokens": len(ids), "finish_reason": c.finish_reason,
                     "hit_max_tokens": c.finish_reason == "length", "stop_reason": str(c.stop_reason),
                     "n_input_tokens": int(tok.loc[p, "n_input_tokens"]), "rendered_sha256": tok.loc[p, "rendered_sha256"],
                     "batch_seed": seed, "source_run": RUN_NAME, "backend": "vllm", "settings_hash": shash,
                     "schema": GEN_SCHEMA, "created_unix": time.time(), "version": VERSION,
                     "worklist_sha256": s["worklist_sha256"]})
    if rows:
        pd.DataFrame(rows).to_parquet(out_dir / f"shard_{tag}.parquet")
    n_out = sum(r["n_output_tokens"] for r in rows)
    out = {"model_key": model_key, "run_name": RUN_NAME, "version": VERSION, "tag": tag, "settings": st,
           "settings_hash": shash, "weights_sha256": wsha, "sampling_params": {**skw, "stop_token_ids": stop, "n": 1,
           "seeding": "per-sample"}, "engine": info, "environment": GV.cuda_env(), "records_generated": len(rows),
           "model_load_s": load_s, "generation_wall_s": wall, "output_tokens": n_out,
           "hit_max_tokens": int(sum(r["hit_max_tokens"] for r in rows)), "peak_gpu_memory_used_gb": mem.peak}
    (out_dir / f"run_summary_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("records_generated", "output_tokens", "hit_max_tokens", "generation_wall_s")}))
    return out


def check(model_key: str) -> dict:
    work, _, _ = load(model_key)
    out_dir = AWK / "data" / "generations" / model_key
    d = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_index", "batch_seed", "settings_hash",
                                               "n_output_tokens", "hit_max_tokens"])
                   for f in sorted(out_dir.glob("shard_*.parquet"))])
    key = d.prompt_id + "#" + d.sample_index.astype(str)
    exp = work.prompt_id + "#" + work.sample_index.astype(str)
    seeds = dict(zip(exp, work.seed))
    r = {"model_key": model_key, "expected": len(work), "records": len(d), "duplicates": int(key.duplicated().sum()),
         "missing": int((~exp.isin(set(key))).sum()), "outside_worklist": int((~key.isin(set(exp))).sum()),
         "seed_mismatch": int(sum(seeds.get(k) != x for k, x in zip(key, d.batch_seed))),
         "settings_hashes": sorted(d.settings_hash.unique()), "empty": int((d.n_output_tokens == 0).sum()),
         "hit_max_tokens": int(d.hit_max_tokens.sum())}
    print(json.dumps(r))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "check"])
    ap.add_argument("model", choices=["gemma2b", "llama", "gemma9b"])
    ap.add_argument("--max-records", type=int)
    a = ap.parse_args()
    generate(a.model, max_records=a.max_records) if a.cmd == "generate" else check(a.model)
