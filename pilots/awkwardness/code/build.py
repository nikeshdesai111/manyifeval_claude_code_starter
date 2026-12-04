"""Rule-free inputs for the awkwardness analysis (PRESPEC_awkwardness.md). Run on the Mac from the repo root:

    PYTHONPATH=src python pilots/awkwardness/code/build.py tasks
    PYTHONPATH=src python pilots/awkwardness/code/build.py tokenize --model gemma2b   # then llama, gemma9b

Each of the 216 K10 tasks is sent as the task text alone (no rule header, no rules), with the same chat template and
pinned revision as K10 (pilots/high_k/data/inputs/build_summary.json). Reads only the pinned ManyIFEval tasks and the
K10 pools (group, split, task keys); reads no response, label or feature. Writes only pilots/awkwardness/data/inputs/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import pandas as pd

from mife import source as S
from mife.config import ROOT, derive_seed, load_config

AWK = ROOT / "pilots" / "awkwardness"
OUT = AWK / "data" / "inputs"
K10_INP = ROOT / "pilots" / "high_k" / "data" / "inputs"
RUN_NAME = "awkwardness_rulefree_20261201"
VERSION = "awkwardness-2026-12-01"
N_SAMPLES = 20
MAX_MODEL_LEN = 4096
MODELS = ("gemma2b", "llama", "gemma9b")


def sha(b: bytes | str) -> str:
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def k10_pools() -> list[dict]:
    return [json.loads(l) for l in (K10_INP / "pools.jsonl").open()]


def task_table(pools: list[dict], task_texts: dict[int, str]) -> pd.DataFrame:
    rows = [{"group_id": p["group_id"], "split": p["split"], "task_key": int(t), "task_text": task_texts[int(t)],
             "task_sha256": sha(task_texts[int(t)]), "version": VERSION}
            for p in pools for t in p["task_keys"]]
    T = pd.DataFrame(rows)
    assert len(T) == 216 and T.task_key.is_unique and T.group_id.nunique() == 72
    assert T.groupby("group_id").size().eq(3).all()
    return T


def tasks_stage() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    T = task_table(k10_pools(), {k: v["task_text"] for k, v in S.tasks().items()})
    T.to_parquet(OUT / "tasks.parquet")
    s = {"version": VERSION, "run_name": RUN_NAME, "n_samples": N_SAMPLES, "max_model_len": MAX_MODEL_LEN,
         "n_tasks": len(T), "split_tasks": T.split.value_counts().to_dict(),
         "tasks_sha256": sha((OUT / "tasks.parquet").read_bytes()),
         "k10_pools_sha256": sha((K10_INP / "pools.jsonl").read_bytes()), "models": {}}
    (OUT / "build_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s[k] for k in ("n_tasks", "split_tasks", "tasks_sha256")}))


def worklist(task_keys: list[int], model_key: str, n_samples: int = N_SAMPLES) -> pd.DataFrame:
    base = load_config()["seeds"]["generation"]
    return pd.DataFrame([{"task_key": int(t), "prompt_id": f"rf-t{int(t)}", "sample_index": s,
                          "seed": derive_seed(base, "vllm", model_key, RUN_NAME, int(t), s) % (1 << 31)}
                         for t in task_keys for s in range(n_samples)])


def tokenize_stage(model_key: str) -> None:
    from transformers import AutoTokenizer
    k10 = json.loads((K10_INP / "build_summary.json").read_text())["models"][model_key]
    summary = json.loads((OUT / "build_summary.json").read_text())
    T = pd.read_parquet(OUT / "tasks.parquet")
    assert sha((OUT / "tasks.parquet").read_bytes()) == summary["tasks_sha256"], "tasks.parquet changed"
    tok = AutoTokenizer.from_pretrained(k10["hf_id"], revision=k10["revision"])
    tmpl = tok.chat_template if isinstance(tok.chat_template, str) else str(tok.chat_template)
    assert sha(tmpl) == k10["chat_template_sha256"], "chat template differs from K10"
    kw = k10["chat_template_kwargs"]
    rows = []
    for r in T.itertuples():
        msgs = [{"role": "user", "content": r.task_text}]
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
        ids = ids if isinstance(ids, list) else ids["input_ids"]
        assert list(tok(rendered, add_special_tokens=False)["input_ids"]) == list(ids)
        rows.append({"prompt_id": f"rf-t{r.task_key}", "task_key": r.task_key, "input_ids": list(ids),
                     "n_input_tokens": len(ids), "rendered_sha256": sha(rendered)})
    tk = pd.DataFrame(rows)
    assert int(tk.n_input_tokens.max()) + k10["decoding"]["max_new_tokens"] <= min(MAX_MODEL_LEN, k10["native_context"])
    tk.to_parquet(OUT / f"tokenized_{model_key}.parquet")
    w = worklist(T.task_key.tolist(), model_key)
    w.to_parquet(OUT / f"worklist_{model_key}.parquet")
    summary["models"][model_key] = {
        "hf_id": k10["hf_id"], "revision": k10["revision"], "chat_template_kwargs": kw,
        "chat_template_sha256": k10["chat_template_sha256"], "decoding": k10["decoding"], "n_samples": N_SAMPLES,
        "native_context": k10["native_context"], "records": len(w), "max_input_tokens": int(tk.n_input_tokens.max()),
        "worklist_sha256": sha((OUT / f"worklist_{model_key}.parquet").read_bytes()),
        "tokenized_sha256": sha((OUT / f"tokenized_{model_key}.parquet").read_bytes())}
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary["models"][model_key][k] for k in ("revision", "records", "max_input_tokens")}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tasks", "tokenize"])
    ap.add_argument("--model", choices=MODELS)
    a = ap.parse_args()
    if a.stage == "tasks":
        tasks_stage()
    else:
        assert a.model, "--model is required for tokenize"
        tokenize_stage(a.model)


if __name__ == "__main__":
    sys.exit(main())
