"""Rule-free inputs for the difficulty awkwardness analysis (draft difficulty TEST pre-spec, section 9.2).

Run on the Mac from the difficulty worktree root (repo venv, PYTHONPATH=src:.pydeps):

    python pilots/difficulty_rulefree/code/build.py tasks
    python pilots/difficulty_rulefree/code/build.py tokenize --model gemma2b      # then llama, gemma9b
    python pilots/difficulty_rulefree/code/build.py check

Each of the 96 step tasks (32 scenarios x s02 / s12 / s20) is sent as the task text alone: no rule header, no rules.
Same pinned weights, chat template, decoding and Gemma stop token as the main step build
(data/difficulty/main/inputs_steps/build_summary.json); 20 samples per task. The output folder has the main build's
format (build_summary.json, worklist_<model>.parquet with one chunk, tokenized_<model>.parquet), so the existing
generator and Betty job (pilots/high_k/code/generate.py, difficulty_main.sbatch) run it unchanged with
DM_INPUTS / DM_OUT. Reads only the frozen step inputs (pools, tasks, model specs); no response, label or feature.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from mife.config import ROOT, derive_seed

MAIN = ROOT / "data" / "difficulty" / "main" / "inputs_steps"
OUT = ROOT / "data" / "difficulty" / "rulefree" / "inputs"
RUN_NAME = "difficulty_rulefree_20261202"
VERSION = "difficulty-rulefree-2026-12-02"
N_SAMPLES = 20
N_TASKS = 96
MODELS = ("gemma2b", "llama", "gemma9b")


def sha(b: bytes | str) -> str:
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def fsha(p: Path) -> str:
    return sha(p.read_bytes())


def main_summary() -> dict:
    return json.loads((MAIN / "build_summary.json").read_text())


def task_table() -> pd.DataFrame:
    rows = []
    for line in (MAIN / "pools.jsonl").open():
        p = json.loads(line)
        for t in p["tasks"]:
            rows.append({"seed_id": p["seed_id"], "split": p["split"], "task_id": t["task_id"], "level": t["level"],
                         "task_text": t["task_text"], "task_sha256": sha(t["task_text"]), "version": VERSION})
    T = pd.DataFrame(rows).sort_values(["split", "task_id"]).reset_index(drop=True)
    assert len(T) == N_TASKS and T.task_id.is_unique and T.seed_id.nunique() == 32
    assert T.groupby("seed_id")["level"].apply(lambda s: sorted(s) == ["s02", "s12", "s20"]).all()
    T["prompt_id"] = "rf-" + T.task_id
    return T


def tasks_stage() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    T = task_table()
    T.to_parquet(OUT / "tasks.parquet")
    ms = main_summary()
    s = {"version": VERSION, "run_name": RUN_NAME, "max_model_len": ms["max_model_len"], "n_chunks": 1,
         "n_samples": N_SAMPLES, "n_tasks": len(T), "split_tasks": T.split.value_counts().to_dict(),
         "tasks_sha256": fsha(OUT / "tasks.parquet"), "source_inputs": str(MAIN.relative_to(ROOT)),
         "source_pools_sha256": fsha(MAIN / "pools.jsonl"), "source_build_version": ms["version"],
         "prompt": "task text only, no rule header, no rules", "models": {}}
    (OUT / "build_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s[k] for k in ("n_tasks", "split_tasks", "tasks_sha256")}))


def worklist(prompt_ids: list[str], model_key: str) -> pd.DataFrame:
    return pd.DataFrame([{"prompt_id": p, "sample_index": s, "chunk": 0,
                          "seed": derive_seed("difficulty-rulefree", RUN_NAME, model_key, p, s) % (1 << 31)}
                         for p in prompt_ids for s in range(N_SAMPLES)])


def tokenize_stage(model_key: str) -> None:
    from transformers import AutoTokenizer
    m = main_summary()["models"][model_key]
    s = json.loads((OUT / "build_summary.json").read_text())
    assert fsha(OUT / "tasks.parquet") == s["tasks_sha256"], "tasks.parquet changed since the tasks stage"
    T = pd.read_parquet(OUT / "tasks.parquet")
    tok = AutoTokenizer.from_pretrained(m["hf_id"], revision=m["revision"])
    tmpl = tok.chat_template if isinstance(tok.chat_template, str) else str(tok.chat_template)
    assert sha(tmpl) == m["chat_template_sha256"], "chat template differs from the main step build"
    rows = []
    for r in T.itertuples():
        msgs = [{"role": "user", "content": r.task_text}]
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **m["chat_template_kwargs"])
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **m["chat_template_kwargs"])
        ids = ids if isinstance(ids, list) else ids["input_ids"]
        assert list(tok(rendered, add_special_tokens=False)["input_ids"]) == list(ids)
        rows.append({"prompt_id": r.prompt_id, "task_id": r.task_id, "input_ids": list(ids), "n_input_tokens": len(ids),
                     "rendered_sha256": sha(rendered)})
    tk = pd.DataFrame(rows)
    mx = int(tk.n_input_tokens.max())
    assert mx + m["decoding"]["max_new_tokens"] <= s["max_model_len"], "prompt + new tokens exceed the context"
    tk.to_parquet(OUT / f"tokenized_{model_key}.parquet")
    W = worklist(T.prompt_id.tolist(), model_key)
    W.to_parquet(OUT / f"worklist_{model_key}.parquet")
    s["models"][model_key] = {
        "hf_id": m["hf_id"], "revision": m["revision"], "chat_template_kwargs": m["chat_template_kwargs"],
        "n_samples": N_SAMPLES, "extra_stop_token_ids": m["extra_stop_token_ids"],
        "extra_stop_tokens": m["extra_stop_tokens"], "decoding": m["decoding"],
        "chat_template_sha256": m["chat_template_sha256"], "n_prompts": len(tk), "n_responses": len(W),
        "max_input_tokens": mx, "worklist_sha256": fsha(OUT / f"worklist_{model_key}.parquet"),
        "tokenized_sha256": fsha(OUT / f"tokenized_{model_key}.parquet")}
    (OUT / "build_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s["models"][model_key][k] for k in ("revision", "n_responses", "max_input_tokens")}))


def check_stage() -> dict:
    """All three models tokenised, hashes match, settings identical to the main step build; writes check.json."""
    s = json.loads((OUT / "build_summary.json").read_text())
    ms = main_summary()["models"]
    T = pd.read_parquet(OUT / "tasks.parquet")
    res = {"tasks": len(T) == N_TASKS, "tasks_sha256": fsha(OUT / "tasks.parquet") == s["tasks_sha256"]}
    for m in MODELS:
        e = s["models"].get(m)
        if not e:
            res[m] = False
            continue
        W = pd.read_parquet(OUT / f"worklist_{m}.parquet")
        tk = pd.read_parquet(OUT / f"tokenized_{m}.parquet")
        res[m] = all([
            fsha(OUT / f"worklist_{m}.parquet") == e["worklist_sha256"],
            fsha(OUT / f"tokenized_{m}.parquet") == e["tokenized_sha256"],
            len(W) == N_TASKS * N_SAMPLES and set(W.chunk) == {0} and not W.duplicated(["prompt_id", "sample_index"]).any(),
            set(W.prompt_id) == set(T.prompt_id) == set(tk.prompt_id),
            all(e[k] == ms[m][k] for k in ("hf_id", "revision", "chat_template_sha256", "decoding",
                                            "extra_stop_token_ids", "chat_template_kwargs"))])
    res["all_pass"] = all(res.values())
    (OUT / "check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tasks", "tokenize", "check"])
    ap.add_argument("--model", choices=MODELS)
    a = ap.parse_args()
    if a.stage == "tasks":
        tasks_stage()
    elif a.stage == "tokenize":
        assert a.model, "--model is required"
        tokenize_stage(a.model)
    else:
        check_stage()


if __name__ == "__main__":
    sys.exit(main())
