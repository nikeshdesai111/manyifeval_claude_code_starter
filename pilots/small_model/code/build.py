"""Build the small-model pilot prompt subset, per-model tokenization and worklists (run on the Mac, repo root, PYTHONPATH=src).

    python pilots/small_model/code/build.py llama1b qwen1b      # writes pilots/small_model/data/inputs/
Reads only frozen manifest files and the S3 split/fold files. Prompts are the frozen manifest prompts, unchanged
(byte-identical text and rule spans). Writes nothing outside pilots/small_model/.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import pandas as pd
import yaml

from mife.config import ROOT, derive_seed, load_config

PILOT = ROOT / "pilots" / "small_model"
OUT = PILOT / "data" / "inputs"
RUN_NAME = "pilot_small_model_20261125"
VERSION = "pilot-small-model-2026-11-25"
SEED = 20261126
N_TRAIN_PER_FOLD = 4      # 20 of the 50 S3 TRAIN groups
N_TEST = 10               # 10 of the 22 S3 TEST groups
N_SAMPLES = 20            # as in run main / the S3 expansion
N_CHUNKS = 12
MAX_MODEL_LEN = 4096
MODELS = yaml.safe_load((PILOT / "code" / "models.yaml").read_text())


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def select_groups(pools: dict) -> tuple[list[str], list[str], dict]:
    folds = json.loads((ROOT / "results/cv_s3/folds.json").read_text())["folds"]
    sp = json.loads((ROOT / "results/split_s3/proposed_split.json").read_text())
    train, test = set(sp["train_groups"]), sorted(sp["test_groups"])
    all_types = {r["type_id"] for p in pools.values() for r in p["rules"]}
    rng = random.Random(SEED)
    tr, log = [], {}
    for i, fold in enumerate(folds):
        assert set(fold) <= train, "fold holds a non-TRAIN group"
        pick = sorted(rng.sample(sorted(fold), N_TRAIN_PER_FOLD))
        tr += pick
        log[f"fold{i}"] = pick
    # TEST: first seeded draw whose pools cover every instruction type (so every type head can be checked)
    for attempt in range(1000):
        te = sorted(rng.sample(test, N_TEST))
        if {r["type_id"] for g in te for r in pools[g]["rules"]} == all_types:
            break
    else:
        raise SystemExit("no TEST draw covers all types")
    assert {r["type_id"] for g in tr for r in pools[g]["rules"]} == all_types, "TRAIN draw misses a type"
    log["test_draw_attempt"] = attempt
    return tr, te, log


def tokenizer(key: str, revision: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS[key]["hf_id"], revision=revision)


def encode(tok, kw: dict, prompt_text: str, rule_char_spans, task_char_span) -> dict:
    """Same rendering and span alignment as mife.chat.encode, for a tokenizer outside configs/experiment.yaml."""
    msgs = [{"role": "user", "content": prompt_text}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    base = rendered.find(prompt_text)
    assert base >= 0 and rendered.find(prompt_text, base + 1) < 0, "user content not uniquely located"
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    ref = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
    if not isinstance(ref, list):
        ref = ref["input_ids"]
    assert list(ids) == list(ref), "offset tokenization differs from chat-template tokenization"

    def to_tokens(a, b):
        a, b = a + base, b + base
        idx = [i for i, (s, e) in enumerate(offs) if s < b and e > a and e > s]
        assert idx, "empty token span"
        lo, hi = idx[0], idx[-1] + 1
        assert idx == list(range(lo, hi))
        outside = rendered[offs[lo][0]:a] + rendered[b:offs[hi - 1][1]]
        return lo, hi, bool(outside.strip())

    spans = [to_tokens(a, b) for a, b in rule_char_spans]
    for (l1, h1, _), (l2, h2, _) in zip(spans, spans[1:]):
        assert h1 <= l2, "rule token spans overlap"
    t = to_tokens(*task_char_span)
    return {"rendered": rendered, "input_ids": list(ids), "n_input_tokens": len(ids),
            "rule_token_spans": [[lo, hi] for lo, hi, _ in spans], "rule_span_straddles": [s for _, _, s in spans],
            "task_token_span": [t[0], t[1]]}


def main(keys: list[str]) -> None:
    from huggingface_hub import HfApi
    OUT.mkdir(parents=True, exist_ok=True)
    pools = {json.loads(l)["group_id"]: json.loads(l) for l in (ROOT / "data/manifest/rule_pools.jsonl").open()}
    tr, te, glog = select_groups(pools)
    P = pd.read_parquet(ROOT / "data/manifest/prompts.parquet")
    R = pd.read_parquet(ROOT / "data/manifest/prompt_rules.parquet")
    split = {**{g: "train" for g in tr}, **{g: "test" for g in te}}
    P = P[P.group_id.isin(split)].copy()
    P["pilot_split"] = P.group_id.map(split)   # S3 assignment; the manifest's own frozen `split` column is not used
    P = P.sort_values(["pilot_split", "prompt_id"], ascending=[False, True]).reset_index(drop=True)  # TRAIN first
    assert len(P) == 246 * 3 * len(split), len(P)
    assert P.groupby("group_id").config_id.nunique().eq(246).all() and P.groupby("group_id").task_key.nunique().eq(3).all()
    R = R[R.prompt_id.isin(set(P.prompt_id))]
    Rg = dict(tuple(R.groupby("prompt_id")))
    for row in P.itertuples():   # prompts are the frozen manifest prompts: re-check text and spans
        rr = Rg[row.prompt_id].sort_values("position")
        assert len(rr) == row.k
        assert all(row.prompt_text[a:b] == t for a, b, t in zip(rr.char_start, rr.char_end, rr.rule_text))
    keep = ["prompt_id", "group_id", "task_key", "config_id", "subset_id", "chain_index", "k", "coa_row",
            "ordered_rule_ids", "ordered_type_ids", "task_text", "prompt_text", "pilot_split"]
    P[keep].assign(prompt_sha256=[sha(t) for t in P.prompt_text], version=VERSION).to_parquet(OUT / "prompts.parquet")
    R.assign(version=VERSION).to_parquet(OUT / "prompt_rules.parquet")

    cfg = load_config()
    summary = {"version": VERSION, "run_name": RUN_NAME, "seed": SEED, "train_groups": tr, "test_groups": te,
               "selection": glog, "n_prompts": len(P), "n_prompts_train": int((P.pilot_split == "train").sum()),
               "n_prompts_test": int((P.pilot_split == "test").sum()), "n_rule_rows": len(R),
               "n_samples": N_SAMPLES, "n_chunks": N_CHUNKS, "max_model_len": MAX_MODEL_LEN,
               "prompts_sha256": hashlib.sha256((OUT / "prompts.parquet").read_bytes()).hexdigest(), "models": {}}
    for m in keys:
        spec = MODELS[m]
        rev = HfApi().model_info(spec["hf_id"]).sha
        tok = tokenizer(m, rev)
        tk = []
        for r in P.itertuples():
            rr = Rg[r.prompt_id].sort_values("position")
            e = encode(tok, spec["chat_template_kwargs"], r.prompt_text, list(zip(rr.char_start, rr.char_end)),
                       (0, len(r.task_text)))
            tk.append({"prompt_id": r.prompt_id, "input_ids": e["input_ids"], "n_input_tokens": e["n_input_tokens"],
                       "rendered_sha256": sha(e["rendered"]), "rule_token_spans": e["rule_token_spans"],
                       "rule_span_straddles": e["rule_span_straddles"], "task_token_span": e["task_token_span"]})
        tk = pd.DataFrame(tk)
        mx = int(tk.n_input_tokens.max()) + spec["decoding"]["max_new_tokens"]
        assert mx <= MAX_MODEL_LEN, mx
        tk.to_parquet(OUT / f"tokenized_{m}.parquet")
        base = cfg["seeds"]["generation"]
        w = pd.DataFrame([{"prompt_id": p, "sample_index": s,
                           "seed": derive_seed(base, "vllm", m, RUN_NAME, p, s) % (1 << 31)}
                          for p in P.prompt_id for s in range(N_SAMPLES)])
        order = {p: i for i, p in enumerate(P.prompt_id)}
        w["chunk"] = [order[p] * N_CHUNKS // len(order) for p in w.prompt_id]
        w.to_parquet(OUT / f"worklist_{m}.parquet")
        tmpl = tok.chat_template if isinstance(tok.chat_template, str) else str(tok.chat_template)
        summary["models"][m] = {
            **spec, "revision": rev, "chat_template_sha256": sha(tmpl), "tokenizer_class": type(tok).__name__,
            "example_rendered": tok.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False,
                                                        add_generation_prompt=True, **spec["chat_template_kwargs"]),
            "n_input_tokens": tk.n_input_tokens.describe().round(1).to_dict(), "records": len(w),
            "worklist_sha256": hashlib.sha256((OUT / f"worklist_{m}.parquet").read_bytes()).hexdigest(),
            "tokenized_sha256": hashlib.sha256((OUT / f"tokenized_{m}.parquet").read_bytes()).hexdigest()}
    prev = OUT / "build_summary.json"
    if prev.exists():  # building one model later must not drop or change models already queued
        old = json.loads(prev.read_text())
        assert old["prompts_sha256"] == summary["prompts_sha256"], "prompt subset changed since the last build"
        summary["models"] = {**{k: v for k, v in old["models"].items() if k not in keys}, **summary["models"]}
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("train_groups", "test_groups", "n_prompts", "n_prompts_train",
                                              "n_prompts_test", "n_rule_rows")}))
    for m, s in summary["models"].items():
        print(m, s["revision"], s["records"], s["n_input_tokens"], repr(s["example_rendered"]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["llama1b", "qwen1b"]))
