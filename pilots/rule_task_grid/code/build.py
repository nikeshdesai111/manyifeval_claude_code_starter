"""Build the rule x task grid prompts, splits, per-model tokenization and worklists (pilots/rule_task_grid/PRESPEC.md).

    PYTHONPATH=src python pilots/rule_task_grid/code/build.py          # run on the Mac from the repo root
Reads only the pinned ManyIFEval source, the frozen manifest task list and the S3 split/fold files. Reads no response,
label or feature. Writes nothing outside pilots/rule_task_grid/data/inputs/.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter

import pandas as pd

from mife.chat import encode
from mife.config import ROOT, derive_seed, load_config
from mife.source import PROMPT_HEADER, TYPE_INFO, conflicts, render_rule_text, serialize_prompt, tasks
from instruction_following_eval import instructions_util as U

PILOT = ROOT / "pilots" / "rule_task_grid"
OUT = PILOT / "data" / "inputs"
RUN_NAME = "pilot_rule_task_grid_20261126"
VERSION = "pilot-rule-task-grid-2026-11-26"
SEED = 20261126
N_SAMPLES = 40
N_CHUNKS = 8
N_HOLD = 5            # 1 in 5 seen-task cells is held out (T-cell)
ARMS = ("k1", "load")   # plus the "norule" arm (216 bare task prompts), added 2026-11-26 05:30 UTC

# Rule-instance ladders (PRESPEC table). Keyword types draw their words below, seeded.
LADDERS = {
    "detectable_format:number_bullet_lists": [{"num_bullets": n} for n in (1, 2, 3, 4, 5)],
    "detectable_content:number_placeholders": [{"num_placeholders": n} for n in (1, 2, 3, 4)],
    "keywords:letter_frequency": [{"letter": l, "let_relation": r, "let_frequency": f} for l, r, f in
                                  (("e", "at least", 10), ("p", "at least", 8), ("k", "at least", 5),
                                   ("z", "at least", 3), ("z", "less than", 2), ("e", "less than", 10))],
    "startend:quotation": [{}],
    "punctuation:no_comma": [{}],
    "keywords:frequency": [{"relation": r, "frequency": f} for r, f in
                           (("at least", 1), ("at least", 2), ("at least", 3), ("less than", 2))],
    "keywords:existence": [{}, {}, {}],
    "length_constraints:number_words": [{"relation": r, "num_words": n} for r, n in
                                        (("less than", 100), ("less than", 300), ("at least", 200),
                                         ("at least", 400), ("at least", 500))],
    "change_case:capital_word_frequency": [{"capital_relation": r, "capital_frequency": f} for r, f in
                                           (("at least", 5), ("at least", 10), ("at least", 20),
                                            ("less than", 3), ("less than", 10))],
    "length_constraints:number_sentences": [{"relation": r, "num_sentences": n} for r, n in
                                            (("less than", 3), ("less than", 8), ("at least", 5),
                                             ("at least", 12), ("at least", 20))],
    "change_case:english_capital": [{}],
    "length_constraints:number_paragraphs": [{"num_paragraphs": n} for n in (1, 2, 3, 4, 5)],
}
COMPANIONS = ("detectable_format:title", "keywords:forbidden_words")   # load arm, before the target


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def rule_instances() -> list[dict]:
    rng = random.Random(SEED)
    words = sorted(set(U.WORD_LIST) - {"a", "it", "if", "you", "she", "one", "two", "can", "will", "might"})
    freq_kw = rng.choice(words)
    exist_kw = [sorted(rng.sample(words, 2)) for _ in range(3)]
    out = []
    for t, ladder in LADDERS.items():
        for j, kw in enumerate(ladder):
            kw = dict(kw)
            if t == "keywords:frequency":
                kw["keyword"] = freq_kw
            if t == "keywords:existence":
                kw["keywords"] = exist_kw[j]
            iid = f"{t.split(':')[1]}-{j + 1}"
            out.append({"instance_id": iid, "type_id": t, "category": TYPE_INFO[t][0], "ladder_index": j,
                        "kwargs": kw, "kwargs_json": json.dumps(kw, sort_keys=True),
                        "rule_text": render_rule_text(t, kw)})
    assert len(out) == 45, len(out)
    assert len({r["rule_text"] for r in out}) == 45
    return out


def task_table() -> pd.DataFrame:
    P = pd.read_parquet(ROOT / "data/manifest/prompts.parquet", columns=["group_id", "task_key", "task_text"])
    T = P.drop_duplicates("task_key").sort_values("task_key").reset_index(drop=True)
    src = tasks()
    assert len(T) == 216 and set(T.task_key) == set(src)
    assert all(src[k]["task_text"] == x for k, x in zip(T.task_key, T.task_text))
    sp = json.loads((ROOT / "results/split_s3/proposed_split.json").read_text())
    assert sp["amendment"] == "split-s3-2026-11-23"
    split = {g: "train" for g in sp["train_groups"]} | {g: "test" for g in sp["test_groups"]}
    fold = json.loads((ROOT / "results/cv_s3/folds.json").read_text())["fold_of_group"]
    T["s3_split"] = T.group_id.map(split)
    T["task_set"] = T.s3_split.map({"train": "seen", "test": "unseen"})
    T["cv_fold"] = [int(fold[g]) if s == "train" else -1 for g, s in zip(T.group_id, T.s3_split)]
    T["allowed_types"] = [sorted(src[k]["source_type_list"]) for k in T.task_key]
    assert T.s3_split.notna().all() and Counter(T.task_set) == {"seen": 150, "unseen": 66}
    # balanced holdout offsets: seeded permutation of seen tasks, offset = rank mod N_HOLD
    seen = sorted(T.task_key[T.task_set == "seen"])
    random.Random(derive_seed(SEED, "holdout")).shuffle(seen)
    off = {k: i % N_HOLD for i, k in enumerate(seen)}
    T["hold_offset"] = [off.get(k, -1) for k in T.task_key]
    return T


def companions(T: pd.DataFrame, insts: list[dict]) -> dict[int, list[dict]]:
    """Per-task companions: title + a forbidden_words pair disjoint from every target keyword (seeded per task)."""
    used = {w for r in insts for w in r["kwargs"].get("keywords", [])} | {r["kwargs"].get("keyword") for r in insts}
    pool = sorted(set(U.WORD_LIST) - used - {"a", "it", "if", "you", "she", "one", "two", "can", "will", "might"})
    out = {}
    for k in T.task_key:
        fw = sorted(random.Random(derive_seed(SEED, "forbidden", int(k))).sample(pool, 2))
        out[int(k)] = [{"type_id": COMPANIONS[0], "kwargs": {}}, {"type_id": COMPANIONS[1], "kwargs": {"forbidden_words": fw}}]
        for c in out[int(k)]:
            c["kwargs_json"] = json.dumps(c["kwargs"], sort_keys=True)
            c["rule_text"] = render_rule_text(c["type_id"], c["kwargs"])
            c["category"] = TYPE_INFO[c["type_id"]][0]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    insts = rule_instances()
    T = task_table()
    comp = companions(T, insts)
    for t in LADDERS:
        assert all(not conflicts(t, c) for c in COMPANIONS), t
    prompts, rules = [], []
    for ji, ins in enumerate(insts):
        for tr in T.itertuples():
            if ins["type_id"] not in tr.allowed_types:
                continue
            assert all(c in tr.allowed_types for c in COMPANIONS)
            seen = tr.task_set == "seen"
            cell_split = ("tcell" if (tr.hold_offset + ji) % N_HOLD == 0 else "train") if seen else "ttask"
            cell = f"t{tr.task_key:03d}-{ins['instance_id']}"
            for arm in ARMS:
                rl = ([] if arm == "k1" else comp[int(tr.task_key)]) + [ins]
                text = serialize_prompt(tr.task_text, [r["rule_text"] for r in rl])
                pos, spans = len(tr.task_text) + len(PROMPT_HEADER), []
                for r in rl:
                    pos += 2
                    spans.append((pos, pos + len(r["rule_text"])))
                    pos += len(r["rule_text"]) + 1
                for (a, b), r in zip(spans, rl):
                    assert text[a:b] == r["rule_text"]
                pid = f"rtg-{arm}-{cell}"
                prompts.append({"prompt_id": pid, "cell_id": cell, "arm": arm, "k": len(rl),
                                "task_key": int(tr.task_key), "group_id": tr.group_id, "task_set": tr.task_set,
                                "cv_fold": tr.cv_fold, "cell_split": cell_split, "instance_id": ins["instance_id"],
                                "target_type_id": ins["type_id"], "ladder_index": ins["ladder_index"],
                                "task_text": tr.task_text, "task_char_span": [0, len(tr.task_text)],
                                "prompt_text": text, "prompt_sha256": sha(text), "n_chars": len(text), "version": VERSION})
                for p, ((a, b), r) in enumerate(zip(spans, rl), 1):
                    rules.append({"prompt_id": pid, "cell_id": cell, "arm": arm, "position": p, "k": len(rl),
                                  "is_target": p == len(rl), "instance_id": r.get("instance_id", f"companion-{p}"),
                                  "type_id": r["type_id"], "category": r["category"], "kwargs_json": r["kwargs_json"],
                                  "rule_text": r["rule_text"], "char_start": a, "char_end": b,
                                  "exact_rule_hash": sha(r["type_id"] + r["kwargs_json"])[:16], "version": VERSION})
    # no-rule arm: each task's bare text, so its default output (counts, quotes, commas) can be measured
    for tr in T.itertuples():
        pid = f"rtg-norule-t{tr.task_key:03d}"
        prompts.append({"prompt_id": pid, "cell_id": f"t{tr.task_key:03d}-norule", "arm": "norule", "k": 0,
                        "task_key": int(tr.task_key), "group_id": tr.group_id, "task_set": tr.task_set,
                        "cv_fold": tr.cv_fold, "cell_split": "norule", "instance_id": "none",
                        "target_type_id": "none", "ladder_index": -1, "task_text": tr.task_text,
                        "task_char_span": [0, len(tr.task_text)], "prompt_text": tr.task_text,
                        "prompt_sha256": sha(tr.task_text), "n_chars": len(tr.task_text), "version": VERSION})
    prompts, rules = pd.DataFrame(prompts), pd.DataFrame(rules)
    assert prompts.prompt_id.is_unique and len(prompts) == 2 * 5979 + 216, len(prompts)
    k1 = prompts[prompts.arm == "k1"]
    hold = k1[k1.task_set == "seen"].groupby("instance_id").cell_split.apply(lambda s: (s == "tcell").mean())
    pd.DataFrame(insts).drop(columns="kwargs").to_parquet(OUT / "rule_instances.parquet")
    T.to_parquet(OUT / "tasks.parquet")
    prompts.to_parquet(OUT / "prompts.parquet")
    rules.to_parquet(OUT / "prompt_rules.parquet")

    cfg = load_config()
    summary = {"version": VERSION, "run_name": RUN_NAME, "seed": SEED, "n_samples": N_SAMPLES,
               "n_instances": len(insts), "n_cells": int(len(k1)), "n_prompts": len(prompts), "prompts_by_arm": prompts.arm.value_counts().to_dict(), "n_rule_rows": len(rules),
               "cells_by_split": k1.cell_split.value_counts().to_dict(),
               "cells_by_type": k1.target_type_id.value_counts().to_dict(),
               "tcell_share_per_instance": {"min": float(hold.min()), "max": float(hold.max())},
               "tcell_cells_per_seen_task": k1[k1.task_set == "seen"].groupby("task_key").cell_split
               .apply(lambda s: int((s == "tcell").sum())).describe().round(2).to_dict(),
               "rule_texts": {r["instance_id"]: r["rule_text"] for r in insts}}
    by = dict(tuple(rules.groupby("prompt_id", sort=False)))
    for m in ("llama", "qwen"):
        tk = []
        for r in prompts.itertuples():
            rr = by[r.prompt_id].sort_values("position") if r.prompt_id in by else rules.iloc[:0]
            e = encode(m, r.prompt_text, list(zip(rr.char_start, rr.char_end)), tuple(r.task_char_span))
            tk.append({"prompt_id": r.prompt_id, "input_ids": e["input_ids"], "n_input_tokens": e["n_input_tokens"],
                       "rendered_sha256": sha(e["rendered"]), "rule_token_spans": e["rule_token_spans"],
                       "rule_span_straddles": e["rule_span_straddles"], "task_token_span": e["task_token_span"]})
        tk = pd.DataFrame(tk)
        mx = int(tk.n_input_tokens.max()) + cfg["models"][m]["decoding"]["max_new_tokens"]
        assert mx <= 8192, mx
        tk.to_parquet(OUT / f"tokenized_{m}.parquet")
        base = cfg["seeds"]["generation"]
        w = pd.DataFrame([{"prompt_id": p, "sample_index": s,
                           "seed": derive_seed(base, "vllm", m, RUN_NAME, p, s) % (1 << 31)}
                          for p in prompts.prompt_id for s in range(N_SAMPLES)])
        order = {p: i for i, p in enumerate(prompts.prompt_id)}
        w["chunk"] = [order[p] * N_CHUNKS // len(order) for p in w.prompt_id]
        w.to_parquet(OUT / f"worklist_{m}.parquet")
        summary[f"tokens_{m}"] = tk.n_input_tokens.describe().round(1).to_dict()
        summary[f"worklist_{m}"] = {"records": len(w),
                                    "sha256": hashlib.sha256((OUT / f"worklist_{m}.parquet").read_bytes()).hexdigest(),
                                    "tokenized_sha256": hashlib.sha256((OUT / f"tokenized_{m}.parquet").read_bytes()).hexdigest()}
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "rule_texts"}, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
