"""Build the distractor pilot prompts, per-model tokenization and worklists (run on the Mac, repo root, PYTHONPATH=src).

    python pilots/distractors/code/build.py            # writes pilots/distractors/data/inputs/
Reads only frozen manifest files and S3 split/fold files. Writes nothing outside pilots/distractors/.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

from mife.chat import encode, tokenizer
from mife.config import ROOT, derive_seed, load_config
from mife.source import PROMPT_HEADER

PILOT = ROOT / "pilots" / "distractors"
OUT = PILOT / "data" / "inputs"
RUN_NAME = "pilot_distractors_20261125"
VERSION = "pilot-distractors-2026-11-25"
SEED = 20261125
FORMAT_TYPES = {"detectable_format:title", "detectable_format:number_bullet_lists",
                "detectable_content:number_placeholders", "startend:quotation"}
LEVELS = {"d0": 0, "d1k": 1000, "d4k": 4000}
FRAME = "\n\nThe following passage is unrelated to the task.\n\n"
N_SAMPLES = 10
N_CHUNKS = 4
WIKITEXT = ("Salesforce/wikitext", ["wikitext-103-raw-v1/validation-00000-of-00001.parquet",
                                    "wikitext-103-raw-v1/test-00000-of-00001.parquet"])
BAD = re.compile(r'["“”<>\[\]{}*#|=@]')
CAPS = re.compile(r"\b[A-Z]{2,}\b")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def select_groups() -> tuple[list[str], dict]:
    folds = json.loads((ROOT / "results/cv_s3/folds.json").read_text())["folds"]
    train = set(json.loads((ROOT / "results/split_s3/proposed_split.json").read_text())["train_groups"])
    pools = {json.loads(l)["group_id"]: json.loads(l) for l in (ROOT / "data/manifest/rule_pools.jsonl").open()}
    rng = random.Random(SEED)
    chosen, log = [], {}
    for i, fold in enumerate(folds):
        assert set(fold) <= train, "fold holds a non-TRAIN group"
        elig = sorted(g for g in fold if sum(r["type_id"] in FORMAT_TYPES for r in pools[g]["rules"]) >= 2)
        pick = sorted(rng.sample(elig, 2))
        chosen += pick
        log[f"fold{i}"] = {"eligible": elig, "chosen": pick}
    return chosen, {"folds": log, "pools": {g: pools[g] for g in chosen}}


def keywords(pools: dict) -> set[str]:
    kw = set()
    for p in pools.values():
        for r in p["rules"]:
            k = r["kwargs"]
            for key in ("keyword", "keywords", "forbidden_words"):
                v = k.get(key)
                if v:
                    kw |= {w.lower() for w in ([v] if isinstance(v, str) else v)}
    return kw


def detok(line: str) -> str:
    s = line.strip()
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([,.;:!?%)])", r"\1", s)
    s = s.replace("( ", "(")
    s = re.sub(r" '(s|re|ve|d|ll|m)\b", r"'\1", s)
    s = s.replace(" n't", "n't").replace(" '", "'")
    return s


def paragraphs(kw: set[str]) -> tuple[list[str], dict]:
    from huggingface_hub import hf_hub_download
    rows, files = [], {}
    for f in WIKITEXT[1]:
        p = hf_hub_download(WIKITEXT[0], f, repo_type="dataset")
        files[f] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        rows += pd.read_parquet(p)["text"].tolist()
    keep, n_raw = [], 0
    for line in rows:
        s = line.strip()
        if not s or s.startswith("="):
            continue
        n_raw += 1
        t = detok(s)
        words = re.findall(r"[A-Za-z']+", t)
        if len(t.split()) < 60 or BAD.search(t) or "@" in t or CAPS.search(t):
            continue
        if {w.lower() for w in words} & kw:
            continue
        keep.append(t)
    keep = list(dict.fromkeys(keep))
    return keep, {"source": WIKITEXT[0], "files_sha256": files, "raw_paragraphs": n_raw, "kept": len(keep)}


def passages(base_ids: list[str], paras: list[str]) -> dict[str, dict]:
    tok = tokenizer("llama")
    ntok = [len(tok(p + "\n\n", add_special_tokens=False)["input_ids"]) for p in paras]
    out = {}
    for b in base_ids:
        order = list(range(len(paras)))
        random.Random(derive_seed(SEED, "distractor", b)).shuffle(order)
        res, total, used = {}, 0, []
        for i in order:
            used.append(i)
            total += ntok[i]
            for lv, target in LEVELS.items():
                if target and lv not in res and total >= target:
                    res[lv] = list(used)
            if "d4k" in res:
                break
        out[b] = res
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    groups, glog = select_groups()
    P = pd.read_parquet(ROOT / "data/manifest/prompts.parquet")
    R = pd.read_parquet(ROOT / "data/manifest/prompt_rules.parquet")
    P = P[P.group_id.isin(groups)]
    rng = random.Random(SEED + 1)
    task_of = {g: rng.choice(sorted(P[P.group_id == g].task_key.unique())) for g in groups}
    P = P[[task_of[g] == t for g, t in zip(P.group_id, P.task_key)]].sort_values("prompt_id").reset_index(drop=True)
    assert len(P) == 246 * len(groups), len(P)
    assert P.groupby("group_id").config_id.nunique().eq(246).all()
    R = R[R.prompt_id.isin(set(P.prompt_id))]
    Rg = dict(tuple(R.groupby("prompt_id")))
    kw = keywords(glog["pools"])
    paras, plog = paragraphs(kw)
    pas = passages(P.prompt_id.tolist(), paras)

    prompts, rules = [], []
    for row in P.itertuples():
        rr = Rg[row.prompt_id].sort_values("position")
        assert len(rr) == row.k
        for lv in LEVELS:
            ids = [] if lv == "d0" else pas[row.prompt_id][lv]
            dis = "" if lv == "d0" else FRAME + "\n\n".join(paras[i] for i in ids)
            head = row.task_text + dis + PROMPT_HEADER
            text, spans, pos = head, [], len(head)
            lines = []
            for j, r in enumerate(rr.itertuples()):
                if j:
                    text += "\n"
                    pos += 1
                text += "- "
                pos += 2
                spans.append((pos, pos + len(r.rule_text)))
                text += r.rule_text
                pos += len(r.rule_text)
            if lv == "d0":
                assert text == row.prompt_text, row.prompt_id
                assert [tuple(s) for s in spans] == list(zip(rr.char_start, rr.char_end))
            for (a, b), r in zip(spans, rr.itertuples()):
                assert text[a:b] == r.rule_text
            pid = f"{row.prompt_id}-{lv}"
            prompts.append({"prompt_id": pid, "base_prompt_id": row.prompt_id, "distractor_level": lv,
                            "group_id": row.group_id, "task_key": row.task_key, "config_id": row.config_id,
                            "subset_id": row.subset_id, "chain_index": row.chain_index, "k": row.k,
                            "coa_row": row.coa_row, "ordered_rule_ids": list(row.ordered_rule_ids),
                            "ordered_type_ids": list(row.ordered_type_ids), "task_text": row.task_text,
                            "task_char_span": [0, len(row.task_text)], "distractor_paragraph_ids": ids,
                            "distractor_text": dis, "prompt_text": text, "prompt_sha256": sha(text),
                            "n_chars": len(text), "version": VERSION})
            for (a, b), r in zip(spans, rr.itertuples()):
                rules.append({"prompt_id": pid, "base_prompt_id": row.prompt_id, "distractor_level": lv,
                              "position": r.position, "k": r.k, "rule_id": r.rule_id, "type_id": r.type_id,
                              "category": r.category, "is_format": r.type_id in FORMAT_TYPES,
                              "kwargs_json": r.kwargs_json, "rule_text": r.rule_text, "char_start": a, "char_end": b,
                              "exact_rule_hash": r.exact_rule_hash, "group_id": r.group_id, "version": VERSION})
    prompts, rules = pd.DataFrame(prompts), pd.DataFrame(rules)
    # nesting: the 1k passage is a prefix of the 4k passage
    piv = prompts.pivot(index="base_prompt_id", columns="distractor_level", values="distractor_paragraph_ids")
    assert all(list(b[:len(a)]) == list(a) for a, b in zip(piv.d1k, piv.d4k))
    prompts.to_parquet(OUT / "prompts.parquet")
    rules.to_parquet(OUT / "prompt_rules.parquet")

    cfg = load_config()
    summary = {"version": VERSION, "run_name": RUN_NAME, "seed": SEED, "groups": groups,
               "task_of_group": {g: int(t) for g, t in task_of.items()}, "selection": glog["folds"],
               "distractor": {**plog, "frame": FRAME, "levels_llama_tokens": LEVELS,
                              "excluded_keywords": sorted(kw)},
               "n_prompts": len(prompts), "n_rule_rows": len(rules),
               "n_format_rule_rows": int(rules.is_format.sum()), "n_samples": N_SAMPLES}
    rules_by = dict(tuple(rules.groupby("prompt_id", sort=False)))
    for m in ("llama", "qwen"):
        tk = []
        for r in prompts.itertuples():
            rr = rules_by[r.prompt_id].sort_values("position")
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
        lv = prompts.set_index("prompt_id").distractor_level
        summary[f"tokens_{m}"] = tk.assign(lv=tk.prompt_id.map(lv)).groupby("lv").n_input_tokens.describe().round(1).to_dict("index")
        summary[f"worklist_{m}"] = {"records": len(w), "sha256": hashlib.sha256((OUT / f"worklist_{m}.parquet").read_bytes()).hexdigest(),
                                    "tokenized_sha256": hashlib.sha256((OUT / f"tokenized_{m}.parquet").read_bytes()).hexdigest()}
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("groups", "n_prompts", "n_rule_rows", "n_format_rule_rows")}, default=str))
    print(json.dumps(summary["distractor"] | {"excluded_keywords": len(kw)}, default=str)[:600])
    print(json.dumps({m: summary[f"tokens_{m}"] for m in ("llama", "qwen")}, default=str))


if __name__ == "__main__":
    sys.exit(main())
