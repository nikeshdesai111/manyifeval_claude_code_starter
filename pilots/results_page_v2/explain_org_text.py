"""What a violation looks like (TRAIN only; stored responses, released checker counts; nothing generated or re-verified).
For the bullet-list and paragraph instructions, every stored TRAIN response to a list of three or more instructions is
classified from the count the released checker uses:
  bullet lists   n = number of bullet lines;         none (n = 0) / too few (0 < n < required) / too many / exact
  paragraphs     n = paragraphs separated by ***;     none (no *** divider and more than one required) / too few / too many / exact
The class is checked against the stored verifier label (agreement reported). Aggregated per (pool, task, instruction, k,
slot class) so that no response text is stored. Only TRAIN rows are materialised from the shards (filter on the pool id).
  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_org_text.py
Writes results/k10_paper/explain/features/org_text_<model>.parquet and tables/explain_org_text_check_train.csv
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.compute as pc, pyarrow as pa
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HK = ROOT / "pilots" / "high_k" / "data"
FEAT = ROOT / "results" / "k10_paper" / "explain" / "features"
from mife.k10paper import kdata
TYPES = {"detectable_format:number_bullet_lists": "num_bullets", "length_constraints:number_paragraphs": "num_paragraphs"}
EOT = "<end_of_turn>"
rules = {}
for l in (HK / "inputs" / "pools.jsonl").open():
    for r in json.loads(l)["rules"]:
        rules[r["rule_id"]] = r
R = kdata.prompt_rules("train")
R = R[R.type_id.isin(TYPES) & (R.k >= 3)][["prompt_id", "position", "k", "rule_id", "type_id", "group_id", "task_key"]]
R["req"] = [int(rules[r]["kwargs"][TYPES[t]]) for r, t in zip(R.rule_id, R.type_id)]
R["cls"] = np.where(R.position == 1, "first", np.where(R.position == R.k, "last", "interior"))
train_groups = pa.array(sorted(R.group_id.unique()))
want = set(R.prompt_id)
want_arr = pa.array(sorted(want), type=pa.large_string())


def n_bullets(t):
    """Bullet lines as the released BulletListChecker counts them (a line whose first non-blank character is '-' or a
    '*' not followed by another '*'), computed line by line: the checker's own regular expressions take quadratic time
    on responses that end in long runs of blank lines. Agreement with the stored verifier label is reported."""
    n = 0
    for line in t.split("\n"):
        s_ = line.lstrip()
        if s_ and (s_[0] == "-" or (s_[0] == "*" and len(s_) > 1 and s_[1] != "*")):
            n += 1
    return n


def n_paragraphs(t):
    """The released ParagraphChecker's count; -1 where it rejects the response (an empty paragraph in the middle)."""
    ps = re.split(r"\s?\*\*\*\s?", t)
    n = len(ps)
    for i, p in enumerate(ps):
        if not p.strip():
            if i == 0 or i == len(ps) - 1:
                n -= 1
            else:
                return -1
    return n


chk = []
for gen in ("llama", "gemma2b", "gemma9b"):
    V = pd.read_parquet(HK / "verification" / f"{gen}_train.parquet", columns=["prompt_id", "sample_index", "rule_id", "violated"])
    V = V[V.rule_id.isin(set(R.rule_id)) & V.prompt_id.isin(want)]
    D = ds.dataset([str(f) for f in sorted((HK / "generations" / gen).glob("shard_*.parquet"))], format="parquet")
    flt = pc.is_in(ds.field("prompt_id"), value_set=want_arr)        # TRAIN prompts with one of the two instructions only
    parts = []
    for b in D.to_batches(columns=["prompt_id", "sample_index", "response_text"], filter=flt, batch_size=20000):
        t = b.to_pandas()
        if not len(t):
            continue
        txt = [x.split(EOT, 1)[0] for x in t.response_text]
        parts.append(pd.DataFrame({"prompt_id": t.prompt_id.values, "sample_index": t.sample_index.values,
                                   "nb": [n_bullets(x) for x in txt], "np": [n_paragraphs(x) for x in txt], "div": ["***" in x for x in txt]}))
    T = pd.concat(parts).drop_duplicates(["prompt_id", "sample_index"])
    X = V.merge(R, on=["prompt_id", "rule_id"], validate="many_to_one").merge(T, on=["prompt_id", "sample_index"], how="left", validate="many_to_one")
    assert X.nb.notna().all(), int(X.nb.isna().sum())
    bl = X.type_id == "detectable_format:number_bullet_lists"
    n = np.where(bl, X.nb, X["np"])
    X["none"] = np.where(bl, X.nb == 0, (~X["div"]) & (X.req > 1))
    X["few"] = (~X["none"]) & (n >= 0) & (n < X.req)
    X["many"] = (~X["none"]) & (n > X.req)
    X["other"] = (~X["none"]) & (n < 0)
    X["viol_from_count"] = n != X.req
    chk.append(dict(split="train", generator=gen, responses=len(X), agreement_with_verifier=float((X.viol_from_count == X.violated.astype(bool)).mean())))
    A = X.groupby(["type_id", "group_id", "task_key", "rule_id", "req", "k", "cls"]).agg(
        n=("violated", "size"), viol=("violated", "sum"), none=("none", "sum"), few=("few", "sum"), many=("many", "sum"), other=("other", "sum")).reset_index()
    A.to_parquet(FEAT / f"org_text_{gen}.parquet", index=False)
    pd.DataFrame(chk).to_csv(HERE / "tables" / "explain_org_text_check_train.csv", index=False)
    print(gen, chk[-1], flush=True)
