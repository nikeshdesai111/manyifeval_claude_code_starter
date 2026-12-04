"""E5 of PRESPEC_explain_gain (DRAFT on TRAIN; frozen before TEST): is the largest companion effect (a title
instruction raises quotation violations) a mechanical conflict between the two checks?

Run (TRAIN only until the spec is frozen), from the starter checkout:
  MIFE_K10_SPLIT=train .venv/bin/python pilots/results_page_v2/explain_e5.py
Writes tables/explain_e5_{split}.csv. Stored responses and stored verifier outcomes only; nothing is regenerated or
re-verified. Descriptive, k <= 4, prompts that contain the quotation instruction.

Form of each response (text stripped of outer whitespace), by a deterministic string check:
  quoted_whole        starts and ends with a double quotation mark (what the verifier requires)
  title_then_quoted   starts with "<<", ends with a quotation mark, and a quotation mark opens after the title
  first_line_quoted   starts with a quotation mark that closes at the end of the first line, and the response does
                      not end with one (the quotation marks went on the title or opening line, not the response)
  no_outer_quotes     neither starts nor ends with a quotation mark
  other               anything else
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[2]
K10 = ROOT / "pilots" / "high_k" / "data"
OUT = Path(__file__).resolve().parent / "tables"
SPLIT = os.environ.get("MIFE_K10_SPLIT", "train")
GENS = ["llama", "gemma2b", "gemma9b"]
Q, T = "startend:quotation", "detectable_format:title"
TITLE = re.compile(r"^<<[^\n]+>>")
FORMS = ["quoted_whole", "title_then_quoted", "first_line_quoted", "no_outer_quotes", "other"]


def form(t: str) -> str:
    t = t.replace("<end_of_turn>", "").strip()  # Gemma shards keep the end-of-turn marker; the verifier input did not
    s, e = t.startswith('"'), t.endswith('"')
    if s and e and len(t) > 1:
        return "quoted_whole"
    if s and not e and t.split("\n", 1)[0].rstrip().endswith('"') and len(t.split("\n", 1)[0].strip()) > 1:
        return "first_line_quoted"
    m = TITLE.match(t)
    if m and e and '"' in t[m.end():-1]:
        return "title_then_quoted"
    if not s and not e:
        return "no_outer_quotes"
    return "other"


def main():
    P = pd.read_parquet(K10 / "inputs" / "prompts.parquet", columns=["prompt_id", "split", "k", "ordered_type_ids"])
    P = P[(P.split == SPLIT) & (P.k <= 4)]
    P = P[P.ordered_type_ids.apply(lambda t: Q in t)].copy()
    P["title_present"] = P.ordered_type_ids.apply(lambda t: T in t)
    ids = set(P.prompt_id)
    rows = []
    for g in GENS:
        V = pd.read_parquet(K10 / "verification" / f"{g}_{SPLIT}.parquet",
                            columns=["prompt_id", "sample_index", "type_id", "violated"],
                            filters=[("type_id", "==", Q)])
        V = V[V.prompt_id.isin(ids)]
        files = sorted((K10 / "generations" / g).glob("shard_*.parquet"))
        d = ds.dataset([str(f) for f in files], format="parquet")
        R = d.to_table(columns=["prompt_id", "sample_index", "response_text"],
                       filter=ds.field("prompt_id").isin(list(ids))).to_pandas()
        R = R.drop_duplicates(["prompt_id", "sample_index"])
        D = V.merge(R, on=["prompt_id", "sample_index"], how="inner").merge(P[["prompt_id", "k", "title_present"]], on="prompt_id")
        D["form"] = D.response_text.map(form)
        for tp, x in D.groupby("title_present"):
            n = len(x)
            rec = {"split": SPLIT, "generator": g, "title_present": bool(tp), "n_responses": n, "n_prompts": x.prompt_id.nunique(),
                   "quotation_violated_pct": 100 * x.violated.mean()}
            for f in FORMS:
                rec[f"{f}_pct"] = 100 * (x.form == f).mean()
            v = x[x.violated == 1]
            for f in FORMS[1:]:
                rec[f"of_violations_{f}_pct"] = 100 * (v.form == f).mean() if len(v) else float("nan")
            rec["check_quoted_whole_but_violated"] = int(((x.form == "quoted_whole") & (x.violated == 1)).sum())
            rows.append(rec)
        print(g, "responses", len(D), flush=True)
    OUT.mkdir(exist_ok=True)
    R_ = pd.DataFrame(rows)
    R_.to_csv(OUT / f"explain_e5_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 250):
        print(R_.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
