"""Failure-mode audit (replaces G4; exploratory, TRAIN only): HOW do responses fail the bullets, quotation and title
instructions? Stored responses and stored verifier outcomes only; fixed text rules, written before looking at any output.

quotation (checker: stripped text starts and ends with a straight double quote)
  no_quotes            no straight double quote anywhere (curly_quotes if it starts with a curly opening quote or ends with a curly closing one)
  text_after_close     starts with a quote, does not end with one
  text_before_open     ends with a quote, does not start with one   (sub-flag before: title "<<", heading "#" / "**", other)
  quotes_inside_only   quotes present, neither first nor last character
title (checker: a non-empty <<...>> on one line)
  markdown_heading / bold_title   first non-empty line starts with "#" / is wrapped in "**", no <<
  malformed_angle      contains "<<" but no valid title
  no_title             none of these
bullets (checker: lines starting "* " or "-" must number exactly N)
  numbered_instead     no counted line, at least one "1." / "1)" line
  no_list              no counted line, no numbered line
  too_many_divider     too many, and exactly N once divider-like lines ("---", "* * *") are removed
  too_many / too_few   otherwise
Writes results/k10_paper/explain/features/audit_<model>.parquet (counts per task, instruction, count k, mode, companions
present) and tables/explain_audit_modes_train.csv.
  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_audit.py
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HK = ROOT / "pilots" / "high_k" / "data"
FEAT = ROOT / "results" / "k10_paper" / "explain" / "features"
GENS = ("llama", "gemma2b", "gemma9b")
EOT = "<end_of_turn>"
TY = {"startend:quotation": "quotation", "detectable_format:title": "title", "detectable_format:number_bullet_lists": "bullets"}
FLAG = {"detectable_format:title": "c_title", "startend:quotation": "c_quote", "detectable_format:number_bullet_lists": "c_bullets",
        "length_constraints:number_paragraphs": "c_paragraphs"}
STAR, DASH = re.compile(r"^\s*\*[^\*].*$", re.M), re.compile(r"^\s*-.*$", re.M)
NUM, DIV = re.compile(r"^\s*\d+[.)]\s", re.M), re.compile(r"^\s*(?:[-*]\s*){3,}$", re.M)
TITLE = re.compile(r"<<[^\n]+>>")

def mode(ty, t, viol, n):
    t = t.split(EOT, 1)[0].strip()
    if not viol:
        return "ok", ""
    if ty == "quotation":
        s, e = t[:1] == '"', t[-1:] == '"' and len(t) > 1
        if '"' not in t:
            return ("curly_quotes" if t[:1] == "“" or t[-1:] == "”" else "no_quotes"), ""
        if s and not e:
            return "text_after_close", ""
        sub = "title" if t.startswith("<<") else "heading" if t.startswith(("#", "**")) else "other"
        return ("text_before_open" if e else "quotes_inside_only" if not s else "other"), sub
    if ty == "title":
        if "<<" in t:
            return "malformed_angle", ""
        a = next((l.strip() for l in t.split("\n") if l.strip()), "")
        if a.startswith("#"):
            return "markdown_heading", ""
        if a.startswith("**") and a.rstrip(":").endswith("**"):
            return "bold_title", ""
        return "no_title", ""
    c = len(STAR.findall(t)) + len(DASH.findall(t))
    if c == 0:
        return ("numbered_instead" if NUM.search(t) else "no_list"), ""
    if c > n:
        return ("too_many_divider" if c - len(DIV.findall(t)) == n else "too_many"), ""
    return ("too_few" if c < n else "other"), ""

rules = {}
for l in (HK / "inputs" / "pools.jsonl").open():
    for r in json.loads(l)["rules"]:
        rules[r["rule_id"]] = r
summ = []
for g in GENS:
    V = pd.read_parquet(HK / "verification" / f"{g}_train.parquet",
                        columns=["prompt_id", "sample_index", "group_id", "task_key", "k", "rule_id", "type_id", "violated"])
    fl = V[V.sample_index == 0][["prompt_id", "type_id"]]
    flags = {c: set(fl.prompt_id[fl.type_id == t]) for t, c in FLAG.items()}
    V = V[V.type_id.isin(TY)].copy()
    V["prompt_id"] = V.prompt_id.astype("category")
    want = set(V.prompt_id.cat.categories)
    out = []
    for f in sorted((HK / "generations" / g).glob("shard_*.parquet")):
        t = pq.read_table(f, columns=["prompt_id", "sample_index", "response_text"]).to_pandas()
        t = t[t.prompt_id.isin(want)]
        if not len(t):
            continue
        m = V[V.prompt_id.isin(set(t.prompt_id))].merge(t, on=["prompt_id", "sample_index"], how="inner")
        res = [mode(TY[r.type_id], r.response_text, r.violated, rules[r.rule_id]["kwargs"].get("num_bullets", 0)) for r in m.itertuples()]
        m["mode"], m["sub"] = [x[0] for x in res], [x[1] for x in res]
        out.append(m.drop(columns=["response_text"]))
    A = pd.concat(out).drop_duplicates(["prompt_id", "sample_index", "rule_id"])
    assert len(A) == len(V), (len(A), len(V))
    A["prompt_id"] = A.prompt_id.astype(str)
    for c, s in flags.items():
        A[c] = A.prompt_id.isin(s)
    A["type"] = A.type_id.map(TY)
    C = A.groupby(["group_id", "task_key", "rule_id", "type", "k", "mode", "sub"] + list(flags.keys())).size().rename("n").reset_index()
    C.to_parquet(FEAT / f"audit_{g}.parquet")
    C["band"] = np.where(C.k == 1, "k1", np.where(C.k <= 4, "k2_4", "k5_10"))
    for (ty, b), d in C.groupby(["type", "band"]):
        tot, fail = d.n.sum(), d.n[d["mode"] != "ok"].sum()
        for (mo, su), n in d[d["mode"] != "ok"].groupby(["mode", "sub"]).n.sum().items():
            summ.append({"model": g, "type": ty, "band": b, "mode": mo, "sub": su, "n": int(n), "n_fail": int(fail), "n_responses": int(tot),
                         "fail_rate": fail / tot, "share_of_failures": n / fail if fail else np.nan})
    print(g, "done", len(A), flush=True)
    pd.DataFrame(summ).to_csv(HERE / "tables" / "explain_audit_modes_train.csv", index=False)
S = pd.DataFrame(summ)
S["m"] = S["mode"] + np.where(S["sub"] != "", ":" + S["sub"], "")
with pd.option_context("display.width", 250, "display.max_rows", 300):
    print(S.pivot_table(index=["type", "m"], columns=["model", "band"], values="share_of_failures").round(2).to_string())
    print(S.drop_duplicates(["model", "type", "band"]).pivot(index="type", columns=["model", "band"], values="fail_rate").round(3).to_string())
