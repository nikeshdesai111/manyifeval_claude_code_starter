"""T1 of the task-explanation plan (DRAFT; no outcome is read here): length (L), organisation (F) and natural
propensity (N) features from the stored rule-free responses (20 per task and model), with the reliability gate.

Run from the starter checkout (all 216 tasks are scored; only TRAIN tasks enter the reliability table and the z-scores):
  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_t1.py
Writes results/k10_paper/explain/features/t1_task_<model>.parquet   one row per task: L, F1..F3 (+ _a/_b halves)
       results/k10_paper/explain/features/t1_cell_<model>.parquet   one row per (task, exact instruction): N, dir (+ halves)
       tables/task_feature_dictionary.csv, tables/task_feature_reliability.csv
Nothing is generated or verified; no K10 rule-bearing response, label or prediction is read.

L   mean log(1 + words) (IFEval word counter).
F1  share of responses whose first non-empty line is a heading or title-like line
F2  mean share of non-empty lines that are list items, headings or table rows
F3  mean log((words + 1) / (sentences + 1))      (not used for number_sentences, where it is N)
N   per instruction type, the checker's own count q relative to its exposure (see DICT), mean over responses.
dir -1 for "at least" count instructions, +1 for "less than", +1 otherwise; N and L are multiplied by dir downstream so
    that a larger value always means "further from compliance" within a type.
Halves: even / odd sample index (10 / 10), as in the awkwardness spec.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AWK = ROOT / "pilots" / "awkwardness"
OUT = HERE / "tables"
FEAT = ROOT / "results" / "k10_paper" / "explain" / "features"
sys.path.insert(0, str(AWK / "code"))
import measures as M  # noqa: E402
from mife import source as _S  # noqa: E402,F401  (puts the pinned IFEval package on the path)

GENS = ("llama", "gemma2b", "gemma9b")
EOT = "<end_of_turn>"
LIST = re.compile(r"^\s*(?:[-*+•]\s|\d+[.)]\s|#|\|)")
RATE = {  # type -> exposure
    "length_constraints:number_sentences": "words", "keywords:frequency": "words",
    "keywords:letter_frequency": "chars", "change_case:capital_word_frequency": "words", "punctuation:no_comma": "words"}
RAWCOUNT = {"detectable_content:number_placeholders"}
DIST = {"detectable_format:number_bullet_lists", "length_constraints:number_paragraphs", "keywords:existence",
        "keywords:forbidden_words", "change_case:english_capital", "change_case:english_lowercase"}
NONE = {"length_constraints:number_words", "detectable_format:title", "startend:quotation"}
DICT = [
    ("ALL", "L", "mean log(1 + words)", "none", "log words", "x dir for count instructions", "empty response counts as 0 words", True, ""),
    ("ALL", "F1", "first non-empty line is a heading or title-like line", "responses", "share", "+", "empty response = 0", True, "aimed at title and quotation"),
    ("ALL", "F2", "lines that are list items, headings or table rows", "non-empty lines", "share", "+", "no lines = 0", True, ""),
    ("ALL", "F3", "log((words + 1) / (sentences + 1))", "sentences", "log words per sentence", "+", "smoothed", True, "dropped for number_sentences"),
] + [(t, "N", "log(q + 0.5) - log(exposure + 1), q = the checker's count", e, "log rate", "x dir", "smoothed", True, "") for t, e in RATE.items()] \
  + [(t, "N", "log(q + 0.5), q = the checker's count", "none", "log count", "x dir (at least)", "smoothed", True, "almost always zero; not length-adjusted") for t in RAWCOUNT] \
  + [(t, "N", "the awkwardness spec's distance (measures.distance)", "none", "as in the awkwardness spec", "+", "as there", True,
      "exact-count or already a share; no length split") for t in sorted(DIST)] \
  + [(t, "N", "", "", "", "", "", False, "its quantity is L" if t.endswith("number_words") else "never occurs in rule-free responses") for t in sorted(NONE)]


def direction(type_id: str, kw: dict) -> int:
    if type_id in M.RELATION:
        return -1 if kw[M.RELATION[type_id][1]] == "at least" else 1
    if type_id in RAWCOUNT:
        return -1
    return 1


def task_features(text: str) -> dict:
    lines = [l for l in text.split("\n") if l.strip()]
    w, s = M.count_words(text), M.count_sentences(text) if text.strip() else 0
    f1 = 0.0
    if lines:
        a = lines[0].strip()
        blocks = [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
        short_title = len(a.split()) <= 12 and a[-1] not in ".!?:,;" and len(blocks) > 1 and blocks[0].strip() == a
        f1 = float(a.startswith("#") or (a.startswith("**") and a.rstrip(":").endswith("**")) or a.startswith("<<")
                   or a.lower().startswith("title:") or short_title)
    return {"words": w, "chars": len(text), "L": math.log1p(w), "F1": f1,
            "F2": float(np.mean([bool(LIST.match(l)) for l in lines])) if lines else 0.0,
            "F3": math.log((w + 1) / (s + 1))}


def n_raw(type_id: str, kw: dict, text: str, tf: dict) -> float:
    if type_id in NONE:
        return float("nan")
    if type_id in DIST:
        return float(M.distance(type_id, kw, text))
    q = M.count(type_id, kw, text)
    if type_id in RAWCOUNT:
        return math.log(q + 0.5)
    return math.log(q + 0.5) - math.log(tf[RATE[type_id]] + 1)


def halves(df: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    out = df.groupby(keys)[cols].mean()
    for h, m in (("a", df.sample_index % 2 == 0), ("b", df.sample_index % 2 == 1)):
        out = out.join(df[m].groupby(keys)[cols].mean().add_suffix(f"_{h}"))
    return out.reset_index()


def sb(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan, np.nan
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return r, 2 * r / (1 + r)


def main():
    T = pd.read_parquet(AWK / "data" / "inputs" / "tasks.parquet")
    pools = {}
    for l in (ROOT / "pilots" / "high_k" / "data" / "inputs" / "pools.jsonl").open():
        e = json.loads(l)
        pools[e["group_id"]] = e["rules"]
    FEAT.mkdir(parents=True, exist_ok=True)
    rel = []
    for g in GENS:
        G = pd.concat([pd.read_parquet(f, columns=["task_key", "sample_index", "response_text"])
                       for f in sorted((AWK / "data" / "generations" / g).glob("shard_*.parquet"))])
        assert G.groupby("task_key").size().eq(20).all() and set(G.task_key) == set(T.task_key)
        G = G.merge(T[["task_key", "group_id", "split"]], on="task_key")
        trows, crows = [], []
        for r in G.itertuples():
            text = r.response_text.split(EOT, 1)[0]
            tf = task_features(text)
            base = {"group_id": r.group_id, "split": r.split, "task_key": int(r.task_key), "sample_index": int(r.sample_index)}
            trows.append({**base, **tf})
            for rule in pools[r.group_id]:
                crows.append({**base, "rule_id": rule["rule_id"], "type_id": rule["type_id"],
                              "dir": direction(rule["type_id"], rule["kwargs"]),
                              "N": n_raw(rule["type_id"], rule["kwargs"], text, tf)})
        TF, CF = pd.DataFrame(trows), pd.DataFrame(crows)
        tk = halves(TF, ["group_id", "split", "task_key"], ["L", "F1", "F2", "F3", "words"])
        ck = halves(CF, ["group_id", "split", "task_key", "rule_id", "type_id", "dir"], ["N"])
        tk.to_parquet(FEAT / f"t1_task_{g}.parquet")
        ck.to_parquet(FEAT / f"t1_cell_{g}.parquet")
        # reliability on TRAIN, on within-pool task contrasts (the only variation the endpoint can use)
        tt = tk[tk.split == "train"]
        for f in ("L", "F1", "F2", "F3"):
            a = (tt[f"{f}_a"] - tt.groupby("group_id")[f"{f}_a"].transform("mean")).values
            b = (tt[f"{f}_b"] - tt.groupby("group_id")[f"{f}_b"].transform("mean")).values
            r, s = sb(a, b)
            rel.append({"dataset": "K10", "model": g, "block": f[0], "feature": f, "type_id": "ALL", "split": "train",
                        "n_pools": tt.group_id.nunique(), "n_units": len(tt), "unit": "task",
                        "within_pool_sd": float(np.std((tt[f] - tt.groupby("group_id")[f].transform("mean")))),
                        "constant_share": float(np.mean(np.abs(a - b) < 1e-12) if f == "F1" else 0.0),
                        "split_half_r": r, "spearman_brown": s})
        cc = ck[ck.split == "train"]
        for ty, d in cc.groupby("type_id"):
            if d.N.isna().all():
                rel.append({"dataset": "K10", "model": g, "block": "N", "feature": "N", "type_id": ty, "split": "train",
                            "n_pools": d.group_id.nunique(), "n_units": len(d), "unit": "task x instruction",
                            "within_pool_sd": np.nan, "constant_share": np.nan, "split_half_r": np.nan, "spearman_brown": np.nan})
                continue
            ga, gb, gf = (d[c] - d.groupby("rule_id")[c].transform("mean") for c in ("N_a", "N_b", "N"))
            r, s = sb(ga.values, gb.values)
            const = d.groupby("rule_id").N.transform(lambda x: x.max() - x.min() < 1e-12)
            rel.append({"dataset": "K10", "model": g, "block": "N", "feature": "N", "type_id": ty, "split": "train",
                        "n_pools": d.group_id.nunique(), "n_units": len(d), "unit": "task x instruction",
                        "within_pool_sd": float(gf.std()), "constant_share": float(const.mean()),
                        "split_half_r": r, "spearman_brown": s})
        print(g, "done", flush=True)
    R = pd.DataFrame(rel)
    R["verdict"] = np.where(R.spearman_brown.isna(), "unsupported", np.where(R.spearman_brown >= 0.70, "pass", "fail"))
    OUT.mkdir(exist_ok=True)
    R.to_csv(OUT / "task_feature_reliability.csv", index=False)
    pd.DataFrame(DICT, columns=["type_id", "block", "metric", "exposure", "units", "direction", "zero_handling", "supported", "note"]) \
        .assign(dataset="K10").to_csv(OUT / "task_feature_dictionary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(R.pivot_table(index=["block", "feature", "type_id"], columns="model", values="spearman_brown", dropna=False)[list(GENS)].round(2).to_string())
        print(R.verdict.value_counts().to_dict())


if __name__ == "__main__":
    main()
