"""Calibration pilot (plan "Calibrating easy, medium and hard"), round r: every type at its 3 current levels, alone in
the prompt (k = 1), on all 48 tasks of the 8 calibration seeds, 5 responses per prompt per model.
54 rule instances x 48 tasks = 2,592 prompts; x 5 = 12,960 responses per model.

Steps (nothing here makes paid calls; task writing is `mife.difficulty.tasks --tasks-only`):
  build      prompts (K10 format: task + "Your response should follow the instructions below:" + "- rule"),
             per-model tokenization with the K10 revisions and chat templates (refuses truncation at 4,096),
             per-sample seeds, worklists in K10's schema (worklist_<m>.parquet, tokenized_<m>.parquet), summary.
  generate   Mac fallback: MLX, BF16 weights, K10 decoding (temperature 0.6, top-p 0.9, max 2,048), resumable.
             (Betty route: K10's generate.py reading this round's inputs; see the report.)
  verify     run the checkers (Gemma responses cut at <end_of_turn>, as K10's verify.py).
  analyze    pooled and per-model violation rates per type x level, 90% bootstrap over the 48 tasks, criteria.

Usage: PYTHONPATH=src:.pydeps python -m mife.difficulty.pilot {build,generate,verify,analyze} --round 1 [...]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import catalog as K
from . import checkers as C
from .capability import MODELS
from .sampler import derive_seed

PILOT = K.ROOT / "data" / "difficulty" / "pilot"
TASKS_DIR = K.ROOT / "data" / "difficulty" / "tasks_pilot"
PROMPT_HEADER = "\n\nYour response should follow the instructions below:\n"   # K10 / ManyIFEval format
N_SAMPLES = 5
MAX_MODEL_LEN = 4096
MAX_NEW = 2048
DECODING = {"temperature": 0.6, "top_p": 0.9, "max_new_tokens": MAX_NEW}
EOT = "<end_of_turn>"


def rdir(round_) -> Path:
    """data/difficulty/pilot/round<N> for numbered rounds, data/difficulty/pilot/<name> for named runs."""
    return PILOT / (f"round{round_}" if str(round_).isdigit() else str(round_))


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def rule_instances(round_: int, task_texts: list[str] | None = None) -> list[dict]:
    """One instance per type and level, or per candidate level when the catalog lists 'candidates' (round 4 on).
    Candidate instances get level 'c1'..'cN' (ordered easy -> hard). Keywords never come from the pilot tasks."""
    rng = random.Random(derive_seed("pilot-rules", round_ if not str(round_).isdigit() else int(round_)))
    from .text import words as _w
    banned = {w for t in (task_texts or []) for w in _w(t)}
    out = []
    for t in K.types():
        spec = K.catalog()["types"][t]
        if "candidates" in spec:
            for i, v in enumerate(spec["candidates"]):
                rec = K.rule_record(t, f"c{i + 1}", K.instantiate_value(t, v, rng, "train", set(banned)))
                rec["candidate_index"], rec["candidate_value"] = i, v
                out.append(rec)
        else:
            for lvl in K.LEVELS:
                out.append(K.rule_record(t, lvl, K.instantiate(t, lvl, rng, "train", set(banned))))
    return out


def calibration_seeds(role: str = "calibration") -> list[str]:
    S = pd.read_parquet(K.ROOT / "data" / "difficulty" / "seeds.parquet")
    return sorted(S[S.role == role].seed_id)


def load_tasks(seed_ids: list[str]) -> list[dict]:
    tasks = []
    for sid in seed_ids:
        f = TASKS_DIR / sid / "tasks.json"
        ts = json.loads(f.read_text())
        bad = [t["task_id"] for t in ts if not t["accepted"]]
        if bad:
            raise SystemExit(f"{sid}: tasks not accepted {bad}; replace the seed before building the pilot")
        tasks += ts
    return tasks


def build(round_: int, seed_ids: list[str], purpose: str = "calibration") -> None:
    from transformers import AutoTokenizer
    out = rdir(round_) / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(seed_ids)
    rules = rule_instances(round_, [t["task_text"] for t in tasks])
    rows = []
    for t in tasks:
        for r in rules:
            text = t["task_text"] + PROMPT_HEADER + "- " + r["rule_text"]
            rows.append({"prompt_id": f"pl{round_}-{t['task_id']}-{r['type_id']}-{r['designed_difficulty']}",
                         "task_id": t["task_id"], "seed_id": t["task_id"].split("-")[0], "mechanism": t["mechanism"],
                         "task_level": t["level"], "type_id": r["type_id"], "level": r["designed_difficulty"],
                         "kwargs_json": json.dumps(r["kwargs"], sort_keys=True), "rule_text": r["rule_text"],
                         "rule_instance_id": r["rule_instance_id"], "candidate_index": r.get("candidate_index"),
                         "prompt_text": text, "prompt_sha256": sha(text)})
    P = pd.DataFrame(rows)
    P.to_parquet(out / "prompts.parquet")
    summ = {"version": f"difficulty-pilot-r{round_}-v0", "run_name": f"difficulty_pilot_r{round_}",
            "max_model_len": MAX_MODEL_LEN, "n_chunks": 1, "prompts_sha256": hashlib.sha256(
                (out / "prompts.parquet").read_bytes()).hexdigest(),
            "round": round_, "purpose": purpose, "seeds": seed_ids, "n_prompts": len(P), "n_tasks": len(tasks),
            "n_rules": len(rules),
            "catalog_sha256": K.catalog_sha256(), "catalog_file": K.RULES_FILE.name,
            "catalog_version": K.catalog()["version"], "checker_version": C.CHECKER_VERSION, "decoding": DECODING,
            "n_samples": N_SAMPLES, "models": {}}
    for key, (hf, rev) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(hf, revision=rev)
        ids = []
        for p in P.prompt_text:   # same rendering as K10 build.encode_with
            rendered = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            assert rendered.count(p) == 1
            ids.append(list(tok(rendered, add_special_tokens=False)["input_ids"]))
        n = [len(x) for x in ids]
        if max(n) + MAX_NEW > MAX_MODEL_LEN:
            raise SystemExit(f"{key}: prompt of {max(n)} tokens + {MAX_NEW} new exceeds {MAX_MODEL_LEN}")
        T = pd.DataFrame({"prompt_id": P.prompt_id, "input_ids": ids, "n_input_tokens": n,
                          "rendered_sha256": [sha(json.dumps(x)) for x in ids]})
        T.to_parquet(out / f"tokenized_{key}.parquet")
        W = pd.DataFrame([{"prompt_id": p, "sample_index": s, "seed": derive_seed("pilot", round_, key, p, s) % (1 << 31),
                           "chunk": 0} for p in P.prompt_id for s in range(N_SAMPLES)])
        W.to_parquet(out / f"worklist_{key}.parquet")
        extra = []
        if key.startswith("gemma"):   # Nicky 2026-11-27: stop Gemma at <end_of_turn> in the pilot (K10 did not)
            eot = tok.convert_tokens_to_ids(EOT)
            assert eot == 107, eot
            extra = [int(eot)]
        summ["models"][key] = {"hf_id": hf, "revision": rev, "chat_template_kwargs": {}, "n_samples": N_SAMPLES,
                               "extra_stop_token_ids": extra, "extra_stop_tokens": [EOT] if extra else [],
                               "decoding": {"temperature": 0.6, "top_p": 0.9, "top_k": 0, "min_p": 0.0,
                                            "max_new_tokens": MAX_NEW},   # = K10 models.yaml
                               "n_responses": len(W), "max_input_tokens": max(n),
                               "mean_input_tokens": round(float(np.mean(n)), 1),
                               "worklist_sha256": hashlib.sha256((out / f"worklist_{key}.parquet").read_bytes()).hexdigest(),
                               "tokenized_sha256": hashlib.sha256((out / f"tokenized_{key}.parquet").read_bytes()).hexdigest()}
    (out / "build_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def generate_mlx(round_: int, model_key: str, batch: int, limit: int | None) -> None:
    """Mac fallback. Resumable: one JSONL per model; finished (prompt, sample) pairs are skipped."""
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm import generate as mgen
    from mlx_lm.sample_utils import make_sampler
    inp = rdir(round_) / "inputs"
    W = pd.read_parquet(inp / f"worklist_{model_key}.parquet")
    T = pd.read_parquet(inp / f"tokenized_{model_key}.parquet").set_index("prompt_id")
    out = rdir(round_) / "generations" / f"{model_key}_mlx.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            have.add((r["prompt_id"], r["sample_index"]))
    todo = [r for r in W.itertuples(index=False) if (r.prompt_id, r.sample_index) not in have][:limit]
    hf, rev = MODELS[model_key]
    path = next((Path.home() / ".cache/huggingface/hub" / f"models--{hf.replace('/', '--')}" / "snapshots").glob(rev))
    model, tok = load(str(path))
    summ = json.loads((inp / "build_summary.json").read_text())["models"][model_key]
    if summ.get("extra_stop_tokens"):   # e.g. Gemma <end_of_turn>: same stop rule as the Betty runs
        for t in summ["extra_stop_tokens"]:
            tok.add_eos_token(t)
    t0, n_tok = time.time(), 0
    with out.open("a") as fh:
        for b in range(0, len(todo), batch):
            chunk = todo[b:b + batch]
            sampler = make_sampler(temp=DECODING["temperature"], top_p=DECODING["top_p"])
            prompts = [[int(x) for x in T.loc[r.prompt_id, "input_ids"]] for r in chunk]
            if model_key.startswith("gemma"):
                # mlx-lm 0.32 batch_generate fails on Gemma 2 attention (broadcast error): one at a time, own seed
                texts = []
                for r, ids in zip(chunk, prompts):
                    mx.random.seed(int(r.seed))
                    texts.append(mgen(model, tok, ids, max_tokens=MAX_NEW, sampler=sampler))
            else:
                mx.random.seed(int(chunk[0].seed))   # one RNG stream per batch; per-sample seeds are recorded
                texts = batch_generate(model, tok, prompts, max_tokens=MAX_NEW, sampler=sampler).texts
            for r, text in zip(chunk, texts):
                n_out = len(tok.encode(text, add_special_tokens=False)) if hasattr(tok, "encode") else 0
                n_tok += n_out
                fh.write(json.dumps({"prompt_id": r.prompt_id, "sample_index": int(r.sample_index), "seed": int(r.seed),
                                     "model_key": model_key, "backend": "mlx", "n_output_tokens": n_out,
                                     "response_text": text}) + "\n")
            fh.flush()
            el = time.time() - t0
            print(f"{model_key} {b + len(chunk)}/{len(todo)} {el:.0f}s {(b + len(chunk)) / el:.2f} resp/s "
                  f"{n_tok / el:.0f} tok/s", flush=True)


def verify(round_: int) -> pd.DataFrame:
    base = rdir(round_)
    P = pd.read_parquet(base / "inputs" / "prompts.parquet").set_index("prompt_id")
    rows = []

    def records():
        for f in sorted((base / "generations").glob("*.jsonl")):          # Mac MLX fallback
            for line in f.read_text().splitlines():
                yield json.loads(line)
        for f in sorted((base / "betty" / "generations").glob("*/shard_*.parquet")):   # Betty vLLM (K10 schema)
            for g in pd.read_parquet(f, columns=["prompt_id", "model_key", "sample_index", "response_text",
                                                 "finish_reason"]).to_dict("records"):
                yield g

    for g in records():
        if g["prompt_id"] in P.index:
            p = P.loc[g["prompt_id"]]
            text = g["response_text"].split(EOT, 1)[0]
            r = C.check(p.type_id, text, json.loads(p.kwargs_json))
            rows.append({"prompt_id": g["prompt_id"], "model_key": g["model_key"], "sample_index": g["sample_index"],
                         "task_id": p.task_id, "type_id": p.type_id, "level": p.level, "passed": r.passed,
                         "detail": r.detail, "eot_cut": EOT in g["response_text"]})
    V = pd.DataFrame(rows)
    V.to_parquet(base / "verification.parquet")
    return V


def analyze(round_: int, n_boot: int = 2000) -> pd.DataFrame:
    """Criteria frozen in the plan: order E<M<H pooled and in >= 2 of 3 models; each adjacent gap >= 10 pp with its
    90% bootstrap interval (over the 48 tasks) excluding 0; easy >= 3% violations, hard <= 90%."""
    base = rdir(round_)
    V = pd.read_parquet(base / "verification.parquet")
    V["viol"] = ~V.passed
    rng = np.random.default_rng(derive_seed("pilot-boot", round_) % (1 << 32))
    out = []
    for t, g in V.groupby("type_id"):
        tasks = sorted(g.task_id.unique())
        per = g.groupby(["task_id", "level"]).viol.mean().unstack()   # pooled over models and samples
        rate = {lvl: float(g[g.level == lvl].viol.mean()) for lvl in K.LEVELS}
        by_model = {m: {lvl: float(gm[gm.level == lvl].viol.mean()) for lvl in K.LEVELS} for m, gm in g.groupby("model_key")}
        boots = []
        for _ in range(n_boot):
            s = per.loc[rng.choice(tasks, len(tasks))].mean()
            boots.append((s["medium"] - s["easy"], s["hard"] - s["medium"]))
        b = np.array(boots)
        lo, hi = np.percentile(b, 5, axis=0), np.percentile(b, 95, axis=0)
        gap = (rate["medium"] - rate["easy"], rate["hard"] - rate["medium"])
        order_models = sum(v["easy"] < v["medium"] < v["hard"] for v in by_model.values())
        crit = {"crit_order_pooled": rate["easy"] < rate["medium"] < rate["hard"], "crit_order_models": order_models >= 2,
                "crit_gap_em": gap[0] >= 0.10 and lo[0] > 0, "crit_gap_mh": gap[1] >= 0.10 and lo[1] > 0,
                "crit_easy_floor": rate["easy"] >= 0.03, "crit_hard_ceiling": rate["hard"] <= 0.90}
        out.append({"type_id": t, **{f"viol_{k}": round(v, 4) for k, v in rate.items()},
                    "gap_em": round(gap[0], 4), "gap_em_ci90": [round(lo[0], 4), round(hi[0], 4)],
                    "gap_mh": round(gap[1], 4), "gap_mh_ci90": [round(lo[1], 4), round(hi[1], 4)],
                    "models_ordered": order_models, "by_model": by_model, **crit, "passes": all(crit.values())})
    A = pd.DataFrame(out)
    A.to_json(base / "calibration_table.json", orient="records", indent=1)
    return A


def _triple_stats(per: pd.DataFrame, g: pd.DataFrame, trip: tuple[str, str, str], rng, n_boot: int) -> dict:
    a, b, c = trip
    rate = {lv: float(g[g.level == lv].viol.mean()) for lv in trip}
    by_model = {m: [float(gm[gm.level == lv].viol.mean()) for lv in trip] for m, gm in g.groupby("model_key")}
    tasks = per.index.values
    boots = np.array([(lambda s: (s[b] - s[a], s[c] - s[b]))(per.loc[rng.choice(tasks, len(tasks))].mean())
                      for _ in range(n_boot)])
    lo = np.percentile(boots, 5, axis=0)
    gap = (rate[b] - rate[a], rate[c] - rate[b])
    ordered = sum(v[0] < v[1] < v[2] for v in by_model.values())
    crit = {"crit_order_pooled": rate[a] < rate[b] < rate[c], "crit_order_models": ordered >= 2,
            "crit_gap_em": gap[0] >= 0.10 and lo[0] > 0, "crit_gap_mh": gap[1] >= 0.10 and lo[1] > 0,
            "crit_easy_floor": rate[a] >= 0.03, "crit_hard_ceiling": rate[c] <= 0.90}
    return {"triple": list(trip), "viol": [rate[a], rate[b], rate[c]], "gaps": list(gap), "gap_lo90": lo.tolist(),
            "models_ordered": ordered, **crit, "eligible": all(crit.values())}


def _band_distance(v: list[float], bands: dict) -> float:
    d = 0.0
    for x, lvl in zip(v, K.LEVELS):
        lo, hi = bands[lvl]
        d += max(lo - x, 0.0, x - hi)
    return d


def select_levels(round_: int, n_boot: int = 1000) -> pd.DataFrame:
    """Apply the selection rule recorded in the rules file (selection_rule) to every type's candidate levels."""
    base = rdir(round_)
    V = pd.read_parquet(base / "verification.parquet")
    V["viol"] = ~V.passed
    rule = K.catalog()["selection_rule"]
    bands, tie = rule["target_bands"], rule["tie_pp"] / 100
    rng = np.random.default_rng(derive_seed("pilot-select", round_) % (1 << 32))
    rows = []
    for t, g in V.groupby("type_id"):
        spec = K.catalog()["types"][t]
        labels = ([f"c{i + 1}" for i in range(len(spec["candidates"]))] if "candidates" in spec else list(K.LEVELS))
        values = spec.get("candidates", [spec["levels"][l] for l in K.LEVELS])
        per = g.groupby(["task_id", "level"]).viol.mean().unstack()
        stats = [_triple_stats(per, g, trip, rng, n_boot) for trip in itertools.combinations(labels, 3)]
        el = [x for x in stats if x["eligible"]]
        if el:
            best_gap = max(min(x["gaps"]) for x in el)
            near = [x for x in el if min(x["gaps"]) >= best_gap - tie]
            pick = min(near, key=lambda x: (_band_distance(x["viol"], bands), -min(x["gaps"])))
        else:
            pick = max(stats, key=lambda x: (sum(v for k, v in x.items() if k.startswith("crit_")), min(x["gaps"])))
        val = dict(zip(labels, values))
        rows.append({"type_id": t, "category": spec["category"], "passes": bool(el), "n_triples": len(stats),
                     "n_eligible": len(el), "chosen": [val[l] for l in pick["triple"]], "chosen_labels": pick["triple"],
                     "viol": [round(v, 4) for v in pick["viol"]], "gaps": [round(v, 4) for v in pick["gaps"]],
                     "models_ordered": pick["models_ordered"],
                     "failed_criteria": [k[5:] for k, v in pick.items() if k.startswith("crit_") and not v],
                     "candidate_viol": {str(val[l]): round(float(g[g.level == l].viol.mean()), 4) for l in labels}})
    S = pd.DataFrame(rows)
    S.to_json(base / "selection.json", orient="records", indent=1)
    return S


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "generate", "verify", "analyze", "select"])
    ap.add_argument("--round", default="1", help="round number, or a run name such as taskstrength_v2")
    ap.add_argument("--seeds", nargs="+", default=None, help="default: the current calibration seeds")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tasks-dir", default=None, help="tasks folder (default data/difficulty/tasks_pilot)")
    ap.add_argument("--role", default="calibration", choices=["calibration", "confirmation", "taskstrength"])
    ap.add_argument("--rules", default=None, help="rules file in configs/difficulty (round 1: rules.yaml)")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.rules:
        K.use_catalog(K.CFG / a.rules)
    global TASKS_DIR
    if a.tasks_dir:
        TASKS_DIR = K.ROOT / a.tasks_dir
    if a.step == "build":
        build(a.round, a.seeds or calibration_seeds(a.role), purpose=a.role)
    elif a.step == "generate":
        generate_mlx(a.round, a.model, a.batch, a.limit)
    elif a.step == "select":
        print(select_levels(a.round).to_string())
    elif a.step == "verify":
        print(verify(a.round).groupby(["model_key", "type_id", "level"]).passed.mean())
    else:
        print(analyze(a.round).to_string())


if __name__ == "__main__":
    main()
