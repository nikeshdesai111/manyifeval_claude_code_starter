"""Local (Mac, MLX) task-judge validation: zero-shot vs few-shot vs few-shot + decomposed audit, against GPT-5.5.

Free: no OpenRouter calls. Inputs are the 88 cached GPT-5.5 task-judge requests of the v2/v2b pilots
(judge_validation.cached_judge_calls). Split by seed: the few-shot examples come only from EXAMPLE_SEEDS, and every
evaluated request belongs to another seed, so nothing leaks. Same gate as judge_validation (agreement >= 0.85 and the
local judge accepts <= 10% of the tasks GPT-5.5 rejects).

Decomposed variant: the judge also lists, per task, every candidate step and distractor with yes/no answers
(needed for the answer? stated outright in the task? uses an earlier step's result?); code counts them and the count
must equal the designed level, replacing the judge's own count.

python -m mife.difficulty.local_judge <model_path> <variant: zero|few|fewdec> <n_calls> <name>
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

from . import judge_validation as JV
from .catalog import ROOT

A_FILE, B_FILE = "tasks_taskstrength_v2_start.txt", "tasks_comparison_v2c_start.txt"
EXAMPLE_SEEDS = ("pc04e", "pc06", "pc08d")
OUT = ROOT / "data" / "difficulty" / "local_judge"
# (index of the call among the example seeds' calls in time order, task id): chosen to cover accepts and the main
# GPT-5.5 rejection reasons
EXAMPLES = [(1, "pc04e-dis-hard"), (5, "pc08d-dis-med"), (7, "pc08d-rea-hard"), (3, "pc06-rea-hard"),
            (2, "pc06-rea-med"), (0, "pc04e-rea-easy")]

FORMAT = """
Return ONLY one JSON object, no prose and no code fences, of this form:
{"seed_id": "...", "core_objective": "...", "tasks": [{"task_id": "...", "mechanism": "distractors|reasoning",
 "level": "easy|medium|hard", "distractors_found": ["..."], "inferences_found": ["..."],
 "checks": {"level_matches_definition": {"pass": true, "reason": "..."}, "count_correct": {...},
  "same_concept_and_answer": {...}, "only_intended_mechanism": {...}, "distractors_do_not_change_answer": {...},
  "steps_dependent_and_not_skippable": {...}, "no_rules_or_formatting": {...}, "answerability_unchanged": {...},
  "facts_shared_across_levels": {...}}, "length_note": "..."%s}]}
Keep every reason under 12 words. Write minified JSON: no indentation, no line breaks."""

DECOMP = """
Decomposed audit (required for every task): before deciding the checks, list in "audit" every candidate reasoning step
and every candidate distractor sentence of the task, each as {"item": "<short quote or step>", "kind": "step" or
"distractor", "needed_for_answer": true/false, "stated_outright_in_task": true/false, "uses_earlier_step_result":
true/false}. A step counts only if it is needed and its result is NOT stated outright in the task. A distractor
counts only if it is NOT needed for the answer. Be literal: a task whose answer still needs a calculation or
comparison has a step, even if it is a distractor version."""


def _calls() -> list[dict]:
    base = ROOT / "data" / "difficulty"
    a, b = (base / A_FILE).read_text().strip(), (base / B_FILE).read_text().strip()
    return sorted(JV.cached_judge_calls(a, b), key=lambda c: c["time"])


def _version(prompt: str) -> str:
    return "task_levels_v2b" if "1/3/5" in prompt else "task_levels_v2"


def _task_texts(prompt: str) -> dict[str, str]:
    sec = prompt.split("The six task versions (three per mechanism):", 1)[1].split("\nEvaluate every version", 1)[0]
    out = {}
    for m in re.finditer(r"\[([^\]]+)\] mechanism=\S+ level=\S+\n(.*?)(?=\n\[|\Z)", sec, re.S):
        out[m.group(1)] = m.group(2).strip()
    return out


def examples_block(calls: list[dict]) -> str:
    ex_calls = [c for c in calls if c["tag"][3:] in EXAMPLE_SEEDS]
    parts = ["Worked examples (other scenarios, judged by a careful expert; study how strict the counts are):"]
    for i, (ci, tid) in enumerate(EXAMPLES, 1):
        c = ex_calls[ci]
        p = c["request"]["messages"][0]["content"]
        v = next(t for t in json.loads(c["result"]["content"])["tasks"] if t["task_id"] == tid)
        acc = JV.judge_accept(v, JV.DESIGN[_version(p)])
        fails = {k: x["reason"] for k, x in v["checks"].items() if not x["pass"]}
        parts.append(f"\nExample {i}: {v['mechanism']} version, designed level {v['level']} "
                     f"(designed count {JV.DESIGN[_version(p)][v['mechanism']][v['level']]})\nTask: {_task_texts(p)[tid]}\n"
                     f"Expert judgement: distractors_found={json.dumps(v['distractors_found'])}; "
                     f"inferences_found={json.dumps(v['inferences_found'])}; failed checks="
                     f"{json.dumps(fails) if fails else 'none'}; decision: {'ACCEPT' if acc else 'REJECT'}")
    return "\n".join(parts) + "\n\nNow judge the real task versions below with the same strictness.\n"


def build_prompt(c: dict, variant: str, ex: str) -> str:
    p = c["request"]["messages"][0]["content"]
    if variant in ("few", "fewdec"):
        p = p.replace("The six task versions (three per mechanism):", ex + "The six task versions (three per mechanism):")
    if variant == "fewdec":
        p += DECOMP
    return p + FORMAT % (', "audit": [...]' if variant == "fewdec" else "")


def parse(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < 0:
        return None
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError:   # salvage: decode each task object on its own (stray brackets between tasks)
        dec, tasks = json.JSONDecoder(), []
        for m in re.finditer(r'\{\s*"task_id"', text):
            try:
                tasks.append(dec.raw_decode(text, m.start())[0])
            except json.JSONDecodeError:
                pass
        return {"tasks": tasks, "salvaged": True} if tasks else None


def decomposed_accept(v: dict, w: dict, design: dict) -> bool:
    mech, lvl = v["mechanism"], v["level"]
    aud = w.get("audit") or []
    steps = [a for a in aud if a.get("kind") == "step" and a.get("needed_for_answer") and not a.get("stated_outright_in_task")]
    dis = [a for a in aud if a.get("kind") == "distractor" and not a.get("needed_for_answer")]
    count, other = (len(dis), len(steps)) if mech == "distractors" else (len(steps), len(dis))
    keep = [k for k in w.get("checks", {}) if k not in ("level_matches_definition", "count_correct")]
    return all(w["checks"][k].get("pass") for k in keep) and count == design[mech][lvl] and other == 0


def run(model_path: str, variant: str, n_calls: int, name: str, score_only: bool = False) -> dict:
    """score_only: score the outputs already saved (interim numbers), without loading the model."""
    calls = _calls()
    ex = examples_block(calls)
    pool = [c for c in calls if c["tag"][3:] not in EXAMPLE_SEEDS]
    sel = random.Random(20261130).sample(pool, min(n_calls, len(pool)))
    if not score_only:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
        model, tok = load(model_path)
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    rows, fails, times = [], 0, []
    for c in sel:
        f = d / f"{c['cache_key']}.json"
        if f.exists():
            rec = json.loads(f.read_text())
        elif score_only:
            continue
        else:
            prompt = build_prompt(c, variant, ex)
            msgs = [{"role": "user", "content": prompt}]
            chat = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            t0 = time.time()
            text = generate(model, tok, chat, max_tokens=16000, sampler=make_sampler(temp=0.0), verbose=False)
            rec = {"tag": c["tag"], "variant": variant, "model": model_path, "seconds": round(time.time() - t0, 1),
                   "prompt_tokens": len(tok.encode(chat)), "completion_tokens": len(tok.encode(text)), "text": text}
            f.write_text(json.dumps(rec))
        times.append(rec["seconds"])
        new = parse(rec["text"])
        if new is None:
            fails += 1
            print("unparseable:", c["tag"], flush=True)
            continue
        p = c["request"]["messages"][0]["content"]
        design = JV.DESIGN[_version(p)]
        nb = {t.get("task_id"): t for t in new.get("tasks", [])}
        for v in json.loads(c["result"]["content"])["tasks"]:
            w = nb.get(v["task_id"])
            if w is None or "checks" not in w:
                continue
            w = {**w, "mechanism": v["mechanism"], "level": v["level"]}   # the designed labels, not the judge's
            try:
                cheap = decomposed_accept(v, w, design) if variant == "fewdec" else JV.judge_accept(w, design)
            except (KeyError, TypeError, AttributeError):
                cheap = False
            rows.append({"task_id": v["task_id"], "gpt": JV.judge_accept(v, design), "cheap": bool(cheap),
                         "checks": {k: (v["checks"][k]["pass"], (w["checks"].get(k) or {}).get("pass")) for k in v["checks"]},
                         "count_gpt": len(v["distractors_found"]) + len(v["inferences_found"]),
                         "count_cheap": len(w.get("distractors_found", [])) + len(w.get("inferences_found", []))})
        print(f"{len(times)}/{len(sel)} {c['tag']} {rec['seconds']}s", flush=True)
    s = JV.summarise({"rows": rows, "n_calls": len(sel), "failures": fails})
    s.update(model=model_path, variant=variant, example_seeds=list(EXAMPLE_SEEDS),
             sec_per_call_mean=round(sum(times) / max(1, len(times)), 1))
    s["n_scored_calls"] = len(times)
    if score_only and "--write" not in sys.argv:
        return s
    (ROOT / "results" / "difficulty" / f"{name}.json").write_text(json.dumps({**s, "rows": rows}, indent=1))
    return s


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], score_only="--score-only" in sys.argv),
                     indent=1))
