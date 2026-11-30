"""Rewrite only the 32 reasoning-hard tasks of the main build (Nicky 2026-11-30 05:54Z: "Rewrite hard reasoning first").

Writer: Claude Haiku 5.5 (configs/difficulty/openrouter_main.yaml). Strict instruction: exactly 5 dependent steps,
each using the previous step's output, no bookkeeping / verification / framing steps, same real facts and answer as
the reasoning-medium version, 240 words +-10%, sentence count within +-1 of the old hard version.
Code checks on the writer's step list (5 steps, steps 2-5 use the previous output, intermediate values 1-4 not stated
in the text), length band, sentence count, keyword screen; up to 2 retries with the failure reasons, else the old hard
task is kept. Then the main build's validity judge (DeepSeek V3.2, gate checks only) on the six tasks with the new
hard version; a failure keeps the old one. Writes data/difficulty/tasks_main_v2hard/<seed>/tasks.json (all other
tasks byte-identical copies) and results/difficulty/rewrite_hard.json. Old tasks are never modified.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from . import openrouter as OR
from . import tasks as TK
from . import text as T
from .catalog import ROOT
from .mainbuild import main_seeds

SRC = ROOT / "data" / "difficulty" / "tasks_main"
DST = ROOT / "data" / "difficulty" / "tasks_main_v2hard"
STEP = TK._obj({"step": TK.STR, "uses_previous_step_output": TK.BOOL, "output_value": TK.STR})
SCHEMA = TK._obj({"task_text": TK.STR, "steps": {"type": "array", "items": STEP}, "answer": TK.STR})

PROMPT = """You are rewriting ONE task version for a dataset. Return JSON only.

Scenario: {scenario}
Correct answer: {answer}

The MEDIUM reasoning version (3 dependent steps) is:
<<<
{medium}
>>>
Its steps: {medium_steps}

Write the HARD reasoning version of the same request:
- Same person, same situation, same real facts, same request and same final answer as the medium version.
- Reaching the answer must take EXACTLY 5 operations in a single chain: step 1 uses only facts stated in the task;
  each of steps 2-5 must use the OUTPUT of the step before it (not just restate it). Make the chain longer by stating
  the facts in a more basic form (for example give a rate and a duration instead of a total, or a unit price and a
  count instead of a cost), never by adding new topics.
- Forbidden steps: bookkeeping ("all six are outflows"), verification ("this matches the balance"), restating a fact,
  or answering an extra framing question. Do not add an extra question to the request.
- Do not state any intermediate result (the outputs of steps 1-4) anywhere in the task text.
- No distractors: every sentence is either a needed fact, the request, or neutral context already in the medium version.
- No rules about the answer's length, format, words, punctuation or style.
- Length: {lo}-{hi} words (target {target}). Sentences: {s_lo}-{s_hi}.
- Do not mention "steps", "reasoning" or difficulty in the task text.
{feedback}
Return {{"task_text": ..., "steps": [{{"step": "from X it follows that Y", "uses_previous_step_output": true/false,
"output_value": "Y in a few words or a number"}}, ... exactly 5 ...], "answer": ...}}."""


def code_checks(d: dict, s_lo: int, s_hi: int) -> list[str]:
    why = []
    st = d["steps"]
    if len(st) != 5:
        why.append(f"{len(st)} steps listed (need exactly 5)")
    if not all(x["uses_previous_step_output"] for x in st[1:]):
        why.append("a step after step 1 does not use the previous step's output")
    txt = d["task_text"]
    for x in st[:-1]:
        for num in re.findall(r"\d[\d,.]*\d|\d", x["output_value"]):
            if re.search(rf"(?<![\d,.]){re.escape(num)}(?![\d,.]*\d)", txt) and len(num) > 1:
                why.append(f"intermediate value {num} is stated in the task")
                break
    n, (t, lo, hi) = len(txt.split()), TK.length_band()
    if not lo <= n <= hi:
        why.append(f"{n} words (need {lo}-{hi})")
    ns = len(T.sentences(txt))
    if not s_lo <= ns <= s_hi:
        why.append(f"{ns} sentences (need {s_lo}-{s_hi})")
    if TK.screen(txt):
        why.append(f"forbidden words {TK.screen(txt)}")
    return why


def rewrite_seed(sid: str) -> dict:
    six = json.loads((SRC / sid / "tasks.json").read_text())
    sc = json.loads((SRC / sid / "scenario.json").read_text())
    med = next(x for x in six if x["mechanism"] == "reasoning" and x["level"] == "medium")
    old = next(x for x in six if x["mechanism"] == "reasoning" and x["level"] == "hard")
    ns_old = len(T.sentences(old["task_text"]))
    t, lo, hi = TK.length_band()
    log, fb, new = [], "", None
    for attempt in range(3):   # first try + 2 retries
        p = PROMPT.format(scenario=sc["scenario"]["scenario"], answer=sc["scenario"]["correct_answer"],
                          medium=med["task_text"], medium_steps=json.dumps(med["inferences"]), lo=lo, hi=hi, target=t,
                          s_lo=ns_old - 1, s_hi=ns_old + 1, feedback=fb)
        try:
            d, meta = TK._call_json(TK.WRITER, p, SCHEMA, "hard_rewrite", f"rh:{sid}", variant=attempt)
        except RuntimeError as e:
            log.append({"attempt": attempt, "error": str(e)[:200]})
            continue
        why = code_checks(d, ns_old - 1, ns_old + 1)
        log.append({"attempt": attempt, "why": why, "cost": meta["cost"]})
        if not why:
            new = d
            break
        fb = "A checker rejected your previous attempt. Fix: " + "; ".join(why)
    res = {"seed_id": sid, "attempts": log, "code_pass": new is not None}
    out = DST / sid
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC / sid / "scenario.json", out / "scenario.json")
    final = [dict(x) for x in six]
    if new:   # validity judge on the six with the new hard version
        cand = dict(old, task_text=new["task_text"], inferences=[x["step"] for x in new["steps"]],
                    n_words=len(new["task_text"].split()), screen_hits=TK.screen(new["task_text"]),
                    rewrite="hard_reasoning_v2 (2026-11-30)", old_task_text=old["task_text"],
                    old_inferences=old["inferences"])
        trial = [cand if x["task_id"] == old["task_id"] else x for x in six]
        v, jm = TK.judge_tasks(sc["seed"], sc["scenario"], trial, variant=700)
        w = next((x for x in v["tasks"] if x["task_id"] == old["task_id"]), None)
        ok, why = (False, ["judge gave no verdict"]) if w is None else TK.accept_task(cand, w, None)
        res.update(judge_pass=ok, judge_why=why, judge_cost=jm.get("cost"))
        if ok:
            cand["judge_verdict"] = w
            final = trial
    res["replaced"] = final != six
    (out / "tasks.json").write_text(json.dumps(final, indent=1, default=str))
    return res


def main(cap: float = 0.6) -> None:
    TK.configure_roles("openrouter_main.yaml")
    TK.configure_task_levels("v2m")
    OR.BUDGET.update(max_usd=cap, since=time.strftime("%Y-%m-%dT%H:%M:%S"))
    seeds = list(main_seeds().seed_id)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(rewrite_seed, seeds))
    summ = {"n": len(res), "code_pass": sum(r["code_pass"] for r in res), "replaced": sum(r["replaced"] for r in res),
            "rows": res}
    (ROOT / "results" / "difficulty" / "rewrite_hard.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))


def compat_recheck(cap: float = 0.2) -> dict:
    """Pool compatibility judge (main-build roles) on the frozen pool of every seed whose hard task changed; a failing
    seed goes back to its old hard task (the pools themselves never change)."""
    TK.configure_roles("openrouter_main.yaml")
    TK.configure_task_levels("v2m")
    OR.BUDGET.update(max_usd=cap, since=time.strftime("%Y-%m-%dT%H:%M:%S"), tag_prefix="p5:")
    pools = {json.loads(l)["seed_id"]: json.loads(l) for l in
             (ROOT / "data" / "difficulty" / "main" / "inputs" / "pools.jsonl").read_text().splitlines() if l.strip()}
    changed = [s for s in main_seeds().seed_id if (DST / s / "tasks.json").read_bytes() != (SRC / s / "tasks.json").read_bytes()]

    def one(sid):
        log = []
        six = json.loads((DST / sid / "tasks.json").read_text())
        v = TK.compat_judge(f"{sid}-h2", pools[sid]["rules"], six, 0, log)
        if not v["accepted"]:
            shutil.copy(SRC / sid / "tasks.json", DST / sid / "tasks.json")
        return {"seed_id": sid, "accepted": v["accepted"], "reason": v["reason"], "reverted": not v["accepted"]}
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, changed))
    out = {"changed": len(changed), "reverted": sum(r["reverted"] for r in res), "rows": res}
    (ROOT / "results" / "difficulty" / "rewrite_hard_compat.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return out


def spot_check(cap: float = 0.7) -> dict:
    """GPT-5.5 strict check (v2b judge, effort low), old vs new hard, on the 5 seeds of the main audit: the old
    verdicts are the audit's (same prompt); the new ones re-send the identical six-task request with the new hard."""
    from . import judge_validation as JV
    TK.configure_task_levels("v2b")   # default roles = GPT-5.5 judges (openrouter.yaml)
    OR.BUDGET.update(max_usd=cap, since=time.strftime("%Y-%m-%dT%H:%M:%S"), tag_prefix="p4:")
    A = json.loads((ROOT / "results" / "difficulty" / "main_tasks_audit_gpt55.json").read_text())
    old = {r["task_id"]: r for r in A["rows"]}
    rows = []
    for sid in A["seeds"]:
        sc = json.loads((DST / sid / "scenario.json").read_text())
        six = json.loads((DST / sid / "tasks.json").read_text())
        h = next(x for x in six if x["mechanism"] == "reasoning" and x["level"] == "hard")
        if "rewrite" not in h:
            rows.append({"seed_id": sid, "old": old[h["task_id"]]["gpt_accept"], "new": None, "note": "not rewritten"})
            continue
        v, _ = TK.judge_tasks(sc["seed"], sc["scenario"], six, variant=900)
        w = next((x for x in v["tasks"] if x["task_id"] == h["task_id"]), None)
        acc = bool(w and JV.judge_accept({**w, "mechanism": "reasoning", "level": "hard"}, JV.DESIGN["task_levels_v2b"]))
        rows.append({"seed_id": sid, "old": old[h["task_id"]]["gpt_accept"], "old_failed": old[h["task_id"]]["failed_checks"],
                     "new": acc, "new_failed": [] if not w else [k for k, c in w["checks"].items() if not c["pass"]],
                     "new_steps_found": None if not w else len(w["inferences_found"])})
    done = [r for r in rows if r["new"] is not None]
    out = {"pairs": len(done), "old_pass": sum(r["old"] for r in done), "new_pass": sum(r["new"] for r in done),
           "accept_rewrite": sum(r["new"] for r in done) > sum(r["old"] for r in done), "rows": rows}
    (ROOT / "results" / "difficulty" / "rewrite_hard_spotcheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "write"
    {"write": lambda: main(0.6), "compat": compat_recheck, "spot": spot_check}[cmd]()
