"""Stage 3: task writer (Prompts 1 and 2) and judges (task judge, pool compatibility judge) via OpenRouter.

Writer: anthropic/claude-sonnet-5.5 (provider anthropic); judge: openai/gpt-5.5 (provider openai). Both use
structured outputs (JSON schema); replies are validated again in code (jsonschema) and retried up to 3 times.
Neither endpoint accepts a temperature parameter (reasoning models; checked on OpenRouter 2026-11-27), so the plan's
writer 0.7 / judge 0 settings cannot be applied; provider defaults are used and recorded.

Per seed: Prompt 1 -> scenario; Prompt 2 x 2 mechanisms -> 6 tasks; keyword screen; task judge (all 6 together);
a failing mechanism is rewritten with the judge's reasons (<= 3 rewrites); then a pool is sampled and checked by the
compatibility judge (an invalid fail - no rules named or no reason - is re-judged; a valid fail redraws the pool).

Usage (test batch only): PYTHONPATH=src:.pydeps python -m mife.difficulty.tasks --seeds pc01 pc02
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import jsonschema
import pandas as pd
import yaml

from . import catalog as K
from . import checkers as C
from . import text as T
from . import openrouter as OR
from . import sampler as S

CFG = K.CFG
PROMPTS = CFG / "prompts"
SEEDS_CFG = yaml.safe_load((CFG / "seeds.yaml").read_text())
OUT = K.ROOT / "data" / "difficulty" / "tasks_test_batch"
_OR = yaml.safe_load((CFG / "openrouter.yaml").read_text())
WRITER = {"model": _OR["writer"]["model"], "provider": _OR["writer"]["provider"]}
JUDGE = {"model": _OR["task_judge"]["model"], "provider": _OR["task_judge"]["provider"],
         "reasoning": {"effort": _OR["task_judge"]["reasoning_effort"]}}
COMPAT_JUDGE = {"model": _OR["compat_judge"]["model"], "provider": _OR["compat_judge"]["provider"],
                "reasoning": {"effort": _OR["compat_judge"]["reasoning_effort"]}}
MAX_REWRITES = 3
MAX_JUDGE_RETRIES = 3
LEVELS = ("easy", "medium", "hard")
DESIGN = {"distractors": {"easy": 0, "medium": 2, "hard": 4}, "reasoning": {"easy": 1, "medium": 2, "hard": 3}}
MECH_SHORT = {"distractors": "dis", "reasoning": "rea"}
LEVEL_SHORT = {"easy": "easy", "medium": "med", "hard": "hard"}

# Keyword screen (plan "Keeping tasks free of rules"): any hit rejects the task.
SCREEN_RE = re.compile(r"\b(words?|sentences?|paragraphs?|bullets?|lists?|headings?|bold|format(?:ted|ting)?|tone|"
                       r"emojis?|hashtags?|quotes?|quotation|p\.s\.|begin|end with|include the word|at least|at most|"
                       r"no more than|in \w+ (?:points|steps|lines)|keep it (?:short|brief|under)|summary)\b", re.I)


def screen(task_text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in SCREEN_RE.finditer(task_text)})


# ------------------------------------------------------------------------------------------- schemas

def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STR, BOOL = {"type": "string"}, {"type": "boolean"}
STRS = {"type": "array", "items": STR}
SCENARIO_SCHEMA = _obj({"scenario_id": STR, "domain": STR, "subtopic": STR, "task_family": STR,
                        "scenario_description": STR, "core_task_objective": STR, "potential_source_facts": STRS,
                        "correct_answer": STR, "supports_both_mechanisms": BOOL, "source_reference": STR})
VARIANT = _obj({"task_id": STR, "task_text": STR, "designed_difficulty": {"type": "string", "enum": list(LEVELS)},
                "relevant_facts": STRS, "irrelevant_facts": STRS, "required_reasoning_steps": {"type": "integer"},
                "reasoning_dependencies": STRS, "expected_answer_or_content": STR, "task_completion_rubric": STR,
                "difficulty_justification": STR})
VARIANTS_SCHEMA = _obj({"scenario_id": STR, "domain": STR, "task_family": STR, "core_objective": STR,
                        "evolution_mechanism": {"type": "string", "enum": ["distractors", "reasoning"]},
                        "easy": VARIANT, "medium": VARIANT, "hard": VARIANT, "change_easy_to_medium": STR,
                        "change_medium_to_hard": STR, "unsuitable_for_mechanism": BOOL, "unsuitable_reason": STR})
CHECK = _obj({"pass": BOOL, "reason": STR})
CHECK_NAMES = ["level_matches_definition", "count_correct", "same_concept_and_answer", "only_intended_mechanism",
               "distractors_do_not_change_answer", "steps_dependent_and_not_skippable", "no_rules_or_formatting"]
def _judge_schema(check_names: list[str]) -> dict:
    return _obj({"seed_id": STR, "core_objective": STR, "tasks": {"type": "array", "items": _obj({
        "task_id": STR, "mechanism": {"type": "string", "enum": list(DESIGN)}, "level": {"type": "string", "enum": list(LEVELS)},
        "distractors_found": STRS, "inferences_found": STRS, "checks": _obj({c: CHECK for c in check_names}),
        "length_note": STR})}})


TASK_JUDGE_SCHEMA = _judge_schema(CHECK_NAMES)
# task-level definitions: v1 = the original (module defaults); v2 = configs/difficulty/task_levels_v2.yaml
TASK_LEVELS = {"version": "task_levels_v1", "prompts": {"writer": "p2_variants.md", "mechanisms": "mechanisms.yaml",
               "judge": "p4_task_judge.md"}, "length": None, "distractor_same_sentence_count": False,
               "hard_contains_medium_distractors": True}


def configure_roles(name: str) -> None:
    """Swap WRITER / JUDGE / COMPAT_JUDGE for those in configs/difficulty/<name> (same keys as openrouter.yaml)."""
    global _OR
    cfg = yaml.safe_load((CFG / name).read_text())
    _OR = cfg
    WRITER.clear(); WRITER.update({"model": cfg["writer"]["model"], "provider": cfg["writer"].get("provider")})
    if cfg["writer"].get("reasoning"):
        WRITER["reasoning"] = cfg["writer"]["reasoning"]
    for role, d in (("task_judge", JUDGE), ("compat_judge", COMPAT_JUDGE)):
        d.clear(); d.update({"model": cfg[role]["model"], "provider": cfg[role].get("provider")})
        if cfg[role].get("reasoning_effort"):
            d["reasoning"] = {"effort": cfg[role]["reasoning_effort"]}


def configure_task_levels(version: str) -> None:
    """Switch the writer/judge prompts, designed counts and code checks to another task-level definition."""
    global DESIGN, CHECK_NAMES, TASK_JUDGE_SCHEMA, TASK_LEVELS
    if version in ("v1", "task_levels_v1"):
        return
    cfg = yaml.safe_load((CFG / f"task_levels_{version.removeprefix('task_levels_')}.yaml").read_text())
    TASK_LEVELS = cfg
    DESIGN = {m: dict(v) for m, v in cfg["design"].items()}
    if cfg.get("writer"):   # v2 writer limits (max_tokens, reasoning budget); v1 requests stay byte-identical
        WRITER.update(cfg["writer"])
    if cfg.get("replacement_log"):   # v2 replacements go to their own log and seeds file, never the v1 ones
        from . import seeds as SD
        SD.use_replacement_log(CFG / cfg["replacement_log"], K.ROOT / cfg["seeds_file"])
    CHECK_NAMES = CHECK_NAMES + [c for c in cfg.get("extra_judge_checks", []) if c not in CHECK_NAMES]
    TASK_JUDGE_SCHEMA = _judge_schema(CHECK_NAMES)


def length_band() -> tuple[int, int, int] | None:
    L = TASK_LEVELS.get("length")
    if not L:
        return None
    t = int(L["target_words"])
    return t, int(round(t * (1 - L["band"]))), int(round(t * (1 + L["band"])))
VERDICT = _obj({"pass": BOOL, "conflicting_rules": STRS, "reason": STR})
COMPAT_SCHEMA = _obj({"pool_id": STR, "rules_jointly_satisfiable": VERDICT, "tasks": {"type": "array", "items": _obj({
    "task_id": STR, "reasonably_possible": VERDICT})}})


def _call_json(role: dict, prompt: str, schema: dict, name: str, tag: str, variant: int = 0) -> tuple[dict, dict]:
    """One structured call, validated; parse/validation failures are retried with a new variant."""
    errors = []
    for k in range(MAX_JUDGE_RETRIES):
        r = OR.chat(role["model"], [{"role": "user", "content": prompt}], provider=role.get("provider"),
                    response_format=OR.json_schema_format(name, schema), reasoning=role.get("reasoning"),
                    max_tokens=role.get("max_tokens", 16000), variant=variant * 10 + k, tag=tag)
        try:
            d = json.loads(r["content"])
            jsonschema.validate(d, schema)
            return d, {"cache_key": r["cache_key"], "cost": r["cost"], "cached": r["cached"], "usage": r["usage"],
                       "provider": r["provider"], "model": r["model"], "parse_retries": k, "errors": errors}
        except (json.JSONDecodeError, jsonschema.ValidationError) as e:
            errors.append(f"{type(e).__name__}: {str(e)[:200]}")
    raise RuntimeError(f"{tag}: no valid JSON after {MAX_JUDGE_RETRIES} tries: {errors}")


# ------------------------------------------------------------------------------------------- writer

def write_scenario(seed: dict) -> tuple[dict, dict]:
    d, t = seed["domain"], seed["task_type"]
    prompt = (PROMPTS / "p1_scenario.md").read_text().format(
        seed_id="{seed_id}", domain=d, domain_desc=SEEDS_CFG["domains"][d], task_type=t, task_type_desc=SEEDS_CFG["task_types"][t],
        cell_example=SEEDS_CFG["cell_examples"][d][t], raw_request=seed["text"])
    prompt = prompt.replace("{seed_id}", seed["seed_id"])
    d, meta = _call_json(WRITER, prompt, SCENARIO_SCHEMA, "seed_scenario", f"p1:{seed['seed_id']}")
    d["scenario"], d["core_objective"] = d["scenario_description"], d["core_task_objective"]
    return d, meta


def write_variants(seed: dict, scen: dict, mechanism: str, attempt: int, feedback: str) -> tuple[list[dict], dict]:
    mech = yaml.safe_load((PROMPTS / TASK_LEVELS["prompts"]["mechanisms"]).read_text())
    ck = TASK_LEVELS.get("comparison_reasoning_key")
    if ck and mechanism == "reasoning" and seed.get("task_type") == "comparison":
        mech = dict(mech, reasoning=mech[ck])   # v2c: sequential elimination for comparison seeds
    fb = f"\nA reviewer rejected your previous versions. Fix these problems:\n{feedback}\n" if feedback else ""
    band = length_band()
    extra = {"target_words": band[0], "target_lo": band[1], "target_hi": band[2]} if band else {}
    prompt = (PROMPTS / TASK_LEVELS["prompts"]["writer"]).read_text().format(**extra,
        seed_id=seed["seed_id"], domain=seed["domain"], task_type=seed["task_type"], scenario=scen["scenario"],
        core_objective=scen["core_objective"], correct_answer=scen["correct_answer"], mechanism=mechanism,
        mechanism_definition=mech[mechanism], feedback=fb)
    d, meta = _call_json(WRITER, prompt, VARIANTS_SCHEMA, "task_variants", f"p2:{seed['seed_id']}:{mechanism}",
                         variant=attempt)
    tasks = []
    for lvl in LEVELS:
        x = dict(d[lvl])
        x["writer_task_id"] = x.pop("task_id")
        x["level"] = lvl
        x["distractors"] = x["irrelevant_facts"] if mechanism == "distractors" else []
        x["inferences"] = x["reasoning_dependencies"] if mechanism == "reasoning" else []
        x["change_easy_to_medium"], x["change_medium_to_hard"] = d["change_easy_to_medium"], d["change_medium_to_hard"]
        x["unsuitable_for_mechanism"], x["unsuitable_reason"] = d["unsuitable_for_mechanism"], d["unsuitable_reason"]
        tasks.append(x)
    for x in tasks:
        x["task_id"] = f"{seed['seed_id']}-{MECH_SHORT[mechanism]}-{LEVEL_SHORT[x['level']]}"
        x["mechanism"] = mechanism
        x["writer_attempt"] = attempt
        x["screen_hits"] = screen(x["task_text"])
        x["n_words"] = len(x["task_text"].split())
        x["task_levels"] = TASK_LEVELS["version"]
        x["target_words"] = length_band()[0] if length_band() else None
    return tasks, meta


def rewrite_feedback(prev: list[dict], todo: list[str], res: dict) -> str:
    keep = [x for x in prev if x["level"] not in todo]
    lines = [f"Rewrite only the {', '.join(todo)} version(s). Return all three versions, but copy the "
             f"{', '.join(x['level'] for x in keep) or 'other'} version(s) below word for word, unchanged."
             if keep else f"Rewrite all three versions."]
    for x in prev:
        if x["level"] in todo and x["task_id"] in res:
            lines.append(f"- {x['level']} was rejected: " + "; ".join(res[x["task_id"]]["why"]))
    for x in keep:
        lines.append(f"- keep {x['level']} exactly:\n{x['task_text']}")
    if "hard" in todo and prev[0]["mechanism"] == "distractors" and TASK_LEVELS["hard_contains_medium_distractors"]:
        med = next(x for x in prev if x["level"] == "medium")
        if "medium" not in todo:
            lines.append("- the hard version must contain the medium version's 2 distractors word for word: "
                         + " | ".join(med["distractors"]))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------- judges

def judge_tasks(seed: dict, scen: dict, tasks: list[dict], variant: int) -> tuple[dict, dict]:
    mech = yaml.safe_load((PROMPTS / TASK_LEVELS["prompts"]["mechanisms"]).read_text())
    ck = TASK_LEVELS.get("comparison_reasoning_key")
    if ck and seed.get("task_type") == "comparison":
        mech = dict(mech, reasoning=mech[ck])
    mech.pop(ck, None) if ck else None
    tt = "\n\n".join(f"[{x['task_id']}] mechanism={x['mechanism']} level={x['level']}\n{x['task_text']}" for x in tasks)
    prompt = (PROMPTS / TASK_LEVELS["prompts"]["judge"]).read_text().format(
        seed_id=seed["seed_id"], domain=seed["domain"], task_type=seed["task_type"],
        core_objective=scen["core_objective"], correct_answer=scen["correct_answer"],
        mechanisms="\n".join(mech.values()), tasks=tt)
    return _call_json(JUDGE, prompt, TASK_JUDGE_SCHEMA, "task_judge", f"p4:{seed['seed_id']}", variant=variant)


def accept_task(task: dict, v: dict, medium_distractors: list[str] | None) -> tuple[bool, list[str]]:
    """Code acceptance (plan "Validating easy, medium and hard")."""
    why = []
    gate = TASK_LEVELS.get("gate_checks")   # main build (task_levels_v2m): only the validity checks gate
    for c in (gate or CHECK_NAMES):
        if not v["checks"][c]["pass"]:
            why.append(f"{c}: {v['checks'][c]['reason']}")
    want = DESIGN[task["mechanism"]][task["level"]]
    if gate:   # structural counts come from the writer's own labelled lists, checked by code
        n = len(task["distractors"]) if task["mechanism"] == "distractors" else len(task["inferences"])
        if n != want:
            why.append(f"writer listed {n} {'distractors' if task['mechanism'] == 'distractors' else 'steps'} (designed {want})")
    else:
        mine, other = (("distractors_found", "inferences_found") if task["mechanism"] == "distractors"
                       else ("inferences_found", "distractors_found"))
        if len(v[mine]) != want:
            why.append(f"judge found {len(v[mine])} {mine.split('_')[0]} (designed {want})")
        if v[other]:
            why.append(f"judge found {len(v[other])} {other.split('_')[0]} (must be 0)")
    band = length_band()
    if band and not band[1] <= task["n_words"] <= band[2]:
        why.append(f"length {task['n_words']} words outside {band[1]}-{band[2]} (target {band[0]})")
    if (task["mechanism"] == "distractors" and task["level"] == "hard" and medium_distractors is not None
            and TASK_LEVELS["hard_contains_medium_distractors"]):
        missing = [m for m in medium_distractors if m.strip() not in task["task_text"]]
        if missing:
            why.append(f"hard version is missing medium distractors: {missing}")
    if task["screen_hits"]:
        why.append(f"keyword screen: {task['screen_hits']}")
    return not why, why


def cross_level_checks(tasks: dict) -> dict[str, list[str]]:
    """v2: all three distractor versions must have the same number of sentences (failures go to medium/hard)."""
    if not TASK_LEVELS.get("distractor_same_sentence_count"):
        return {}
    d = {x["level"]: x for x in tasks["distractors"]}
    n = {lvl: len(T.sentences(x["task_text"])) for lvl, x in d.items()}
    return {d[lvl]["task_id"]: [f"{n[lvl]} sentences, easy has {n['easy']} (must be equal)"]
            for lvl in ("medium", "hard") if n[lvl] != n["easy"]}


def compat_prompt(pool_id: str, rules: list[dict], tasks: list[dict]) -> str:
    """Prompt 5 with the pinned definitions and, per rule, the instruction text plus the checker's exact test."""
    rr = "\n".join(f"R{i + 1}: {r['rule_text']}\n    Checked as: {C.spec(r['type_id'], r['kwargs'])}"
                    for i, r in enumerate(rules))
    tt = "\n\n".join(f"[{x['task_id']}]\n{x['task_text']}" for x in tasks)
    return (PROMPTS / "p5_compat_judge.md").read_text().format(
        definitions=T.DEFINITIONS, pool_id=pool_id, rules=rr, tasks=tt)


def compat_judge(pool_id: str, rules: list[dict], tasks: list[dict], attempt: int, log: list) -> dict:
    rid = {f"R{i + 1}": r for i, r in enumerate(rules)}
    prompt = compat_prompt(pool_id, rules, tasks)
    for k in range(MAX_JUDGE_RETRIES):
        d, meta = _call_json(COMPAT_JUDGE, prompt, COMPAT_SCHEMA, "pool_compat", f"p5:{pool_id}:a{attempt}",
                             variant=attempt * 10 + k)
        verdicts = [d["rules_jointly_satisfiable"]] + [t["reasonably_possible"] for t in d["tasks"]]
        ids_ok = {t["task_id"] for t in d["tasks"]} == {x["task_id"] for x in tasks}
        invalid = [v for v in verdicts if not v["pass"] and (not v["conflicting_rules"] or not v["reason"].strip()
                                                              or not set(v["conflicting_rules"]) <= set(rid))]
        log.append({"pool_id": pool_id, "attempt": attempt, "judge_try": k, "verdict": d, "meta": meta,
                    "rules": [{"id": i, "type_id": r["type_id"], "level": r["designed_difficulty"],
                               "rule_text": r["rule_text"]} for i, r in rid.items()],
                    "invalid_fails": len(invalid), "task_ids_ok": ids_ok})
        if invalid or not ids_ok:
            continue
        fails = [v for v in verdicts if not v["pass"]]
        named = sorted({rid[x]["type_id"] for v in fails for x in v["conflicting_rules"]})
        return {"accepted": not fails, "reason": "; ".join(v["reason"] for v in fails) or "all pass",
                "conflicting_rules": named, "verdict": d}
    return {"accepted": False, "reason": "judge gave no valid verdict (unnamed rules or no reason)",
            "conflicting_rules": [], "invalid": True}


# ------------------------------------------------------------------------------------------- per seed

def run_seed(seed: dict, split: str, sampler_seed: int, tasks_only: bool = False,
             reuse_dir: Path | None = None, reopen: list[tuple[str, str]] | None = None) -> dict:
    """reuse_dir: an earlier run's folder for this seed; its scenario and accepted tasks are kept, and only the
    (mechanism, level) pairs in `reopen` are rewritten (e.g. hard reasoning after a definition change)."""
    out = OUT / seed["seed_id"]
    out.mkdir(parents=True, exist_ok=True)
    tasks = {m: None for m in DESIGN}
    history = []
    ok_lvls = {m: set() for m in DESIGN}      # accepted variants stay fixed (sticky) in later rounds
    res: dict = {}
    if reuse_dir is not None:
        prev = json.loads((reuse_dir / seed["seed_id"] / "scenario.json").read_text())
        scen, m1 = prev["scenario"], {**prev["meta"], "reused_from": str(reuse_dir)}
        old = json.loads((reuse_dir / seed["seed_id"] / "tasks.json").read_text())
        for m in DESIGN:
            tasks[m] = [x for x in old if x["mechanism"] == m]
            tasks[m] = sorted(tasks[m], key=lambda x: LEVELS.index(x["level"]))
            for x in tasks[m]:
                if x["accepted"] and (m, x["level"]) not in set(reopen or []):
                    ok_lvls[m].add(x["level"])
                    res[x["task_id"]] = {"accepted": True, "why": [], "verdict": x["judge_verdict"],
                                         "round": f"reused from {reuse_dir.name}"}
        history.append({"reused_from": str(reuse_dir), "reopened": reopen, "kept": {m: sorted(v) for m, v in ok_lvls.items()}})
    else:
        scen, m1 = write_scenario(seed)
    (out / "scenario.json").write_text(json.dumps({"seed": seed, "scenario": scen, "meta": m1}, indent=1, default=str))
    for rnd in range(MAX_REWRITES + 1):
        for m in DESIGN:
            todo = [lvl for lvl in LEVELS if lvl not in ok_lvls[m]]
            if not todo:
                continue
            if tasks[m] is None:
                tasks[m], meta = write_variants(seed, scen, m, rnd, "")
            else:
                fb = rewrite_feedback(tasks[m], todo, res)
                if reuse_dir is not None and rnd == 0:
                    fb += (f"\n- The definition of the {', '.join(todo)} level(s) changed: follow the mechanism "
                           f"definition above exactly (counts as stated there).")
                new, meta = write_variants(seed, scen, m, rnd, fb)
                tasks[m] = [x if x["level"] in ok_lvls[m] else next(y for y in new if y["level"] == x["level"])
                            for x in tasks[m]]
            history.append({"round": rnd, "mechanism": m, "rewritten_levels": todo, "writer_meta": meta,
                            "tasks": tasks[m]})
        six = tasks["distractors"] + tasks["reasoning"]
        verdict, jm = judge_tasks(seed, scen, six, variant=rnd)
        by_id = {v["task_id"]: v for v in verdict["tasks"]}
        med = next(x for x in tasks["distractors"] if x["level"] == "medium")["distractors"]
        cross = cross_level_checks(tasks)
        new_res = {}
        for x in six:
            v = by_id.get(x["task_id"])
            ok, why = (False, ["judge returned no verdict for this task"]) if v is None else accept_task(x, v, med)
            if cross.get(x["task_id"]):
                ok, why = False, why + cross[x["task_id"]]
            if x["level"] in ok_lvls[x["mechanism"]]:   # kept from an earlier round: acceptance is not re-decided
                new_res[x["task_id"]] = {**res[x["task_id"]], "rejudged": {"accepted": ok, "why": why, "verdict": v}}
            else:
                new_res[x["task_id"]] = {"accepted": ok, "why": why, "verdict": v, "round": rnd}
        res = new_res
        history.append({"round": rnd, "judge": verdict, "judge_meta": jm, "acceptance": res})
        for x in six:
            if res[x["task_id"]]["accepted"]:
                ok_lvls[x["mechanism"]].add(x["level"])
        # a rewritten medium distractor version changes the distractors the hard version must keep
        if "medium" not in ok_lvls["distractors"] and TASK_LEVELS["hard_contains_medium_distractors"]:
            ok_lvls["distractors"].discard("hard")
        if "easy" not in ok_lvls["distractors"] and TASK_LEVELS.get("distractor_same_sentence_count"):
            ok_lvls["distractors"] -= {"medium", "hard"}   # a rewritten easy version can change the sentence count
        accepted = {m: len(ok_lvls[m]) == 3 for m in DESIGN}
        if all(accepted.values()):
            break
    (out / "tasks_history.json").write_text(json.dumps(history, indent=1, default=str))
    six = tasks["distractors"] + tasks["reasoning"]
    final = [{**x, "accepted": res[x["task_id"]]["accepted"], "acceptance_reasons": res[x["task_id"]]["why"],
              "judge_verdict": res[x["task_id"]]["verdict"]} for x in six]
    (out / "tasks.json").write_text(json.dumps(final, indent=1))
    seed_ok = all(accepted.values())
    if tasks_only:   # calibration pilot: k = 1 prompts need no pool
        return {"seed_id": seed["seed_id"], "domain": seed["domain"], "task_type": seed["task_type"],
                "seed_accepted": seed_ok, "rounds": rnd + 1, "accepted_tasks": sum(x["accepted"] for x in final)}
    # pool + compatibility judge (only for a seed whose 6 tasks were accepted; else use the last tasks to test it)
    compat_log: list = []
    sampler = S.PoolSampler(sampler_seed)
    pool = sampler.sample_pool(seed["seed_id"], split,
                               judge=lambda rules, a: compat_judge(seed["seed_id"], rules, six, a, compat_log),
                               task_texts=[x["task_text"] for x in six])
    (out / "pool.json").write_text(json.dumps(pool, indent=1, default=str))
    (out / "compat_log.json").write_text(json.dumps({"judge_calls": compat_log, "sampler_log": sampler.log},
                                                    indent=1, default=str))
    return {"seed_id": seed["seed_id"], "domain": seed["domain"], "task_type": seed["task_type"],
            "seed_accepted": seed_ok, "rounds": rnd + 1, "accepted_tasks": sum(x["accepted"] for x in final),
            "pool_attempts": pool["attempts"], "pool_mix": pool["level_mix"],
            "pool_rejections": [e for e in sampler.log if e["event"] == "pool_rejected"]}


def rejudge_compat(run_dir: Path, seed_id: str, out_name: str = "compat_rejudge.json") -> list[dict]:
    """Re-run only the compatibility judge (current prompt and effort) on every pool the earlier run judged."""
    d = run_dir / seed_id
    tasks = json.loads((d / "tasks.json").read_text())
    old = json.loads((d / "compat_log.json").read_text())["judge_calls"]
    pools = json.loads((d / "pool.json").read_text())["rules"]
    by_text = {r["rule_text"]: r for r in pools}
    results = []
    for call in old:
        # rebuild full rule records for the rejected pool (same types/levels/params as logged)
        rules = []
        for x in call["rules"]:
            if x["rule_text"] in by_text:
                rules.append(by_text[x["rule_text"]])
            else:
                rules.append(_record_from_text(x))
        log: list = []
        v = compat_judge(f"{seed_id}-rejudge-a{call['attempt']}", rules, tasks, call["attempt"], log)
        results.append({"attempt": call["attempt"], "old_accepted": all(
            [call["verdict"]["rules_jointly_satisfiable"]["pass"]] + [t["reasonably_possible"]["pass"]
                                                                     for t in call["verdict"]["tasks"]]),
                        "old_reason": call["verdict"]["rules_jointly_satisfiable"]["reason"] if not
                        call["verdict"]["rules_jointly_satisfiable"]["pass"] else
                        "; ".join(t["reasonably_possible"]["reason"] for t in call["verdict"]["tasks"]
                                  if not t["reasonably_possible"]["pass"]),
                        "new_accepted": v["accepted"], "new_reason": v["reason"], "log": log})
    (d / out_name).write_text(json.dumps(results, indent=1, default=str))
    return results


def _record_from_text(x: dict) -> dict:
    """Recover kwargs of a logged rule by matching its text against every instantiation of its type and level."""
    import itertools as it
    wl = K.wordlists()
    t, lvl = x["type_id"], x["level"]
    cands = [K.instantiate(t, lvl, __import__("random").Random(0), "train", set())]
    if t in ("keyword_sentence", "keyword_position"):
        base = cands[0]
        cands = [{**base, "keyword": w} for w in it.chain(wl["keywords"]["train"], wl["keywords"]["test"])]
    if t == "closing_phrase":
        n = K.catalog()["types"][t]["levels"][lvl]
        cands = [{"phrase": p} for sp in ("train", "test") for p in wl["closing_phrases"][sp][int(n)]]
    for kw in cands:
        if K.rule_text(t, kw) == x["rule_text"]:
            return K.rule_record(t, lvl, kw)
    raise KeyError(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--sampler-seed", type=int, default=2026112701)
    ap.add_argument("--seeds-file", default=None, help="default: the task-level version's seeds file")
    ap.add_argument("--auto-replace", action="store_true",
                    help="replace a seed whose tasks fail after the last round, and run the replacement")
    ap.add_argument("--reuse-from", default=None, help="earlier run folder: keep its scenario and accepted tasks")
    ap.add_argument("--reopen", nargs="*", default=[], help="mechanism:level pairs to rewrite, e.g. reasoning:hard")
    ap.add_argument("--resume", action="store_true", help="skip seeds with tasks.json; follow logged replacements")
    ap.add_argument("--max-spend", type=float, default=None, help="stop before any call once this run has spent this many USD")
    ap.add_argument("--roles", default=None, help="writer/judge roles file in configs/difficulty (default openrouter.yaml)")
    ap.add_argument("--task-levels", default="v1", help="task difficulty definitions: v1 (default) or v2")
    ap.add_argument("--tasks-only", action="store_true", help="write and judge tasks, no pool (pilot seeds)")
    ap.add_argument("--rejudge-compat", default=None, help="run dir: re-run only the compatibility judge")
    ap.add_argument("--out", default=None, help="output folder (default data/difficulty/tasks_test_batch)")
    a = ap.parse_args()
    if a.roles:   # alternative writer/judge roles file (configs/difficulty/<file>); default openrouter.yaml unchanged
        configure_roles(a.roles)
    configure_task_levels(a.task_levels)
    if a.seeds_file is None:   # v1: data/difficulty/seeds.parquet; v2: its own seeds file
        a.seeds_file = str(K.ROOT / TASK_LEVELS.get("seeds_file", "data/difficulty/seeds.parquet"))
    global OUT
    if a.out:
        OUT = Path(a.out)
    if a.rejudge_compat:
        t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
        for sid in a.seeds:
            for r in rejudge_compat(Path(a.rejudge_compat), sid):
                print(json.dumps({k: v for k, v in r.items() if k != "log"}, indent=1))
        print(json.dumps(OR.total_cost(since=t0), indent=1))
        return
    seeds = pd.read_parquet(a.seeds_file).set_index("seed_id")
    summary = []
    t_start = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.max_spend is not None:
        OR.BUDGET.update(max_usd=a.max_spend, since=t_start)
    queue = list(a.seeds)
    from . import seeds as SD
    replaced = {r["seed_id"]: r["new_seed_id"] for r in SD._replacement_log()}
    while queue:
        sid = queue.pop(0)
        done_f = OUT / sid / "tasks.json"
        if a.resume and done_f.exists():   # finished earlier: accepted -> keep; rejected -> follow its logged replacement
            final = json.loads(done_f.read_text())
            ok = all(x["accepted"] for x in final)
            summary.append({"seed_id": sid, "seed_accepted": ok, "accepted_tasks": sum(x["accepted"] for x in final),
                            "resumed": True, **({"replaced_by": replaced[sid]} if not ok and sid in replaced else {})})
            print(json.dumps(summary[-1]), flush=True)
            if ok:
                continue
            if sid in replaced:
                queue.insert(0, replaced[sid])
                continue
            # rejected but never replaced (run stopped in between): fall through to the replacement below
            rep = SD.step_replace(sid, f"task judge rejected after {MAX_REWRITES} rewrites "
                                       f"({summary[-1]['accepted_tasks']}/6 accepted) under {TASK_LEVELS['version']}; "
                                       f"automatic replacement")
            seeds = pd.read_parquet(a.seeds_file).set_index("seed_id")
            queue.insert(0, rep["new_seed_id"])
            continue
        s = seeds.loc[sid].to_dict()
        s["seed_id"] = sid
        split = "test" if s.get("split") == "test" else "train"
        reuse = Path(a.reuse_from) if a.reuse_from and (Path(a.reuse_from) / sid / "tasks.json").exists() else None
        summary.append(run_seed(s, split, a.sampler_seed, tasks_only=a.tasks_only, reuse_dir=reuse,
                                reopen=[tuple(x.split(":")) for x in a.reopen] if reuse else None))
        print(json.dumps(summary[-1], indent=1, default=str), flush=True)
        if a.auto_replace and not summary[-1]["seed_accepted"]:
            # replacement rule (configs/difficulty/SEED_SELECTION.md): next-ranked candidate, same cell, unused user
            rep = SD.step_replace(sid, f"task judge rejected after {MAX_REWRITES} rewrites "
                                       f"({summary[-1]['accepted_tasks']}/6 accepted) under {TASK_LEVELS['version']}; "
                                       f"automatic replacement")
            summary[-1]["replaced_by"] = rep["new_seed_id"]
            seeds = pd.read_parquet(a.seeds_file).set_index("seed_id")
            queue.insert(0, rep["new_seed_id"])
    cost = OR.total_cost(since=t_start)
    (OUT / "summary.json").write_text(json.dumps({"seeds": summary, "cost": cost, "writer": WRITER, "judge": JUDGE,
                                                  "compat_judge": COMPAT_JUDGE},
                                                 indent=1, default=str))
    print(json.dumps(cost, indent=1))


if __name__ == "__main__":
    main()
