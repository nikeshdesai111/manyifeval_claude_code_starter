"""Judge validation: re-send the exact task-judge requests already made with GPT-5.5 (v2 and v2b pilot runs, from the
request cache) to a cheap judge, and compare judge-level task decisions and per-check passes.

Judge-level accept for a task = every check passes AND the judge's own list for the task's mechanism has exactly the
designed length AND the other list is empty (the code checks that do not depend on the judge - keyword screen, length
band, sentence count - are identical for both judges and are left out).
Pre-stated gate (coordinator, 2026-11-30): proceed if agreement >= 85% and the cheap judge accepts GPT-5.5-rejected
tasks at most 10 pp more often than GPT-5.5 does (i.e. <= 10%).
"""
from __future__ import annotations

import glob
import json
import sys

from . import openrouter as OR
from .catalog import ROOT

DESIGN = {"task_levels_v2": {"distractors": {"easy": 0, "medium": 4, "hard": 8}, "reasoning": {"easy": 1, "medium": 3, "hard": 6}},
          "task_levels_v2b": {"distractors": {"easy": 0, "medium": 4, "hard": 8}, "reasoning": {"easy": 1, "medium": 3, "hard": 5}}}


def judge_accept(v: dict, design: dict) -> bool:
    mech, lvl = v["mechanism"], v["level"]
    mine, other = (("distractors_found", "inferences_found") if mech == "distractors" else ("inferences_found", "distractors_found"))
    return all(c["pass"] for c in v["checks"].values()) and len(v[mine]) == design[mech][lvl] and not v[other]


def cached_judge_calls(since: str, until: str) -> list[dict]:
    """Every cached task-judge request (tag p4:...) whose original call was logged in [since, until)."""
    log = {}
    for line in OR.LOG.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            log[r["cache_key"]] = r["time"]
    sel = []
    for f in glob.glob(str(OR.CACHE / "*.json")):
        key = f.split("/")[-1][:-5]
        t = log.get(key)
        if not t or not (since <= t < until):
            continue
        rec = json.loads(open(f).read())
        if rec.get("tag", "").startswith("p4:"):
            sel.append({**rec, "cache_key": key, "time": t})
    return sel


def run(model: str, provider: str | None, since: str, until: str, cap: float, reasoning: dict | None,
        subset: int | None = None) -> dict:
    calls = sorted(cached_judge_calls(since, until), key=lambda x: x["time"])
    if subset:   # fixed random subset of calls (seeded; identical for every judge validated with the same size)
        import random
        calls = random.Random(20261130).sample(calls, subset)
    OR.BUDGET.update(max_usd=cap, since=__import__("time").strftime("%Y-%m-%dT%H:%M:%S"), tag_prefix="jv:")
    rows, failures = [], 0

    def one(c):
        body = c["request"]
        try:
            r = OR.chat(model, body["messages"], provider=provider, response_format=body["response_format"],
                        max_tokens=16000, reasoning=reasoning, tag=f"jv:{c['tag'][3:]}")
            return c, json.loads(r["content"]), None
        except Exception as e:   # unparseable or refused: counted, not retried here
            return c, None, str(e)[:120]

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(one, sorted(calls, key=lambda x: x["time"])))
    for c, new, err in results:
        if err:
            failures += 1
            print("failed:", c["tag"], err, flush=True)
            continue
        prompt = c["request"]["messages"][0]["content"]
        version = "task_levels_v2b" if "1/3/5" in prompt else "task_levels_v2"
        old = json.loads(c["result"]["content"])
        nb = {v["task_id"]: v for v in new.get("tasks", [])}
        for v in old["tasks"]:
            w = nb.get(v["task_id"])
            if w is None:
                continue
            rows.append({"task_id": v["task_id"], "version": version,
                         "gpt": judge_accept(v, DESIGN[version]), "cheap": judge_accept(w, DESIGN[version]),
                         "checks": {k: (v["checks"][k]["pass"], w["checks"].get(k, {}).get("pass")) for k in v["checks"]},
                         "count_gpt": len(v["distractors_found"]) + len(v["inferences_found"]),
                         "count_cheap": len(w["distractors_found"]) + len(w["inferences_found"])})
    return {"rows": rows, "n_calls": len(calls), "failures": failures}


def summarise(res: dict) -> dict:
    R = res["rows"]
    n = len(R)
    agree = sum(r["gpt"] == r["cheap"] for r in R) / n
    rej = [r for r in R if not r["gpt"]]
    acc = [r for r in R if r["gpt"]]
    per_check = {}
    for k in R[0]["checks"]:
        pairs = [r["checks"][k] for r in R if r["checks"][k][1] is not None]
        per_check[k] = round(sum(a == b for a, b in pairs) / len(pairs), 3)
    out = {"n_tasks": n, "n_calls": res["n_calls"], "failed_calls": res["failures"], "agreement": round(agree, 3),
           "gpt_accept_rate": round(len(acc) / n, 3), "cheap_accept_rate": round(sum(r["cheap"] for r in R) / n, 3),
           "cheap_accepts_gpt_rejects": round(sum(r["cheap"] for r in rej) / max(1, len(rej)), 3),
           "cheap_rejects_gpt_accepts": round(sum(not r["cheap"] for r in acc) / max(1, len(acc)), 3),
           "count_exact_agreement": round(sum(r["count_gpt"] == r["count_cheap"] for r in R) / n, 3),
           "per_check_agreement": per_check}
    out["gate_pass"] = bool(out["agreement"] >= 0.85 and out["cheap_accepts_gpt_rejects"] <= 0.10)
    return out


if __name__ == "__main__":
    model, provider, since, until, cap = sys.argv[1], (sys.argv[2] or None), sys.argv[3], sys.argv[4], float(sys.argv[5])
    effort = (sys.argv[6] or None) if len(sys.argv) > 6 else None
    name = sys.argv[7] if len(sys.argv) > 7 else "judge_validation"
    subset = int(sys.argv[8]) if len(sys.argv) > 8 and sys.argv[8] else None
    res = run(model, provider, since, until, cap, {"effort": effort} if effort else None, subset)
    s = summarise(res)
    (ROOT / "results" / "difficulty" / f"{name}.json").write_text(
        json.dumps({"model": model, "provider": provider, "effort": effort, "subset_calls": subset, **s, "rows": res["rows"]}, indent=1))
    print(json.dumps(s, indent=1))
    sys.exit(0 if s["gate_pass"] else 3)
