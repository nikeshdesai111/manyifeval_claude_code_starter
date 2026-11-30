"""Non-blocking GPT-5.5 level-fidelity audit of the main-build tasks (docs/amendment_main_build_judging_2026-11-30.md):
a seeded random 15% of the 32 accepted seeds (5 seeds, 30 tasks) re-judged with the v2b task judge (GPT-5.5, effort
low, configs/difficulty/openrouter.yaml). Reports GPT-5.5's judge-level accept per mechanism x level. Does not change
the build."""
from __future__ import annotations

import json
import random
import time

from . import judge_validation as JV
from . import openrouter as OR
from . import tasks as TK
from .catalog import ROOT
from .mainbuild import SEED, main_seeds

D = ROOT / "data" / "difficulty" / "tasks_main"


def main(cap: float = 1.0) -> dict:
    TK.configure_task_levels("v2b")   # GPT-5.5 judge prompt and checks as in the pilots
    OR.BUDGET.update(max_usd=cap, since=time.strftime("%Y-%m-%dT%H:%M:%S"), tag_prefix="p4:")
    seeds = sorted(random.Random(SEED + 15).sample(list(main_seeds().seed_id), 5))
    rows = []
    for sid in seeds:
        sc = json.loads((D / sid / "scenario.json").read_text())
        six = json.loads((D / sid / "tasks.json").read_text())
        v, meta = TK.judge_tasks(sc["seed"], sc["scenario"], six, variant=900)
        by = {t["task_id"]: t for t in v["tasks"]}
        for x in six:
            w = by.get(x["task_id"])
            rows.append({"seed_id": sid, "task_id": x["task_id"], "mechanism": x["mechanism"], "level": x["level"],
                         "gpt_accept": bool(w and JV.judge_accept({**w, "mechanism": x["mechanism"], "level": x["level"]},
                                                                  JV.DESIGN["task_levels_v2b"])),
                         "failed_checks": [] if not w else [k for k, c in w["checks"].items() if not c["pass"]],
                         "cost": meta.get("cost")})
    import pandas as pd
    d = pd.DataFrame(rows)
    out = {"seeds": seeds, "n_tasks": len(d), "gpt_accept_rate": round(float(d.gpt_accept.mean()), 3),
           "by_cell": {f"{m}-{l}": round(float(g.gpt_accept.mean()), 2) for (m, l), g in d.groupby(["mechanism", "level"])},
           "failed_checks": d.explode("failed_checks").failed_checks.value_counts().to_dict(),
           "cost_usd": round(sum(r["cost"] or 0 for r in rows) / 6, 4), "rows": rows}
    (ROOT / "results" / "difficulty" / "main_tasks_audit_gpt55.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, default=str))
    return out


if __name__ == "__main__":
    main()
