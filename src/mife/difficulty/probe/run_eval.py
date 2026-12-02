"""Run every carried-over K10 analysis on the difficulty build, in order, for one split (default TRAIN).

    PYTHONPATH=src .venv/bin/python -m mife.difficulty.probe.run_eval                 # TRAIN (20 pools, OOF)
    MIFE_DPROBE_OBSERVED_ONLY=1 ... -m mife.difficulty.probe.run_eval                 # observed effects only
    MIFE_DPROBE_SPLIT=test ...                                                        # only after the TEST prespec

Steps: design matches -> Evaluation 1 + 2 + designed-level tables (ev.run_all, ev.levels) -> failure by k ->
position rework (ends/last/first vs middle, per-type permutation) -> pooled significance tests -> task strip ->
figures -> results-page cards A-D (position/append/companion/task decompositions, last-slot shift, risk control,
subset append, last-vs-middle significance). Each step writes CSVs under results/difficulty/probe/{tables,cards}.
A failing step is reported and the run continues; the exit code is non-zero if any step failed.
"""
from __future__ import annotations

import json
import sys
import time
import traceback


def steps():
    from .cards import (append_decomposition, companion_decomposition, last_slot_shift, position_decomposition,
                        position_risk_control, sig_last_mid, subset_append, task_decomposition)
    from .ev import common, failure, figures, matches, position2, run_all, sigtests, task_strip
    from .ev.paths import EVAL_DIR, SPLIT
    obs = common.OBSERVED_ONLY

    def _matches():
        c = matches.build()
        (EVAL_DIR / "tables").mkdir(parents=True, exist_ok=True)
        (EVAL_DIR / "tables" / "match_coverage.json").write_text(json.dumps(c, indent=1, default=str))

    out = [("matches", _matches), ("eval1+eval2+levels", run_all.main), ("failure_by_k", failure.run),
           ("position2", position2.run), ("position2_extra", position2.run_extra),
           ("sig_position", sigtests.position), ("sig_append_shape", sigtests.append_shape),
           ("task_strip", task_strip.run), ("figures", figures.all_figures),
           ("card_sig_last_mid", lambda: sig_last_mid.run(f"_{SPLIT}")), ("card_subset_append", subset_append.run)]
    if not obs:   # the probe parts of the cards need predictions
        out += [("card_position_decomposition", position_decomposition.run),
                ("card_position_risk_control", position_risk_control.run),
                ("card_last_slot_shift", last_slot_shift.run), ("card_append_decomposition", append_decomposition.run),
                ("card_companion_decomposition", companion_decomposition.run),
                ("card_task_decomposition", task_decomposition.run)]
    return out


def main() -> int:
    log, bad = [], 0
    for name, fn in steps():
        t0 = time.time()
        try:
            fn()
            log.append({"step": name, "ok": True, "s": round(time.time() - t0, 1)})
        except Exception as e:  # keep going; report at the end
            bad += 1
            log.append({"step": name, "ok": False, "s": round(time.time() - t0, 1), "error": f"{type(e).__name__}: {e}"})
            traceback.print_exc()
        print(json.dumps(log[-1]), flush=True)
    from .ev.paths import EVAL_DIR
    (EVAL_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "tables" / "run_eval_log.json").write_text(json.dumps(log, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
