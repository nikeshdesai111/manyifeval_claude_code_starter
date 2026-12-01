#!/usr/bin/env bash
# Step-task rebuild of the difficulty main dataset (docs/amendment_main_build_steps_2026-12-01.md). Run on the MAC from
# the difficulty worktree root (~/Documents/manyifeval_difficulty) after `git pull`. Free (no API calls); ~20-40 min.
#   bash scripts/mac/build_steps_main.sh            # tasks -> design -> tokenize x3 -> check -> expand -> tokenize x3 -> check
# Reads only the frozen pools (data/difficulty/main/inputs/pools.jsonl, sha256-checked); writes
# data/difficulty/tasks_steps_main/, data/difficulty/main/inputs_steps/ and inputs_steps_testexp/, and copies the
# summaries + sha256 lists to results/difficulty/main_build_steps/. The frozen inputs are not modified.
set -euo pipefail
PY="${PY:-$HOME/Documents/manyifeval_claude_code_starter/.venv/bin/python}"
[[ -x "$PY" ]] || { echo "python not found: set PY=/path/to/.venv/bin/python"; exit 2; }
export PYTHONPATH=src:.pydeps
FROZEN=data/difficulty/main/inputs/pools.jsonl
want=$("$PY" -c "import json;print(json.load(open('results/difficulty/main_build/design_summary.json'))['pools_sha256'])")
got=$(shasum -a 256 "$FROZEN" | cut -d' ' -f1)
[[ "$want" == "$got" ]] || { echo "frozen pools.jsonl does not match the committed design_summary"; exit 3; }
LOG=data/difficulty/main/steps_build.log
mkdir -p data/difficulty/main results/difficulty/main_build_steps
{
echo "== tasks (32 seeds x levels 2/12/20)"
"$PY" -m mife.difficulty.steptasks build --specs-dir configs/difficulty/step_tasks_main --levels 2 12 20 \
  --out data/difficulty/tasks_steps_main > data/difficulty/tasks_steps_main.summary.json
"$PY" - <<'P'
import json
s = json.load(open("data/difficulty/tasks_steps_main/summary.json"))
assert not s["failures"], s["failures"]
assert len(s["seeds"]) == 32, len(s["seeds"])
print("tasks ok:", len(s["seeds"]), "seeds")
P
echo "== design (frozen pools reused)"
"$PY" -m mife.difficulty.mainbuild design --steps --tasks-dir data/difficulty/tasks_steps_main --reuse-pools "$FROZEN"
for m in gemma2b llama gemma9b; do echo "== tokenize $m"; "$PY" -m mife.difficulty.mainbuild tokenize --steps --model $m; done
echo "== check"; "$PY" -m mife.difficulty.mainbuild check --steps
echo "== expand (TEST all subsets)"; "$PY" -m mife.difficulty.mainbuild expand --steps
for m in gemma2b llama gemma9b; do echo "== tokenize testexp $m"; "$PY" -m mife.difficulty.mainbuild tokenize --steps --test-expansion --model $m; done
echo "== check testexp"; "$PY" -m mife.difficulty.mainbuild check --steps --test-expansion
} 2>&1 | tee "$LOG"
for d in inputs_steps inputs_steps_testexp; do
  (cd data/difficulty/main/$d && shasum -a 256 *) > results/difficulty/main_build_steps/${d}_sha256.txt
  for f in design_summary.json build_summary.json check.json; do cp data/difficulty/main/$d/$f results/difficulty/main_build_steps/${d}_$f; done
done
cp data/difficulty/tasks_steps_main/summary.json results/difficulty/main_build_steps/tasks_summary.json
mkdir -p results/difficulty/main_build_steps/tasks
for d in data/difficulty/tasks_steps_main/*/; do s=$(basename "$d"); cp "$d/tasks.json" results/difficulty/main_build_steps/tasks/$s.json; done
grep -q '"all_pass": true' data/difficulty/main/inputs_steps/check.json && grep -q '"all_pass": true' data/difficulty/main/inputs_steps_testexp/check.json \
  && echo "ALL CHECKS PASS. Next: git add results/difficulty/main_build_steps && commit, then stage (see the amendment)." \
  || { echo "A CHECK FAILED - see $LOG"; exit 4; }
