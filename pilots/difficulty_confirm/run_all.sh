#!/usr/bin/env bash
# Full TRAIN run of every P1-P12 source script, then the 20 leave-one-pool-out reruns (jackknife-t).
# Usage (difficulty worktree root): bash pilots/difficulty_confirm/run_all.sh [full|loo|both]
set -u
PY=${PY:-$HOME/Documents/manyifeval_claude_code_starter/.venv/bin/python}
export PYTHONPATH=src
D=pilots/difficulty_confirm
SCRIPTS="sig_last_mid matched_position encompassing subset_append append_trend companion_additive task_decomposition new_claims"
POOLS=$($PY -c "import json;print(' '.join(sorted(json.load(open('results/difficulty/cv/folds.json'))['fold_of_group'])))")
MODE=${1:-both}
if [[ $MODE == full || $MODE == both ]]; then
  for s in $SCRIPTS; do
    $PY $D/run_k10.py $s > $D/logs/full_$s.log 2>&1 && echo "full $s ok" || echo "full $s FAILED"
  done
fi
if [[ $MODE == loo || $MODE == both ]]; then
  for p in $POOLS; do
    for s in $SCRIPTS; do
      [[ -f $D/tables/loo/$p/.done_$s ]] && continue
      $PY $D/run_k10.py $s --drop $p > $D/logs/loo_${p}_$s.log 2>&1 && touch $D/tables/loo/$p/.done_$s || echo "loo $p $s FAILED"
    done
    echo "loo $p done"
  done
fi
