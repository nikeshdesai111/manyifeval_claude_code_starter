#!/usr/bin/env bash
# The 20 leave-one-pool-out reruns behind the P1-P12 jackknife-t, N pools at a time (default 4).
# Usage (difficulty worktree root): bash pilots/difficulty_confirm/run_loo.sh [N]
set -u
PY=${PY:-$HOME/Documents/manyifeval_claude_code_starter/.venv/bin/python}
export PYTHONPATH=src PY
D=pilots/difficulty_confirm
one_pool() {
  p=$1
  for s in sig_last_mid matched_position encompassing subset_append append_trend companion_additive task_decomposition new_claims; do
    [[ -f $D/tables/loo/$p/.done_$s ]] && continue
    $PY $D/run_k10.py $s --drop $p > $D/logs/loo_${p}_$s.log 2>&1 && touch $D/tables/loo/$p/.done_$s || echo "loo $p $s FAILED"
  done
  echo "loo $p done"
}
export -f one_pool; export D
$PY -c "import json;print('\n'.join(sorted(json.load(open('results/difficulty/cv/folds.json'))['fold_of_group'])))" | xargs -P ${1:-4} -I{} bash -c 'one_pool {}'
