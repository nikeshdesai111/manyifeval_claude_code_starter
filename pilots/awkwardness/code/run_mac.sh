#!/usr/bin/env bash
# One command per step of the awkwardness analysis (pilots/awkwardness/README.md). Run on the MAC from the repo root.
#   bash pilots/awkwardness/code/run_mac.sh build    # tasks + tokenize (3 models) + push to Betty
#   bash pilots/awkwardness/code/run_mac.sh push     # push inputs + code to Betty again (no rebuild)
#   bash pilots/awkwardness/code/run_mac.sh submit   # Betty: 50-record smoke job, then the 3 full jobs if it succeeds
#   bash pilots/awkwardness/code/run_mac.sh status   # Betty queue + shard counts
#   bash pilots/awkwardness/code/run_mac.sh finish   # after the jobs: fetch + score + tests + TRAIN + TEST
# Single steps: smoke, submit-full, score, analyze.  Optional: PY=... (default .venv/bin/python),
# HK_HF_CACHE=... (Betty weights dir; omit to download weights per job, as K10 did).
set -euo pipefail
PY="${PY:-.venv/bin/python}"
B="${BETTY:-desai7@login.betty.parcc.upenn.edu}"
R="${BETTY_REPO:-mife/repo}"
# One Betty login (one Duo prompt) is reused for 60 min by every ssh/rsync call (OpenSSH connection sharing).
SSHO="-o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%C -o ControlPersist=60m"
C=pilots/awkwardness/code
MODELS=(gemma2b llama gemma9b)
export PYTHONPATH=src
betty() {  # run betty_jobs.sh on Betty in a login shell (Slurm is only on PATH there)
  ssh $SSHO "$B" "bash -lc 'cd $R && bash $C/betty_jobs.sh $1 ${HK_HF_CACHE:-}'"
}
case "${1:-}" in
build)
  $PY $C/build.py tasks
  for m in "${MODELS[@]}"; do $PY $C/build.py tokenize --model "$m"; done
  bash $C/stage.sh push
  ;;
push) bash $C/stage.sh push ;;
smoke | submit | submit-full | status) betty "$1" ;;
score)
  for m in "${MODELS[@]}"; do
    bash $C/stage.sh fetch "$m"
    $PY $C/score.py "$m"
  done
  ;;
analyze)
  $PY -m pytest -q tests/test_awkwardness.py tests/test_no_test_leakage.py
  for s in train test; do MIFE_K10_SPLIT=$s MIFE_K10_GENS=llama,gemma2b,gemma9b $PY $C/analysis.py; done
  ;;
finish)
  bash "$0" score
  bash "$0" analyze
  ;;
*) sed -n 2,9p "$0"; exit 2 ;;
esac
