#!/usr/bin/env bash
# One command per step of the awkwardness analysis (pilots/awkwardness/README.md). Run on the MAC from the repo root.
#   bash pilots/awkwardness/code/run_mac.sh build        # tasks + tokenize (3 models) + push to Betty
#   bash pilots/awkwardness/code/run_mac.sh submit       # Betty: 50-record smoke job, then (only if it succeeds) the
#                                                        #   3 full jobs one after another; nothing else to do until done
#   bash pilots/awkwardness/code/run_mac.sh status       # squeue + record counts on Betty
#   bash pilots/awkwardness/code/run_mac.sh finish       # after the jobs: fetch + score + tests + TRAIN + TEST
# Single steps: push (re-push inputs/code without rebuilding), smoke (smoke job only), submit-full (full jobs only), score, analyze.
# Optional: PY=... (default .venv/bin/python), HK_HF_CACHE=... (Betty weights dir, passed to sbatch as for K10).
set -euo pipefail
PY="${PY:-.venv/bin/python}"
B="${BETTY:-desai7@login.betty.parcc.upenn.edu}"
# One Betty login (one Duo prompt) is reused for 60 min by every ssh/rsync call below (OpenSSH connection sharing).
SSHO="-o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%C -o ControlPersist=60m"
R="${BETTY_REPO:-mife/repo}"
C=pilots/awkwardness/code
MODELS=(gemma2b llama gemma9b)
export PYTHONPATH=src
EXP="ALL${HK_HF_CACHE:+,HK_HF_CACHE=$HK_HF_CACHE}"
case "${1:-}" in
build)
  $PY $C/build.py tasks
  for m in "${MODELS[@]}"; do $PY $C/build.py tokenize --model "$m"; done
  bash $C/stage.sh push
  ;;
push)
  bash $C/stage.sh push
  ;;
smoke)
  ssh $SSHO "$B" "cd $R && sbatch --export=$EXP,MAXREC=50 $C/awk.sbatch gemma2b"
  echo "check with: bash $C/run_mac.sh status   (then delete nothing: the full run resumes and skips the 50 records)"
  ;;
submit)
  ssh $SSHO "$B" "cd $R && j0=\$(sbatch --parsable --export=$EXP,MAXREC=50 $C/awk.sbatch gemma2b) && \
    j1=\$(sbatch --parsable --export=$EXP --dependency=afterok:\$j0 --kill-on-invalid-dep=yes $C/awk.sbatch gemma2b) && \
    j2=\$(sbatch --parsable --export=$EXP --dependency=afterok:\$j0,afterany:\$j1 --kill-on-invalid-dep=yes $C/awk.sbatch llama) && \
    j3=\$(sbatch --parsable --export=$EXP --dependency=afterok:\$j0,afterany:\$j2 --kill-on-invalid-dep=yes $C/awk.sbatch gemma9b) && \
    echo smoke \$j0, then full: gemma2b \$j1, llama \$j2, gemma9b \$j3"
  ;;
submit-full)
  ssh $SSHO "$B" "cd $R && j1=\$(sbatch --parsable --export=$EXP $C/awk.sbatch gemma2b) && \
    j2=\$(sbatch --parsable --export=$EXP --dependency=afterany:\$j1 $C/awk.sbatch llama) && \
    j3=\$(sbatch --parsable --export=$EXP --dependency=afterany:\$j2 $C/awk.sbatch gemma9b) && echo jobs \$j1 \$j2 \$j3"
  ;;
finish)
  bash "$0" score
  bash "$0" analyze
  ;;
status)
  ssh $SSHO "$B" "squeue -u \$USER -n mife-awk; cd $R && for m in ${MODELS[*]}; do ls pilots/awkwardness/data/generations/\$m/shard_*.parquet 2>/dev/null | wc -l | xargs echo \$m shards:; done; tail -n 3 logs/mife-awk_*.out 2>/dev/null | tail -n 20"
  ;;
score)
  for m in "${MODELS[@]}"; do
    bash $C/stage.sh fetch "$m"
    $PY $C/generate.py check "$m" 2>/dev/null || $PY - "$m" <<'P'
import sys, pandas as pd, glob
m = sys.argv[1]
d = pd.concat(pd.read_parquet(f) for f in glob.glob(f"pilots/awkwardness/data/generations/{m}/shard_*.parquet"))
print(m, "records", len(d), "duplicates", int(d.duplicated(["task_key", "sample_index"]).sum()), "hit_max", int(d.hit_max_tokens.sum()))
P
    $PY $C/score.py "$m"
  done
  ;;
analyze)
  $PY -m pytest -q tests/test_awkwardness.py tests/test_no_test_leakage.py
  for s in train test; do MIFE_K10_SPLIT=$s MIFE_K10_GENS=llama,gemma2b,gemma9b $PY $C/analysis.py; done
  ;;
*) sed -n 2,10p "$0"; exit 2 ;;
esac
