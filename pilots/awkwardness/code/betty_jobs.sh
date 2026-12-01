#!/usr/bin/env bash
# Runs ON BETTY (called by run_mac.sh through `ssh ... bash -lc`, so Slurm is on PATH). From ~/mife/repo:
#   bash pilots/awkwardness/code/betty_jobs.sh submit [HF_CACHE]       # smoke, then the 3 full jobs if it succeeds
#   bash pilots/awkwardness/code/betty_jobs.sh submit-full [HF_CACHE]  # the 3 full jobs only
#   bash pilots/awkwardness/code/betty_jobs.sh smoke [HF_CACHE]        # 50-record gemma2b job only
#   bash pilots/awkwardness/code/betty_jobs.sh status
set -euo pipefail
C=pilots/awkwardness/code
EXP="ALL${2:+,HK_HF_CACHE=$2}"
case "${1:-}" in
smoke)
  sbatch --export="$EXP,MAXREC=50" $C/awk.sbatch gemma2b
  ;;
submit)
  j0=$(sbatch --parsable --export="$EXP,MAXREC=50" $C/awk.sbatch gemma2b)
  j1=$(sbatch --parsable --export="$EXP" --dependency=afterok:$j0 --kill-on-invalid-dep=yes $C/awk.sbatch gemma2b)
  j2=$(sbatch --parsable --export="$EXP" --dependency=afterok:$j0,afterany:$j1 --kill-on-invalid-dep=yes $C/awk.sbatch llama)
  j3=$(sbatch --parsable --export="$EXP" --dependency=afterok:$j0,afterany:$j2 --kill-on-invalid-dep=yes $C/awk.sbatch gemma9b)
  echo "smoke $j0, then full: gemma2b $j1, llama $j2, gemma9b $j3"
  ;;
submit-full)
  j1=$(sbatch --parsable --export="$EXP" $C/awk.sbatch gemma2b)
  j2=$(sbatch --parsable --export="$EXP" --dependency=afterany:$j1 $C/awk.sbatch llama)
  j3=$(sbatch --parsable --export="$EXP" --dependency=afterany:$j2 $C/awk.sbatch gemma9b)
  echo "full: gemma2b $j1, llama $j2, gemma9b $j3"
  ;;
status)
  squeue -u "$USER" -n mife-awk -o "%.10i %.9P %.8T %.10M %.20R" || true
  for m in gemma2b llama gemma9b; do
    n=$(ls pilots/awkwardness/data/generations/$m/shard_*.parquet 2>/dev/null | wc -l)
    echo "$m: $n shard file(s)"
  done
  ls -t logs/mife-awk_*.out 2>/dev/null | head -1 | xargs -r tail -n 5
  ;;
*) sed -n 2,6p "$0"; exit 2 ;;
esac
