#!/usr/bin/env bash
# Distractor pilot generation (pilots/distractors/PRESPEC.md). Run from ~/mife/repo on Betty:
#   sbatch --export=ALL,MIFE_NODELOCAL_WEIGHTS=1 --array=0-3 pilots/distractors/code/distractors.sbatch llama
#   sbatch --export=ALL,MIFE_NODELOCAL_WEIGHTS=1 --array=0-3 pilots/distractors/code/distractors.sbatch qwen
# Smoke (one task, 40 records): sbatch --array=0 --export=ALL,MIFE_NODELOCAL_WEIGHTS=1,MAXREC=40 ... llama
# Writes only pilots/distractors/data/generations/<model>/. Resumable.
#SBATCH --job-name=mife-distract
#SBATCH --account=zives-cis-academic-curri
#SBATCH --partition=dgx-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=28
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
M="${1:?usage: sbatch --array=0-3 pilots/distractors/code/distractors.sbatch llama|qwen}"
[[ "$M" == llama || "$M" == qwen ]] || { echo "model must be llama or qwen"; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export MIFE_REPO="$(pwd)"
source scripts/betty/env.sh
mife_activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
[[ "${MIFE_NODELOCAL_WEIGHTS:-0}" == 1 ]] && source scripts/betty/expansion_s3_nodelocal_weights.sh
C="${SLURM_ARRAY_TASK_ID:?submit as an array}"
echo "model=$M chunk=$C job=${SLURM_ARRAY_JOB_ID}/${C} host=$(hostname)"
mkdir -p pilots/distractors/data/env
python -m mife.cli env-report "pilots/distractors/data/env/${M}_c${C}_job${SLURM_ARRAY_JOB_ID}.json"
python pilots/distractors/code/generate.py generate "$M" --chunk "$C" ${MAXREC:+--max-records "$MAXREC"}
echo "DONE $M chunk $C"
