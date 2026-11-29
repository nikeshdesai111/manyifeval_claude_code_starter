#!/usr/bin/env bash
# Small-model pilot generation (pilots/small_model/PRESPEC.md). Run from ~/mife/repo on Betty:
#   sbatch --array=0-11 pilots/small_model/code/small_model.sbatch llama1b
#   sbatch --array=0-11 pilots/small_model/code/small_model.sbatch qwen1b
# Resubmit selected chunks: sbatch --array=2,4 ... (check squeue first so two jobs never write one chunk).
# llama1b (gated) must already be in $HF_HUB_CACHE (stage.sh push-weights). qwen1b (open) is downloaded at the pinned
# revision to node-local disk if it is not in $HF_HUB_CACHE. Writes only pilots/small_model/data/. Resumable.
#SBATCH --job-name=mife-small
#SBATCH --account=zives-cis-academic-curri
#SBATCH --partition=dgx-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=28
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
M="${1:?usage: sbatch --array=0-11 pilots/small_model/code/small_model.sbatch llama1b|qwen1b}"
[[ "$M" == llama1b || "$M" == qwen1b ]] || { echo "model must be llama1b or qwen1b"; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export MIFE_REPO="$(pwd)"
source scripts/betty/env.sh
mife_activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
G=pilots/small_model/code/generate.py
if ! python $G weights "$M" >/dev/null 2>&1; then
  LOCAL="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mife_small_${SLURM_JOB_ID:-$$}"
  mkdir -p "$LOCAL/hub"; trap 'rm -rf "$LOCAL"' EXIT
  export HF_HUB_CACHE="$LOCAL/hub"
  HF_HUB_OFFLINE=0 python - "$M" <<'P'
import json, sys
from huggingface_hub import snapshot_download
s = json.load(open("pilots/small_model/data/inputs/build_summary.json"))["models"][sys.argv[1]]
assert not s["gated"], "gated model not in HF_HUB_CACHE: run stage.sh push-weights on the Mac"
print(snapshot_download(s["hf_id"], revision=s["revision"], allow_patterns=["*.json", "*.safetensors", "tokenizer*", "merges.txt", "vocab.json", "LICENSE"]), flush=True)
P
fi
python $G weights "$M"
C="${SLURM_ARRAY_TASK_ID:?submit as an array}"
echo "model=$M chunk=$C job=${SLURM_ARRAY_JOB_ID}/${C} host=$(hostname)"
mkdir -p pilots/small_model/data/env logs
python -m mife.cli env-report "pilots/small_model/data/env/${M}_c${C}_job${SLURM_ARRAY_JOB_ID}.json"
python $G generate "$M" --chunk "$C" ${MAXREC:+--max-records "$MAXREC"}
echo "DONE $M chunk $C"
