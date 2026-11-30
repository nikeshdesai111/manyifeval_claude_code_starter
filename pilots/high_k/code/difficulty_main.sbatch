#!/usr/bin/env bash
# Difficulty main build, variant (a) (docs/amendment_main_build_2026-11-29.md): K10's runner, backend and decoding
# (generate.py / features.py with --inputs-dir/--outputs-dir), one array task per chunk (32 chunks per model; TRAIN
# chunks first). Gemma stops at <end_of_turn> (build_summary.json extra_stop_token_ids). From ~/mife/repo on Betty:
#   sbatch --export=ALL,HK_HF_CACHE=<K10 weights dir> --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
#   (same for llama, gemma9b; features: replace gen by feat)
# Smoke: sbatch --export=ALL,HK_HF_CACHE=<dir>,MAXREC=200 --array=0 ... gen gemma2b
# Writes only data/difficulty/main/betty/. Resumable: resubmit a chunk (check squeue first).
#SBATCH --job-name=mife-diffmain
#SBATCH --account=zives-cis-academic-curri
#SBATCH --partition=dgx-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=28
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
MODE="${1:?usage: sbatch --array=0-31 difficulty_main.sbatch gen|feat gemma2b|llama|gemma9b}"
M="${2:?model}"
[[ "$MODE" == gen || "$MODE" == feat ]] || { echo "mode must be gen or feat"; exit 2; }
[[ "$M" == gemma2b || "$M" == llama || "$M" == gemma9b ]] || { echo "model must be gemma2b, llama or gemma9b"; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export MIFE_REPO="$(pwd)"
source scripts/betty/env.sh
mife_activate
D=pilots/difficulty_main/code
IN=data/difficulty/main/inputs
OUT=data/difficulty/main/betty
[[ -f "$IN/build_summary.json" ]] || { echo "missing $IN/build_summary.json"; exit 3; }
[[ -n "${HK_HF_CACHE:-}" ]] || { echo "set HK_HF_CACHE to the K10 weights directory (same revisions)"; exit 3; }
export HF_HUB_CACHE="$HK_HF_CACHE" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HK_MAX_GB="${HK_MAX_GB:-1.5}"
C="${SLURM_ARRAY_TASK_ID:?submit as an array}"
mkdir -p "$OUT/env" logs
python $D/generate.py weights "$M" --inputs-dir "$IN"
echo "mode=$MODE model=$M chunk=$C job=${SLURM_ARRAY_JOB_ID}/${C} host=$(hostname)"
python -m mife.cli env-report "$OUT/env/${MODE}_${M}_c${C}_job${SLURM_ARRAY_JOB_ID}.json"
if [[ "$MODE" == gen ]]; then
  python $D/generate.py generate "$M" --chunk "$C" --inputs-dir "$IN" --outputs-dir "$OUT" ${MAXREC:+--max-records "$MAXREC"}
else
  (cd $D && python features.py run "$M" --chunk "$C" --inputs-dir "$MIFE_REPO/$IN" --outputs-dir "$MIFE_REPO/$OUT" ${MAXREC:+--max-prompts "$MAXREC"})
fi
echo "DONE $MODE $M chunk $C"
