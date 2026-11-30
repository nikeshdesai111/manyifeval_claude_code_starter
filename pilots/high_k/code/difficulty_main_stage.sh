#!/usr/bin/env bash
# Run on the MAC from the difficulty worktree root. Stages the difficulty main build to Betty and fetches results.
# Touches only ~/mife/repo/pilots/difficulty_main/ and ~/mife/repo/data/difficulty/main/ on Betty.
#   bash pilots/high_k/code/difficulty_main_stage.sh push      # code + inputs, sha256-checked on Betty
#   bash pilots/high_k/code/difficulty_main_stage.sh fetch     # generations (and features) back, sha256-checked
# TEST all-subsets expansion: prefix with DM_INPUTS=data/difficulty/main/inputs_testexp DM_OUT=data/difficulty/main/betty_testexp
set -euo pipefail
B="${BETTY:-desai7@login.betty.parcc.upenn.edu}"
R="${BETTY_REPO:-mife/repo}"
IN="${DM_INPUTS:-data/difficulty/main/inputs}"
OUTB="${DM_OUT:-data/difficulty/main/betty}"
CODE="pilots/high_k/code"
SHA="$(mktemp)"
case "${1:?push|fetch}" in
push)
  [[ -f "$IN/check.json" ]] && grep -q '"all_pass": true' "$IN/check.json" || { echo "run mainbuild check first"; exit 2; }
  ssh "$B" "mkdir -p $R/pilots/difficulty_main/code $R/$IN $R/logs"
  rsync -a $CODE/generate.py $CODE/features.py $CODE/difficulty_main.sbatch "$B:$R/pilots/difficulty_main/code/"
  rsync -a "$IN/" "$B:$R/$IN/"
  (cd "$IN" && shasum -a 256 *) > "$SHA"
  ssh "$B" "cd $R/$IN && sha256sum -c --quiet -" < "$SHA"
  (cd $CODE && shasum -a 256 generate.py features.py difficulty_main.sbatch) > "$SHA"
  ssh "$B" "cd $R/pilots/difficulty_main/code && sha256sum -c -" < "$SHA"
  ;;
fetch)
  mkdir -p "$OUTB"
  rsync -a "$B:$R/$OUTB/" "$OUTB/"
  ssh "$B" "cd $R/$OUTB && find . -type f \( -name '*.parquet' -o -name '*.json' -o -name '*.npy' -o -name '*.npz' \) | sort | xargs sha256sum" > "$SHA"
  (cd "$OUTB" && shasum -a 256 -c --quiet "$SHA")
  ;;
esac
rm -f "$SHA"
