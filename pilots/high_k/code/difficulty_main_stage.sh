#!/usr/bin/env bash
# Run on the MAC from the difficulty worktree root. Stages the difficulty main build to Betty and fetches results.
# Touches only ~/mife/repo/pilots/difficulty_main/ and ~/mife/repo/data/difficulty/main/ on Betty.
#   bash pilots/high_k/code/difficulty_main_stage.sh push      # code + inputs, sha256-checked on Betty
#   bash pilots/high_k/code/difficulty_main_stage.sh fetch     # generations (and features) back, sha256-checked
#   bash pilots/high_k/code/difficulty_main_stage.sh sync MODEL [features|generations|both]   (default: features)
#       K10 stage.sh sync: copy finished shards back, md5 on both sides, refuse to overwrite a differing Mac copy,
#       and only then delete the heavy files on Betty (hidden_*, attn_*; shard_* when generations are included).
#       index_* / done_* ledgers and *.json stay on Betty so nothing is recomputed. Files younger than 2 min are
#       skipped. DELETES ON BETTY: run only with the owner's OK (handoff section 3). Do not include generations
#       before the Betty completeness check (handoff 4c), which reads the shards on Betty.
# TEST all-subsets expansion: prefix with DM_INPUTS=data/difficulty/main/inputs_testexp DM_OUT=data/difficulty/main/betty_testexp
set -euo pipefail
B="${BETTY:-desai7@login.betty.parcc.upenn.edu}"
R="${BETTY_REPO:-mife/repo}"
IN="${DM_INPUTS:-data/difficulty/main/inputs}"
OUTB="${DM_OUT:-data/difficulty/main/betty}"
CODE="pilots/high_k/code"
SHA="$(mktemp)"
case "${1:?push|fetch|sync}" in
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
sync)
  M="${2:?model}"; WHAT="${3:-features}"
  case "$WHAT" in features) KS=features;; generations) KS=generations;; both) KS="generations features";; *) echo "sync: features|generations|both"; exit 2;; esac
  TMP="$(mktemp -d)"
  for K in $KS; do
    L="$OUTB/$K/$M"; mkdir -p "$L"
    ssh "$B" "mkdir -p $R/$L && cd $R/$L && find . -maxdepth 1 -type f -mmin +2 \( -name 'shard_*' -o -name 'hidden_*' -o -name 'attn_*' -o -name 'done_*' -o -name 'index_*' -o -name '*.json' \) -printf '%f\n'" > "$TMP/list"
    [[ -s "$TMP/list" ]] || { echo "sync $M $K: nothing to copy"; continue; }
    ssh "$B" "cd $R/$L && xargs md5sum" < "$TMP/list" | sort -k2 > "$TMP/remote.md5"
    while read -r F; do [[ -f "$L/$F" ]] && echo "$F"; done < "$TMP/list" > "$TMP/exist"
    if [[ -s "$TMP/exist" ]]; then
      (cd "$L" && xargs md5 -r < "$TMP/exist" | awk '{print $1"  "$2}' | sort -k2) > "$TMP/exist.md5"
      if ! join -1 2 -2 2 "$TMP/exist.md5" "$TMP/remote.md5" | awk '$2!=$3{print; bad=1} END{exit bad}'; then
        echo "sync $M $K: OVERWRITE REFUSED - Mac copies above differ from Betty; CHECKSUM MISMATCH, nothing copied or deleted"; exit 1
      fi
    fi
    rsync -a --files-from="$TMP/list" "$B:$R/$L/" "$L/"
    (cd "$L" && xargs md5 -r < "$TMP/list" | awk '{print $1"  "$2}' | sort -k2) > "$TMP/local.md5"
    if diff -q "$TMP/local.md5" "$TMP/remote.md5" >/dev/null; then
      grep -E '^(shard_|hidden_|attn_)' "$TMP/list" > "$TMP/del" || true
      [[ -s "$TMP/del" ]] && ssh "$B" "cd $R/$L && xargs rm -f" < "$TMP/del"
      echo "sync $M $K: $(wc -l < "$TMP/list") files verified, $(wc -l < "$TMP/del" | tr -d ' ') removed on Betty"
    else
      echo "sync $M $K: CHECKSUM MISMATCH, nothing deleted"; diff "$TMP/local.md5" "$TMP/remote.md5" | head; exit 1
    fi
  done
  rm -rf "$TMP"
  ssh "$B" "du -sh $R/$OUTB 2>/dev/null"
  ;;
esac
rm -f "$SHA"
