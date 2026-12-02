#!/usr/bin/env bash
# Difficulty feature copy-back loop (Mac; the K10 mac_loops/sync_loop.sh pattern): every 90 s, for each model,
# difficulty_main_stage.sh sync MODEL features. Stops on a checksum mismatch. It DELETES verified hidden_/attn_ files on
# Betty (index_* ledgers stay), so start it only with the owner's OK. Needs a valid Kerberos ticket (/usr/bin/kinit).
#   DM_INPUTS=data/difficulty/main/inputs_steps DM_OUT=data/difficulty/main/betty_steps \
#     nohup bash scripts/mac/difficulty_sync_loop.sh >> data/difficulty/main/betty_steps/sync_loop.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
: "${DM_INPUTS:?set DM_INPUTS}" "${DM_OUT:?set DM_OUT}"
export DM_INPUTS DM_OUT
LOG="$DM_OUT/sync.log"; ALERT="$DM_OUT/alerts.log"; T=$(mktemp); mkdir -p "$DM_OUT"
while true; do
  for m in ${SYNC_MODELS:-gemma2b llama gemma9b}; do
    S=$(date +%s); echo "=== $(date '+%F %T') sync $m features" >> "$LOG"
    bash pilots/high_k/code/difficulty_main_stage.sh sync "$m" features > "$T" 2>&1; rc=$?
    grep -vE "^\||^-{5}|Storage Quotas|check your|storage usage|vast/parcc|^\s*$|parcc_" "$T" >> "$LOG"
    echo "exit $rc ($(( $(date +%s)-S ))s)" >> "$LOG"
    if grep -q "CHECKSUM MISMATCH" "$T"; then
      echo "$(date '+%F %T') ALERT sync $m CHECKSUM MISMATCH - loop stopped (see sync.log)" >> "$ALERT"; exit 1
    fi
    [ $rc -ne 0 ] && echo "$(date '+%F %T') ALERT sync $m failed rc=$rc: $(tail -n 2 "$T" | tr '\n' ' ')" >> "$ALERT"
  done
  sleep 90
done
