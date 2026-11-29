#!/usr/bin/env bash
# Every 5 min: if NO k10fit task is pending or running on Betty, any *.lock left in our unit dirs is stale (a cancelled
# or timed-out twin died mid-unit). Remove them so the stager's re-request fits those units, and log to alerts.log.
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter || exit 1
A=pilots/high_k/data/alerts.log; B=desai7@login.betty.parcc.upenn.edu
while true; do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=30 $B 'bash -lc "n=\$(squeue -u desai7 -h -n k10fit | wc -l); if [ \$n -eq 0 ]; then for f in ~/mife/k10fit/units/*/*.lock; do [ -e \"\$f\" ] && echo STALE \$f && rm -f \"\$f\"; done; fi; echo QUEUED \$n"' 2>/dev/null | grep -E "^(STALE|QUEUED)")
  stale=$(echo "$out" | grep -c '^STALE')
  if [ "$stale" -gt 0 ]; then
    echo "$(date '+%F %T') lock cleaner: no k10fit task queued; removed $stale stale unit lock(s): $(echo "$out" | grep '^STALE' | awk '{print $2}' | sed 's#.*/units/##' | tr '\n' ' ')" >> $A
  fi
  sleep 300
done
