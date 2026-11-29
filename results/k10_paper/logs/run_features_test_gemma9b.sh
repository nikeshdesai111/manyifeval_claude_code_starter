#!/bin/bash
# K10 TEST feature caches for Gemma-2-9B (Nicky, project thread 2026-11-29 16:22 UTC), under
# K10_TEST_PRESPEC_ADDENDUM_gemma9b.md (sha256 0cd859e4...). Same code as run_features_test.sh for the other two.
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter
export PYTHONPATH=src VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
nice -n 15 .venv/bin/python -m mife.k10paper.features structure_test gemma9b > results/k10_paper/logs/structure_test_gemma9b.log 2>&1 || { echo "$(date '+%F %T') ALERT gemma9b TEST structure features FAILED" >> pilots/high_k/data/alerts.log; exit 1; }
nice -n 15 .venv/bin/python -m mife.k10paper.features hidden gemma9b test > results/k10_paper/logs/hidden_test_gemma9b.log 2>&1 || { echo "$(date '+%F %T') ALERT gemma9b TEST hidden/A1R features FAILED" >> pilots/high_k/data/alerts.log; exit 1; }
echo done > results/k10_paper/logs/features_test_gemma9b.done
echo "$(date '+%F %T') DONE gemma9b TEST features" >> pilots/high_k/data/alerts.log
