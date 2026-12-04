#!/bin/bash
# K10 TEST feature caches (authorised 2026-11-27 16:24 UTC; prespec frozen)
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter
export PYTHONPATH=src
.venv/bin/python -m mife.k10paper.features structure_test gemma2b,llama > results/k10_paper/logs/structure_test.log 2>&1
.venv/bin/python -m mife.k10paper.features hidden gemma2b test > results/k10_paper/logs/hidden_test_gemma2b.log 2>&1
.venv/bin/python -m mife.k10paper.features hidden llama test > results/k10_paper/logs/hidden_test_llama.log 2>&1
echo done > results/k10_paper/logs/features_test.done
