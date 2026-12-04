#!/bin/bash
# K10 TEST verification, authorised by Nicky 2026-11-27 16:24 UTC; prespec results/k10_paper/prespec (sha256 a42cbbd9...)
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter
for m in gemma2b llama; do
  PYTHONPATH=src .venv/bin/python pilots/high_k/code/verify.py $m --split test --workers 4 > results/k10_paper/logs/verify_test_$m.log 2>&1
done
echo done > results/k10_paper/logs/verify_test.done
