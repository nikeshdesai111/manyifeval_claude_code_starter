#!/bin/bash
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter
while [ ! -f results/k10_paper/logs/bge.done ]; do sleep 60; done
PYTHONPATH=src .venv/bin/python -m mife.k10paper.features bge_test > results/k10_paper/logs/bge_test.log 2>&1 && echo done > results/k10_paper/logs/bge_test.done
