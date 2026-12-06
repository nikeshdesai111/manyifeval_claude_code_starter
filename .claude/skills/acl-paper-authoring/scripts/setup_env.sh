#!/bin/sh
# Create the isolated tools environment for paper authoring (never touches the research .venv).
# Usage: sh .claude/skills/acl-paper-authoring/scripts/setup_env.sh        (run from the repository root)
set -eu
ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
ENV="$ROOT/.venv-paper"
PY=""
for c in python3.13 python3.12 python3.11 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "Need Python >= 3.11 (the installed third-party skills require it)"; exit 1; }
[ -d "$ENV" ] || arch -arm64 "$PY" -m venv "$ENV" 2>/dev/null || "$PY" -m venv "$ENV"
"$ENV/bin/python" -m pip install --quiet --upgrade pip
"$ENV/bin/python" -m pip install --quiet -r "$ROOT/.claude/skills/acl-paper-authoring/scripts/requirements.txt"
command -v tectonic >/dev/null 2>&1 || echo "WARNING: tectonic not found (brew install tectonic); needed to compile the manuscript"
"$ENV/bin/python" -c "import pymupdf, matplotlib, yaml, numpy, requests, PIL, aclpubcheck; print('paper tools ready: pymupdf', pymupdf.__version__, '+ aclpubcheck')"
