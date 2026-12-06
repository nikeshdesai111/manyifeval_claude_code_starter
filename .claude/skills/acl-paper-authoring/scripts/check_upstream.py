#!/usr/bin/env python3
"""Compare the bundled official ACL style files with the acl-org/acl-style-files repository (network).

    python check_upstream.py

Prints the upstream head commit and, per file, whether the bundled copy is identical. If a file differs, read
the upstream change, tell the author, and replace the bundled copy (and any workspace copy) with the official
file. Never merge by hand: the style files must be the official ones.
"""
import hashlib
import json
import sys
from pathlib import Path

import requests

ACL = Path(__file__).resolve().parents[1] / "templates" / "acl"
RAW = "https://raw.githubusercontent.com/acl-org/acl-style-files/master/"
API = "https://api.github.com/repos/acl-org/acl-style-files/commits/master"
FILES = ["acl.sty", "acl_natbib.bst", "acl_latex.tex", "formatting.md"]


def get(url):
    r = requests.get(url, headers={"User-Agent": "acl-template-check"}, timeout=30)   # CA bundle from certifi
    r.raise_for_status()
    return r.content


def main():
    try:
        head = json.loads(get(API))
        print(f"upstream head: {head['sha'][:12]} ({head['commit']['committer']['date'][:10]})")
    except Exception as e:
        print(f"could not read upstream head commit: {e}")
    changed = 0
    for f in FILES:
        try:
            up = hashlib.sha256(get(RAW + f)).hexdigest()
        except Exception as e:
            print(f"  {f}: could not fetch ({e})")
            changed += 1
            continue
        same = up == hashlib.sha256((ACL / f).read_bytes()).hexdigest()
        changed += not same
        print(f"  {f}: {'identical' if same else 'DIFFERS from upstream'}")
    print("bundled copy recorded in templates/acl/UPSTREAM.md")
    sys.exit(1 if changed else 0)


if __name__ == "__main__":
    main()
