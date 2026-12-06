"""Held-out guard for the specifications frozen after PRESPEC_ordered_relationships (kept in a separate file so that the
scripts hashed with that specification stay byte-identical). A held-out run needs <stem>.md and a matching <stem>.sha256."""
import hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent


def require_named(split: str, stem: str) -> None:
    if split == "train":
        return
    spec, sha = HERE / f"{stem}.md", HERE / f"{stem}.sha256"
    if not (spec.exists() and sha.exists()):
        raise SystemExit(f"HELD-OUT refused: {stem}.md is not frozen (no .sha256).")
    if hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
        raise SystemExit(f"HELD-OUT refused: {stem}.md changed since it was hashed.")
