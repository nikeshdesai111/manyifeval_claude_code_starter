"""Held-out guard: a run on the held-out pools needs PRESPEC_ordered_relationships.md and a matching .sha256 in this folder."""
import hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent


def require(split: str) -> None:
    if split == "train":
        return
    spec, sha = HERE / "PRESPEC_ordered_relationships.md", HERE / "PRESPEC_ordered_relationships.sha256"
    if not (spec.exists() and sha.exists()):
        raise SystemExit("HELD-OUT refused: PRESPEC_ordered_relationships.md is not frozen (no .sha256).")
    if hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
        raise SystemExit("HELD-OUT refused: PRESPEC_ordered_relationships.md changed since it was hashed.")
