"""Held-out guard for the task-explanation analyses: a TEST run needs the frozen, hashed specification."""
import hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent

def require_freeze(split: str) -> None:
    if split != "test":
        return
    spec, sha = HERE / "PRESPEC_task_explanation.md", HERE / "PRESPEC_task_explanation.sha256"
    if not (spec.exists() and sha.exists()):
        raise SystemExit("TEST refused: PRESPEC_task_explanation.md is not frozen (no .sha256).")
    if hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
        raise SystemExit("TEST refused: PRESPEC_task_explanation.md changed since it was hashed.")


def require_named(split: str, stem: str) -> None:
    """Same rule for any specification: a held-out run needs <stem>.md and a matching <stem>.sha256. Call it before
    anything is imported that could read data."""
    if split != "test":
        return
    spec, sha = HERE / f"{stem}.md", HERE / f"{stem}.sha256"
    if not (spec.exists() and sha.exists()):
        raise SystemExit(f"TEST refused: {stem}.md is not frozen (no .sha256).")
    if hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
        raise SystemExit(f"TEST refused: {stem}.md changed since it was hashed.")
