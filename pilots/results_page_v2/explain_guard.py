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
