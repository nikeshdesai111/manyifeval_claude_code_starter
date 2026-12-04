"""Rebuild every main-text figure of the paper (run with the project .venv: matplotlib 3.11)."""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
for script in ["fig_design.py", "fig_failure.py", "fig_sizes_predictability.py", "fig_task.py"]:
    print(f"== {script}")
    subprocess.run([sys.executable, script], cwd=HERE, check=True)
