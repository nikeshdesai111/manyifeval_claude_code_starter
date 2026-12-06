"""Missing other-model pair for the other-model hidden-state comparison (TRAIN out of fold, exploratory).
Same spec as pilots/results_page_v2/explain_fit.py (XH2_<src>: structure + another model's hidden state at ITS selected
layer + instruction embedding, the TARGET's H2 penalties, no tuning); outputs under pilots/behaviour_factors/refits/.
  PYTHONPATH=src MIFE_V2_HESS=mps .venv/bin/python pilots/behaviour_factors/bf_xfit.py gemma9b XH2_gemma2b
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "results_page_v2"))
import explain_fit as EF
EF.EXPL = HERE / "refits"
if __name__ == "__main__":
    EF.main(sys.argv[1], sys.argv[2:])
