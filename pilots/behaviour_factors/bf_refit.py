"""Full out-of-fold refits used ONLY to verify the residual-augmentation method (TRAIN, exploratory, isolated).
Same path and recorded recipe as pilots/results_page_v2/explain_fit.py (no tuning), with sub-blocks of the structure
table; every output goes under pilots/behaviour_factors/refits/, nothing under results/ is written.
  O = each companion type before / after the target   Bd = first / last   N = previous / next neighbour's type
  PYTHONPATH=src .venv/bin/python pilots/behaviour_factors/bf_refit.py <model> <spec> [spec ...]
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "results_page_v2"))
import explain_fit as EF
from mife.k10paper import cv
COLS = EF.t_columns()
pick = lambda *pre: [i for i, c in enumerate(COLS) if c.split(":")[0] in pre or c in pre]
SEL = {"O": pick("before", "after"), "Bd": pick("is_first", "is_last"), "N": pick("prev_type", "next_type"),
       "OBN": pick("before", "after", "is_first", "is_last", "prev_type", "next_type")}


class BData(EF.XData):
    def _prompt_block(self, name):
        if name in SEL:
            if name not in self._b:
                self._b[name] = np.ascontiguousarray(np.asarray(EF.build_T("train"))[:, SEL[name]])
            return self._b[name]
        return super()._prompt_block(name)

    def block_rows(self, b, rows, out=None):
        if b in SEL:
            x = self._prompt_block(b)[rows]
            if out is None:
                return np.asarray(x, dtype=np.float64)
            out[...] = x
            return out
        return super().block_rows(b, rows, out)


def specs_for(model):
    sel = EF.selected(model)
    b2, h2, row = EF.parse(sel["B2"]["setting"]), EF.parse(sel["H2"]["setting"]), sel["H2"]["hidden_row"]
    out = {}
    for b in SEL:
        out[f"B2+{b}"] = (cv.Spec(f"B2+{b}", (("EP", "P"), ("ER", "R"), ("S", "S"), (b, "S"))), b2)
        out[f"H2+{b}"] = (cv.Spec(f"H2+{b}", ((f"H{row}", "P"), ("ER", "R"), ("S", "S"), (b, "S"))), h2)
    return out


EF.XData = BData
EF.specs_for = specs_for
EF.EXPL = HERE / "refits"
if __name__ == "__main__":
    EF.main(sys.argv[1], sys.argv[2:])
