"""E1 of PLAN_factor_explanations_2026-12-04 (TRAIN out of fold only, exploratory): nested sub-blocks of the structure
table, fitted through the same path as explain_fit.py (recorded recipe, no tuning).

  Tb    first-slot and last-slot indicators only            (boundary)
  Tp    slot indicators by k + first / last                 (placement)
  Tpn   Tp + type in the last slot + types of the neighbours (placement + neighbours)
  T     full table = Tpn + each companion type before/after  (already fitted: T, B2+T)
Predictors: S+<blk> (structure only) and B2+<blk> (B2's selected penalties). The probe is not refitted: its own gain
from the whole table is known and small, which bounds each block's contribution to the gap closure.
  PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_fit_blocks.py <model> [spec ...]
Writes results/k10_paper/explain/predictions/<model>/<spec>.parquet. One MPS job at a time.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import explain_fit as EF
from mife.k10paper import cv

COLS = EF.t_columns()
place = [i for i, c in enumerate(COLS) if c.startswith("slot") or c in ("is_first", "is_last")]
SEL = {"Tb": [i for i, c in enumerate(COLS) if c in ("is_first", "is_last")], "Tp": place,
       "Tpn": place + [i for i, c in enumerate(COLS) if c.split(":")[0] in ("last_type", "prev_type", "next_type")]}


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
    b2 = EF.parse(EF.selected(model)["B2"]["setting"])
    out = {}
    for b in SEL:
        out[f"S+{b}"] = (cv.Spec(f"S+{b}", (("S", "S"), (b, "S"))), {})
    for b in SEL:
        out[f"B2+{b}"] = (cv.Spec(f"B2+{b}", (("EP", "P"), ("ER", "R"), ("S", "S"), (b, "S"))), b2)
    return out


EF.XData = BData
EF.specs_for = specs_for
if __name__ == "__main__":
    EF.main(sys.argv[1], sys.argv[2:])
