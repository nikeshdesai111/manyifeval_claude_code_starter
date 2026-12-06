"""E1 of PLAN_factor_explanations_2026-12-04 (TRAIN out of fold, exploratory): which part of the structure table matters?
Nested rungs, scored with the encompassing engine unchanged on the registered contrasts (all counts; cells = `type`):
  structure only:  REF_structure -> S+Tb (first / last) -> S+Tp (all slot indicators) -> S+Tpn (+ neighbours) -> T (+ companions before / after)
  text:            B2 -> B2+Tb -> B2+Tp -> B2+Tpn -> B2+T          probe: H2, H2+T (not refitted per block)
Rungs whose predictions are not on disk are skipped. Pool bootstrap 2,000 draws.
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_blocks_eval.py
Writes tables/explain_blocks_eval_train.csv
"""
import gc, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import encompassing as ENC
import explain_ref_eval as RE   # for the tolerant bootstrap loop
import explain_convfilter as CF
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
from mife.k10paper.paths import OUT as KOUT
assert SPLIT == "train"
S_RUNGS = ["REF_structure", "S+Tb", "S+Tp", "S+Tpn", "T"]
B_RUNGS = ["B2", "B2+Tb", "B2+Tp", "B2+Tpn", "B2+T"]


class Engine(ENC.Engine):
    run = RE.Engine.run


def main():
    orig = common.data
    rows = []
    for gen in common.GENS:
        d = orig(gen)
        have = lambda n: n in d.columns or (KOUT / "explain" / "predictions" / gen / f"{n}.parquet").exists()
        names = [n for n in S_RUNGS + B_RUNGS + ["H2", "H2+T"] if have(n)]
        for n in names:
            if n not in d.columns:
                x = pd.read_parquet(KOUT / "explain" / "predictions" / gen / f"{n}.parquet", columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": n})
                d = d.merge(x, on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")
                assert d[n].notna().all()
        if "B2" not in names:
            names.append("B2")
        comps = []
        for ladder, tag in ((S_RUNGS, "S"), (B_RUNGS, "B")):
            L = [n for n in ladder if n in names]
            comps += [(f"#{tag}:{a}->{b}", a, b) for a, b in zip(L[:-1], L[1:])]
            comps += [(f"#{tag}:total", L[0], L[-1])]
            if "H2+T" in names and tag == "B":
                comps += [(f"#gap_after:{n}", n, "H2+T") for n in L] + [("#gap_registered", "B2", "H2"), ("#probe_own", "H2", "H2+T")]
        ENC.PREDS, ENC.COMPS = names, comps
        common.data = lambda g, _d=d: _d
        F = ENC.build(gen)
        common.data = orig
        del d; gc.collect()
        F.pop("task")
        for factor, (D, ctl) in F.items():
            D = CF.drop(D, gen)
            eng = Engine(D, ctl["type"], sorted(D.group_id.unique()))
            r = eng.run(b=2000)
            r.insert(0, "factor", factor); r.insert(0, "generator", gen); r.insert(0, "split", "train")
            rows.append(r)
            q = r.set_index("quantity").est
            print(gen, factor, {n: round(q[f"r2true_within_{n}"], 3) for n in names}, flush=True)
            del eng; gc.collect()
            pd.concat(rows, ignore_index=True).to_csv(HERE / "tables" / f"explain_blocks_eval_train{CF.SFX}.csv", index=False)


if __name__ == "__main__":
    main()
