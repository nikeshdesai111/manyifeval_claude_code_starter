"""B1 of the two-component plan (exploratory, TRAIN only until the spec is frozen): does the effect of a context change
(moving the target, appending an instruction, swapping a companion) differ by task, and does the probe predict that
difference better than the text baseline?

Every matched contrast of the frozen match tables exists for all three tasks of its pool. A "triplet" is the same
contrast (same lists, same target) under the three tasks. The encompassing engine is used unchanged with one fixed
effect per triplet, so everything is computed on the within-triplet part of the shift: how this context change differs
by task. Weights as in encompassing.py. Pool bootstrap 10,000 draws, seed 20261203 (fixed effects re-solved per draw).

  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_b1.py
Writes tables/explain_b1_train.csv. Added quantities (x1e3 on the probability-shift scale):
  sig_raw        noise-free variance of the shift (all of it)
  sig_within     noise-free variance of the within-triplet shift (the task x factor interaction)
  share_within   sig_within / sig_raw
  msetrue_within_P, edge_within (B2 minus H2)
"""
import inspect, re, sys, textwrap
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import encompassing as E  # noqa: E402

src = textwrap.dedent(inspect.getsource(E.Engine.solve))
anchor = "    return out\n"
assert src.count(anchor) == 1
src = src.replace(anchor, """    out["sig_raw_x1e3"] = 1e3 * (vy_raw - Vraw)
    out["sig_within_x1e3"] = 1e3 * (vy_in - Vin)
    out["share_within"] = (vy_in - Vin) / (vy_raw - Vraw)
    for p in PREDS:
        out[f"msetrue_within_x1e3_{p}"] = 1e3 * ((sq["yy"] - 2 * sq[f"xy_{p}"] + sq[f"xx_{p}"]) / W - Vin)
    out["edge_within_x1e3"] = out["msetrue_within_x1e3_B2"] - out["msetrue_within_x1e3_H2"]
    return out
""")
ns = dict(E.__dict__)
exec(src, ns)
class Eng(E.Engine):
    solve = ns["solve"]

    def run(self, b=E.B, seed=E.SEED):
        """As Engine.run, plus p_le0 = share of bootstrap draws at or below zero (for the Holm step of the frozen spec)."""
        G = len(self.groups)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, G, size=(b, G))
        M = np.zeros((b, G))
        np.add.at(M, (np.repeat(np.arange(b), G), idx.ravel()), 1.0)
        pt = self.solve(np.ones((1, G)))
        res = {k: [] for k in pt}
        for s in range(0, b, 500):
            for k_, v in self.solve(M[s:s + 500]).items():
                res[k_].append(v)
        rows = []
        for k_, v in pt.items():
            bt = np.concatenate(res[k_])
            bt = bt[np.isfinite(bt)]
            rows.append({"quantity": k_, "est": float(v[0]), "lo": float(np.quantile(bt, 0.025)), "hi": float(np.quantile(bt, 0.975)),
                         "p_le0": float(np.mean(bt <= 0))})
        return pd.DataFrame(rows)

def strip(s):
    return s.str.replace(r"-t\d+", "", regex=True)

def main():
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    import explain_guard; explain_guard.require_freeze(SPLIT)
    import explain_base as XB; XB.install()
    rows = []
    for gen in GENS:
        F = E.build(gen)
        for factor in ("position", "append", "companion"):
            D = F[factor][0].copy()
            if factor == "position":
                p = D.pair_id.str.split("|", expand=True)
                D["triplet"] = p[0] + "|" + p[2] + "|" + p[3] + "|" + p[4]
            elif factor == "append":
                D["triplet"] = strip(D.pair_id) + "|" + D.rule_id
            else:
                D["triplet"] = strip(D.cmp_id) + "|" + D.rule_id
            n = D.groupby("triplet").task_key.nunique()
            D = D[D.triplet.map(n) == 3]
            assert (D.groupby("triplet").size() == 3).all()
            eng = Eng(D, ["triplet"], sorted(D.group_id.unique()))
            r = eng.run()
            r.insert(0, "control", "triplet"); r.insert(0, "factor", factor); r.insert(0, "generator", gen)
            r["n_rows"], r["n_triplets"] = len(D), int(n.eq(3).sum())
            rows.append(r)
            q = r.set_index("quantity")
            f3 = lambda k: "%.3f [%.3f, %.3f]" % tuple(q.loc[k, ["est", "lo", "hi"]])
            print(gen, factor, "sig_within", f3("sig_within_x1e3"), "share", f3("share_within"), "R2 B2", f3("r2true_within_B2"),
                  "H2", f3("r2true_within_H2"), "gain", f3("r2true_within_gain_#2"), "edge", f3("edge_within_x1e3"), flush=True)
            pd.concat(rows, ignore_index=True).to_csv(E.OUT / f"explain_b1_{SPLIT}{XB.SUF}.csv", index=False)
        del F

if __name__ == "__main__":
    main()
