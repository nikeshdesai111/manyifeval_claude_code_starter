"""Where does the probe's advantage on position, appending and companions sit: in the TASK-AVERAGED effect of a
contextual change, or in how that effect DIFFERS BY TASK?  (TRAIN out of fold only, exploratory; no fitting.)

Every registered matched contrast exists for the three tasks of its pool with identical lists (a "triplet", as in
explain_b1.py). For the observed shift y and a predictor's predicted shift x, with the registered weights w:
  task-averaged part   the weighted triplet mean (ybar_t, xbar_t)
  task-dependent part  the deviation from it (y - ybar_t, x - xbar_t)
Squared error splits exactly:  sum w (y - x)^2 = sum_t W_t (ybar_t - xbar_t)^2 + sum w ((y - ybar_t) - (x - xbar_t))^2,
and the sampling noise splits the same way, so for each component
  noise-free error = error - noise,   advantage = error(text) - error(probe)   (the noise cancels in the advantage).
Reported x1e3 on the probability-shift scale, for the registered pair (B2, H2) and the table-augmented pair (B2+T,
H2+T) on IDENTICAL contrasts: total / task-averaged / task-dependent advantage, the task-dependent share, the part of
each component's advantage that the structure table closes, each predictor's captured share of each component's
noise-free variation, and the size of each component. The additive identity is also checked against a direct
computation (tables/explain_b3_reconciliation_train.csv). Pool bootstrap 10,000 draws, seed 20261203.
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_b3.py
Writes tables/explain_b3_train.csv
"""
import gc, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import encompassing as ENC
import explain_ref_eval as RE
import explain_convfilter as CF
from explain_b1 import strip
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
from mife.k10paper.paths import OUT as KOUT
assert SPLIT == "train", "TRAIN only"
PREDS = ["B2", "H2", "B2+T", "H2+T"]
PAIRS = {"reg": ("B2", "H2"), "tbl": ("B2+T", "H2+T")}


class Engine(ENC.Engine):
    run = RE.Engine.run

    def solve(self, m):
        """Recomputes the sums of ENC.Engine.solve and returns the component quantities (cells = triplets)."""
        base = super().solve(m)
        tot = m @ self.lin
        S = {n: tot[:, i] for n, i in self.k.items()}
        W = S["w"]
        dm = lambda a, b: m @ self.lin_dm[(a, b)]
        Vraw = S["wV"] / W
        Vin = (S["wV"] - m @ self.lin_w2V_over_w) / W
        yy_in = S["wyy"] - dm("wy", "wy")
        sig = {"total": S["wyy"] / W - Vraw, "dep": yy_in / W - Vin}
        sig["avg"] = sig["total"] - sig["dep"]
        out = {f"signal_{c}_x1e3": 1e3 * v for c, v in sig.items()}
        out["signal_share_dep"] = sig["dep"] / sig["total"]
        mt = {}
        for p in PREDS:
            raw = (S["wyy"] - 2 * S[f"wxy_{p}"] + S[f"wxx_{p}"]) / W
            inn = (yy_in - 2 * (S[f"wxy_{p}"] - dm(f"wx_{p}", "wy")) + (S[f"wxx_{p}"] - dm(f"wx_{p}", f"wx_{p}"))) / W
            mt[p] = {"total": raw - Vraw, "dep": inn - Vin, "avg": (raw - inn) - (Vraw - Vin)}
            for c in ("total", "avg", "dep"):
                out[f"captured_{c}|{p}"] = 1 - mt[p][c] / sig[c]
        adv = {}
        for nm, (a, b) in PAIRS.items():
            for c in ("total", "avg", "dep"):
                adv[(nm, c)] = mt[a][c] - mt[b][c]
                out[f"advantage_{c}_x1e3|{nm}"] = 1e3 * adv[(nm, c)]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"advantage_share_dep|{nm}"] = adv[(nm, "dep")] / adv[(nm, "total")]
                out[f"advantage_share_avg|{nm}"] = adv[(nm, "avg")] / adv[(nm, "total")]
        for c in ("total", "avg", "dep"):
            out[f"closed_by_table_{c}_x1e3"] = 1e3 * (adv[("reg", c)] - adv[("tbl", c)])
            out[f"text_gain_from_table_{c}_x1e3"] = 1e3 * (mt["B2"][c] - mt["B2+T"][c])
            out[f"probe_gain_from_table_{c}_x1e3"] = 1e3 * (mt["H2"][c] - mt["H2+T"][c])
        return out


def direct(D):
    """Direct computation of the three advantages from the rows (no engine), for the reconciliation check."""
    w = D.w.values
    t = pd.factorize(D.triplet)[0]
    Wt = np.bincount(t, w)
    mean = lambda v: (np.bincount(t, w * v) / Wt)[t]
    y = D.y.values
    res = {}
    for nm, (a, b) in PAIRS.items():
        xa, xb = D[f"x_{a}"].values, D[f"x_{b}"].values
        tot = (w * ((y - xa) ** 2 - (y - xb) ** 2)).sum() / w.sum()
        ya, ma, mb = mean(y), mean(xa), mean(xb)
        avg = (w * ((ya - ma) ** 2 - (ya - mb) ** 2)).sum() / w.sum()
        dep = (w * (((y - ya) - (xa - ma)) ** 2 - ((y - ya) - (xb - mb)) ** 2)).sum() / w.sum()
        res[nm] = (tot, avg, dep)
    return res


def main():
    orig = common.data
    rows, rec = [], []
    for gen in common.GENS:
        d = orig(gen)
        for n in ("B2+T", "H2+T"):
            x = pd.read_parquet(KOUT / "explain" / "predictions" / gen / f"{n}.parquet", columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": n})
            d = d.merge(x, on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")
            assert d[n].notna().all()
        ENC.PREDS, ENC.COMPS = PREDS, []
        common.data = lambda g, _d=d: _d
        F = ENC.build(gen)
        common.data = orig
        del d; gc.collect()
        for factor in ("position", "append", "companion"):
            D = CF.drop(F[factor][0], gen).copy()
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
            eng = Engine(D, ["triplet"], sorted(D.group_id.unique()))
            assert eng.n_multi == 0, "a triplet spans pools"
            r = eng.run(b=ENC.B)
            r.insert(0, "n_triplets", int(n.eq(3).sum())); r.insert(0, "factor", factor); r.insert(0, "generator", gen); r.insert(0, "split", "train")
            rows.append(r)
            q = r.set_index("quantity").est
            dd = direct(D)
            for nm in PAIRS:
                e = [q[f"advantage_{c}_x1e3|{nm}"] / 1e3 for c in ("total", "avg", "dep")]
                rec.append(dict(split="train", generator=gen, factor=factor, pair=nm, total=dd[nm][0], task_averaged=dd[nm][1], task_dependent=dd[nm][2],
                                sum_minus_total=dd[nm][1] + dd[nm][2] - dd[nm][0], engine_minus_direct_max=max(abs(e[i] - dd[nm][i]) for i in range(3))))
            print(gen, factor, {nm: tuple(round(q[f"advantage_{c}_x1e3|{nm}"], 3) for c in ("total", "avg", "dep")) for nm in PAIRS},
                  "signal dep share", round(q["signal_share_dep"], 3), flush=True)
            del eng, D; gc.collect()
            pd.concat(rows, ignore_index=True).to_csv(HERE / "tables" / f"explain_b3_train{CF.SFX}.csv", index=False)
            pd.DataFrame(rec).to_csv(HERE / "tables" / f"explain_b3_reconciliation_train{CF.SFX}.csv", index=False)
        del F; gc.collect()


if __name__ == "__main__":
    main()
