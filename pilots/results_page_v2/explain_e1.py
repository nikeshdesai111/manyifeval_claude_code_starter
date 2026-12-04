"""E1 / E3 analysis of PRESPEC_explain_gain (DRAFT on TRAIN; frozen before TEST): the explanation ladder.

Run (TRAIN only until the spec is frozen), from the starter checkout, after explain_fit.py:
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_e1.py
Writes tables/explain_e1_{split}.csv (factor shifts) and tables/explain_e1_nll_{split}.csv (Evaluation 1 NLL).

Uses the encompassing engine unchanged (contrasts, weights, noise variance, cells, paired pool bootstrap with 10,000
draws) with a different predictor list: REF_structure, T, B2, B2+T, H2, H2+T and XH2_<source>. Rungs whose predictions
are not on disk yet are skipped. Added quantity: closing share = 1 - gain(B2+T -> H2+T) / gain(B2 -> H2) in R2_true.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encompassing as ENC  # noqa: E402

OUT = Path(__file__).resolve().parent / "tables"
ALL_GENS = ("llama", "gemma2b", "gemma9b")
NEW = ["T", "B2+T", "H2+T"]
import os
PDIR = "predictions" if os.environ.get("MIFE_K10_SPLIT", "train") == "train" else "predictions_test"  # held-out: all-TRAIN fits (explain_fit_test.py)


def guard(split):
    import hashlib
    if split != "test":
        return
    here = Path(__file__).resolve().parent
    spec, sha = here / "PRESPEC_table_baseline_ADDENDUM.md", here / "PRESPEC_table_baseline_ADDENDUM.sha256"
    if not (spec.exists() and sha.exists()) or hashlib.sha256(spec.read_bytes()).hexdigest() != sha.read_text().split()[0]:
        raise SystemExit("TEST refused: PRESPEC_table_baseline_ADDENDUM.md is not hashed or has changed")


def patch_data(avail: dict):
    from mife.k10paper.ev import common
    from mife.k10paper.paths import OUT as KOUT
    orig = common.data

    def data(gen):
        d = orig(gen)
        for name in avail[gen]:
            x = pd.read_parquet(KOUT / "explain" / PDIR / gen / f"{name}.parquet",
                                columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": name})
            d = d.merge(x, on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")
            assert d[name].notna().all(), (gen, name)
        return d
    common.data = data
    return orig


class Engine(ENC.Engine):
    def solve(self, m):
        out = super().solve(m)
        if "r2true_within_gain_#T" in out:
            for v in ("within", "raw"):
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[f"closing_share_{v}"] = 1 - out[f"r2true_{v}_gain_#T"] / out[f"r2true_{v}_gain_#2"]
        return out


def nll_table(gen, d, preds, split):
    """Pooled NLL per completion for each rung, and its difference from B2 and from H2, pool bootstrap."""
    eps = 1e-12
    pools = sorted(d.group_id.unique())
    gi = d.group_id.map({g: i for i, g in enumerate(pools)}).values
    n = np.bincount(gi, weights=d.n.values, minlength=len(pools))
    S = {}
    for p in preds:
        q = np.clip(d[p].values, eps, 1 - eps)
        S[p] = np.bincount(gi, weights=-(d.v.values * np.log(q) + (d.n.values - d.v.values) * np.log(1 - q)), minlength=len(pools))
    rng = np.random.default_rng(ENC.SEED)
    idx = rng.integers(0, len(pools), size=(ENC.B, len(pools)))
    M = np.zeros((ENC.B, len(pools)))
    np.add.at(M, (np.repeat(np.arange(ENC.B), len(pools)), idx.ravel()), 1.0)
    N = M @ n
    rows = []
    for p in preds:
        for ref in (None, "B2", "H2", "B2+T"):
            if ref == p or (ref and ref not in S):
                continue
            pt = S[p].sum() / n.sum() - (S[ref].sum() / n.sum() if ref else 0)
            bt = (M @ S[p]) / N - ((M @ S[ref]) / N if ref else 0)
            rows.append({"split": split, "generator": gen, "predictor": p, "minus": ref or "", "nll": float(pt),
                         "lo": float(np.quantile(bt, 0.025)), "hi": float(np.quantile(bt, 0.975))})
    return rows


def main():
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    from mife.k10paper.paths import OUT as KOUT
    guard(SPLIT)
    avail = {}
    for g in GENS:
        cand = NEW + [f"XH2_{s}" for s in ALL_GENS if s != g]
        avail[g] = [c for c in cand if (KOUT / "explain" / PDIR / g / f"{c}.parquet").exists()]
        print(g, "rungs on disk:", avail[g], flush=True)
    patch_data(avail)
    ENC.Engine = Engine
    rows, nrows = [], []
    for gen in GENS:
        a = avail[gen]
        preds = ["REF_structure"] + (["T"] if "T" in a else []) + ["B2"] + (["B2+T"] if "B2+T" in a else []) + ["H2"] \
            + (["H2+T"] if "H2+T" in a else []) + [x for x in a if x.startswith("XH2_")]
        comps = [("#2", "B2", "H2"), ("#S", "REF_structure", "B2")]
        if "T" in a:
            comps += [("#ST", "REF_structure", "T"), ("#TB", "T", "B2")]
        if "B2+T" in a and "H2+T" in a:
            comps += [("#T", "B2+T", "H2+T")]
        for x in a:
            if x.startswith("XH2_"):
                comps += [(f"#own_{x[4:]}", x, "H2"), (f"#x_{x[4:]}", "B2", x)]
        ENC.PREDS, ENC.COMPS = preds, comps
        F = ENC.build(gen)
        from mife.k10paper.ev import common
        d = common.data(gen)
        nrows += nll_table(gen, d, preds, SPLIT)
        del d
        for factor, (D, ctl) in F.items():
            D = D.copy()
            D["risk_decile"] = pd.qcut(D.risk, 10, labels=False, duplicates="drop")
            groups = sorted(D.group_id.unique())
            for name, cells in [("type", ctl["type"]), ("type_risk", ctl["type"] + ["risk_decile"])]:
                eng = Engine(D, cells, groups)
                r = eng.run()
                r.insert(0, "control", name)
                r.insert(0, "factor", factor)
                r.insert(0, "generator", gen)
                r.insert(0, "split", SPLIT)
                rows.append(r)
                q = r.set_index("quantity").est
                print(gen, factor, name, {p: round(q[f"r2true_within_{p}"], 3) for p in preds},
                      "closing", round(q.get("closing_share_within", np.nan), 3), flush=True)
        pd.concat(rows, ignore_index=True).to_csv(OUT / f"explain_e1_{SPLIT}.csv", index=False)
        pd.DataFrame(nrows).to_csv(OUT / f"explain_e1_nll_{SPLIT}.csv", index=False)


if __name__ == "__main__":
    main()
