"""Verification of the 2026-12-06 correction (METHODOLOGY 2.18a): the frozen four-group estimator and the fold-respecting
estimator measure the SAME quantity (mean squared type-level error of each predictor's ordering forecast, and the mean
squared ordering effect, all eligible pairs, ratio of sums), so they must agree when predictions contain no outcome of
the scored pools and disagree (four-group lower) when they do.
  TRAIN    out-of-fold predictions: the four-group products cross CV folds  -> expected to be biased downward
  held-out predictions of the frozen 50-pool fits: no held-out outcome in any prediction -> expected to agree.
           Pseudo-folds (22 pools in five random folds, fixed seed) are only a way of forming disjoint halves here.
The four-group functions are executed from the frozen bf_strength_order.py (not modified). Held-out reads go through the
frozen specification's guard (PRESPEC_strength_order hash). This is a verification, not a registered statistic.
  MIFE_K10_SPLIT=train|test PYTHONPATH=src:pilots/behaviour_factors .venv/bin/python pilots/behaviour_factors/bf_strength_order_estimator_check.py
Writes tables/strength_order_estimator_check_<split>.csv
"""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SPLIT = os.environ.get("MIFE_K10_SPLIT", "train")
os.environ.pop("MIFE_BF_LOGODDS", None); os.environ["MIFE_EXPLAIN_LISTS"] = "all"
ns = {"__file__": str(HERE / "bf_strength_order.py"), "__name__": "bf_strength_order_tables"}
exec((HERE / "bf_strength_order.py").read_text().split("\nrows, pairs = [], []")[0], ns)   # guard runs here for held-out
import numpy as np, pandas as pd
import bf_order_folds as OF

L, NP, T, MINP = ns["L"], ns["NP"], ns["T"], ns["MINP"]
NSPLIT, NBOOT, NASSIGN = 200, 200, 20
rng = np.random.default_rng(20261206)
if SPLIT == "train":
    from mife.k10paper import kdata
    fog = kdata.fold_of_group(); fold = np.array([int(fog[g]) for g in sorted(fog)])
else:
    fold = np.empty(NP, int); fold[rng.permutation(NP)] = np.arange(NP) % 5


def four_group(tb, keep, weight=None, nsplit=NSPLIT):
    """Mean over eligible pairs of the frozen four-group products (effect from groups 3/4, errors from groups 3/4).
    weight: multiplicity bootstrap (each distinct pool in one group only)."""
    idx = np.arange(NP) if weight is None else np.nonzero(weight > 0)[0]
    w = np.ones(len(idx)) if weight is None else weight[idx]
    acc = []
    for _ in range(nsplit):
        grp = np.empty(len(idx), int); grp[rng.permutation(len(idx))] = np.arange(len(idx)) % 4
        if weight is None:
            sub = {k: v[idx] for k, v in tb.items()}
            SP, SD34, SD12, eT, eH = ns["one_split"](sub, grp, keep)          # the frozen function itself
        else:
            g = lambda nm, j: OF.wmean(tb[nm][idx[grp == j]], w[grp == j])
            o2, o3 = g("D_obs", 2), g("D_obs", 3)
            SD34 = o2 * o3
            eT = (o2 - g("D_B2", 2)) * (o3 - g("D_B2", 3)); eH = (o2 - g("D_H2", 2)) * (o3 - g("D_H2", 3))
        k = keep & np.isfinite(SD34) & np.isfinite(eT) & np.isfinite(eH)
        acc.append([SD34[k].mean(), eT[k].mean(), eH[k].mean()])
    return 1e4 * np.mean(acc, 0)


def fold_resp(tb, keep, weight=None, nsplit=100):
    """TRAIN: the real CV folds. Held-out: the fold assignment is arbitrary, so average over NASSIGN random assignments."""
    out = []
    for a in range(1 if SPLIT == "train" else NASSIGN):
        fo = fold
        if SPLIT != "train":
            fo = np.empty(NP, int); fo[rng.permutation(NP)] = np.arange(NP) % 5
        r = OF.summarise(OF.fold_tables({k: tb[k] for k in ("D_obs", "D_B2", "D_H2")}, fo, rng, max(nsplit // (1 if SPLIT == "train" else NASSIGN // 2), 4), keep, weight=weight), keep, min_pairs=1)
        out.append([r["all pairs: ordering effect, mean square x1e4"], r["all pairs: text error on ordering, mean square x1e4"],
                    r["all pairs: probe error on ordering, mean square x1e4"]])
    return np.mean(out, 0)


rows = []
names = ["ordering effect, mean square x1e4", "text error on ordering, mean square x1e4", "probe error on ordering, mean square x1e4"]
for gen in L.GENS:
    tb = ns["pool_tables"](gen)
    npair = np.minimum(np.isfinite(tb["P"]).sum(0), np.isfinite(tb["D_obs"]).sum(0))
    keep = (npair >= MINP) & ~np.eye(T, dtype=bool)
    a, b = four_group(tb, keep), fold_resp(tb, keep)
    B = []
    for _ in range(NBOOT):
        w = np.bincount(rng.integers(0, NP, NP), minlength=NP).astype(float)
        B.append(np.r_[four_group(tb, keep, w, 20), fold_resp(tb, keep, w, 20)])
    B = np.array(B)
    for i, nm in enumerate(names):
        d = B[:, 3 + i] - B[:, i]
        rows.append(dict(split=SPLIT, generator=gen, quantity=nm, four_group=a[i], fold_respecting=b[i], difference=b[i] - a[i],
                         diff_basic_lo=2 * (b[i] - a[i]) - np.percentile(d, 97.5), diff_basic_hi=2 * (b[i] - a[i]) - np.percentile(d, 2.5),
                         diff_boot_sd=d.std(), n_pairs=int(keep.sum())))
    print(gen, "done", flush=True)
r = pd.DataFrame(rows)
r.to_csv(L.TB / f"strength_order_estimator_check_{SPLIT}.csv", index=False)
pd.set_option("display.width", 220)
print(r.round(3).to_string())
