"""Correction of 2026-12-06 to the TRAIN strength-versus-ordering analysis (C2.31): every quantity that involves a
predictor's ordering forecast is recomputed with the fold-respecting estimator of bf_order_folds.py. TRAIN only.

bf_strength_order.py is frozen with PRESPEC_strength_order (hashed) and is NOT modified: this script executes only its
table-building part (everything before `def one_split`) and leaves its outputs (tables/strength_order_train*.csv) in
place as the original record. Quantities that use observed rates only (strength against ordering, ordering effect by
strength third) are not affected by the correction and are not recomputed here.
  PYTHONPATH=src:pilots/behaviour_factors .venv/bin/python pilots/behaviour_factors/bf_strength_order_folds.py
  MIFE_BF_LOGODDS=1 ...                                   (log-odds sensitivity)
Writes tables/strength_order_foldsafe_train[_logodds].csv
"""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MIFE_K10_SPLIT", "train")
assert os.environ["MIFE_K10_SPLIT"] == "train", "TRAIN only: held-out pools keep the frozen four-group estimator"
ns = {"__file__": str(HERE / "bf_strength_order.py"), "__name__": "bf_strength_order_tables"}
exec((HERE / "bf_strength_order.py").read_text().split("def one_split")[0], ns)
import numpy as np, pandas as pd
import bf_order_folds as OF
from mife.k10paper import kdata

L, pool_tables, MINP, COREP, T, Q, SFX = ns["L"], ns["pool_tables"], ns["MINP"], ns["COREP"], ns["T"], ns["Q"], ns["SFX"]
NBOOT = int(os.environ.get("MIFE_BF_NBOOT", "300"))
fog = kdata.fold_of_group()
pools = sorted(fog)                                  # pool index = factorize(group_id, sort=True), as in bf_lib.load
fold = np.array([int(fog[g]) for g in pools])
assert len(pools) == ns["NP"] == 50

rows = []
for gen in L.GENS:
    d = L.load(gen)
    assert sorted(d.group_id.unique()) == pools
    tb = pool_tables(gen)
    tb = {k: tb[k] for k in ("P", "D_obs", "D_B2", "D_H2")}
    npair = np.minimum(np.isfinite(tb["P"]).sum(0), np.isfinite(tb["D_obs"]).sum(0))     # as bf_strength_order
    keep0 = (npair >= MINP) & ~np.eye(T, dtype=bool)
    core = np.isfinite(tb["D_obs"]).sum(0) >= COREP
    notq = np.ones((T, T), bool); notq[Q] = False
    notq2 = notq.copy(); notq2[:, Q] = False
    scopes = {"all pairs": keep0, "without quotation targets": keep0 & notq, "without quotation on either side": keep0 & notq2,
              "pairs present in 45+ pools": keep0 & core}
    for r in OF.run(tb, fold, scopes, nboot=NBOOT):
        rows.append({"split": "train", "estimator": "fold-respecting (2026-12-06 correction)", "generator": gen, **r})
    print(gen, "done", flush=True)
r = pd.DataFrame(rows)
# recentred percentile interval (METHODOLOGY 2.18a): the weighted bootstrap's distribution is shifted against the point
# estimate (fewer distinct pools per replicate); shifting the percentile interval by est - median restores coverage
r["lo_recentred"], r["hi_recentred"] = r.lo + r.est - r.boot_median, r.hi + r.est - r.boot_median
r.to_csv(L.TB / f"strength_order_foldsafe_train{SFX}.csv", index=False)
r["v"] = r.est.round(3).astype(str) + " [" + r.lo.round(3).astype(str) + ", " + r.hi.round(3).astype(str) + "]"
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 90)
print(r.pivot(index=["scope", "quantity"], columns="generator", values="v")[L.GENS].to_string())
