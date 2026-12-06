"""Calibration of the pool-bootstrap intervals for the ordering-error statistics (2026-12-06; METHODOLOGY 2.18a).
Parametric simulation calibrated to the Llama TRAIN tables; synthetic outcomes only (no held-out pool is read).

Generator. Per pool and type pair: D_obs = true + sd * z, with sd = the pair's SD of D_obs across the 50 TRAIN pools and
the real missingness pattern; true = the TRAIN mean table rescaled so its mean square equals the fold-respecting
estimate of the squared ordering effect (all pairs). Predictors forecast a fixed share of every effect:
text = aT * true, probe = aH * true (plus small per-pool noise), so the "relative" advantage is constant by design.
  realistic   aT = 0.10, aH = 0.62 (text captures about a fifth, probe about 0.85 of the effect, as on TRAIN)
  null        aT = aH = 0.35 (no advantage on any pair: correlation estimand about 0)

Estimators and bootstraps checked:
  FR    fold-respecting (bf_order_folds.py, production code), 50 pools in five folds; multiplicity-weighted bootstrap
  K10   frozen four-group estimator with a FIXED predictor (held-out situation), 22 pools; its bootstrap as frozen
        (duplicated pools can fall into different groups of one product), and a multiplicity-weighted alternative
Estimand = the estimator's expectation at that number of pools (mean over independent synthetic data sets).
Intervals: percentile; basic (2 est - quantiles); percentile recentred on the point estimate (shifted by est - median).
  PYTHONPATH=src:pilots/behaviour_factors .venv/bin/python pilots/behaviour_factors/bf_order_boot_calibration.py
Writes tables/strength_order_boot_calibration.csv
"""
import os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["MIFE_K10_SPLIT"] = "train"
os.environ.pop("MIFE_BF_LOGODDS", None)
ns = {"__file__": str(HERE / "bf_strength_order.py"), "__name__": "bf_strength_order_tables"}
exec((HERE / "bf_strength_order.py").read_text().split("def one_split")[0], ns)
import numpy as np, pandas as pd
from scipy.stats import rankdata
import bf_order_folds as OF
from mife.k10paper import kdata

L, T, MINP = ns["L"], ns["T"], ns["MINP"]
NDATA = int(os.environ.get("MIFE_CAL_NDATA", "100"))
NBOOT = int(os.environ.get("MIFE_CAL_NBOOT", "120"))
NTRUTH = int(os.environ.get("MIFE_CAL_NTRUTH", "200"))
SEED = 20261206
fog = kdata.fold_of_group()
fold50 = np.array([int(fog[g]) for g in sorted(fog)])

tb = ns["pool_tables"]("llama")
D = tb["D_obs"]
npair = np.minimum(np.isfinite(tb["P"]).sum(0), np.isfinite(D).sum(0))
keep = (npair >= MINP) & ~np.eye(T, dtype=bool)
miss = ~np.isfinite(D)
with np.errstate(all="ignore"):
    m = np.nanmean(D, 0); sd = np.nanstd(D, 0, ddof=1)
sd = np.where(np.isfinite(sd), sd, np.nanmedian(sd[keep]))
m = np.where(np.isfinite(m), m, 0.0)
fs = pd.read_csv(L.TB / "strength_order_foldsafe_train.csv") if (L.TB / "strength_order_foldsafe_train.csv").exists() else None
target_ms = (fs.query("generator=='llama' and scope=='all pairs' and quantity=='all pairs: ordering effect, mean square x1e4'").est.iloc[0] / 1e4
             if fs is not None else np.mean((m[keep]) ** 2) * 0.6)
TRUE = m * np.sqrt(target_ms / np.mean(m[keep] ** 2))
SCEN = {"realistic": (0.10, 0.62), "null": (0.35, 0.35)}
Q_FR = ["spearman ordering vs probe advantage on ordering", "spearman ordering vs probe advantage, within target",
        "strong third of ordering sensitivity: share of the ordering effect captured by probe",
        "thirds of ordering sensitivity: relative advantage (share of effect), strong minus middle"]


def synth(rng, aT, aH, npools, rows=None):
    rows = np.arange(50) if rows is None else rows
    z = rng.standard_normal((npools, T, T))
    obs = TRUE[None] + sd[None] * z
    obs[miss[rows[:npools]]] = np.nan
    e = 0.002 * rng.standard_normal((2, npools, T, T))
    return {"D_obs": obs, "D_B2": aT * TRUE[None] + e[0], "D_H2": aH * TRUE[None] + e[1]}


# ---------------------------------------------------------------- K10 frozen four-group statistic (R3 analogue, all pairs)
def k10_stat(t, pools, rng, nsplit, weight=None):
    """As bf_strength_order.stats: 'spearman ordering vs probe advantage on ordering' and its within-target version.
    weight None: the frozen bootstrap (pools = resampled index list, duplicates may fall in different groups).
    weight given: distinct pools carry their multiplicity and each lies in one group only."""
    acc = {"r": [], "rw": []}
    for _ in range(nsplit):
        idx = pools if weight is None else np.nonzero(weight > 0)[0]
        w = np.ones(len(idx)) if weight is None else weight[idx]
        grp = np.empty(len(idx), int); grp[rng.permutation(len(idx))] = np.arange(len(idx)) % 4
        g = lambda nm, j: OF.wmean(t[nm][idx[grp == j]], w[grp == j])
        o = [g("D_obs", j) for j in range(4)]
        SD12 = o[0] * o[1]
        err = lambda p: (o[2] - g(p, 2)) * (o[3] - g(p, 3))
        adv = err("D_B2") - err("D_H2")
        k = keep & np.isfinite(SD12) & np.isfinite(adv)
        tg = np.nonzero(k)[0]
        acc["r"].append(np.corrcoef(rankdata(SD12[k]), rankdata(adv[k]))[0, 1])
        acc["rw"].append(np.corrcoef(OF._rk_within(SD12[k], tg), OF._rk_within(adv[k], tg))[0, 1])
    return {"spearman ordering vs probe advantage on ordering": np.mean(acc["r"]),
            "spearman ordering vs probe advantage, within target": np.mean(acc["rw"])}


def fr_stat(t, rng, nsplit, weight=None):
    r = OF.summarise(OF.fold_tables(t, fold50, rng, nsplit, keep, weight=weight), keep)
    return {q: r.get(q, np.nan) for q in Q_FR}


def intervals(est, b):
    b = b[np.isfinite(b)]
    lo, hi, med = np.percentile(b, 2.5), np.percentile(b, 97.5), np.median(b)
    return {"percentile": (lo, hi), "basic": (2 * est - hi, 2 * est - lo), "recentred percentile": (lo + est - med, hi + est - med)}, b


rows = []
rng = np.random.default_rng(SEED)
rows22 = np.sort(rng.choice(50, 22, replace=False))
t0 = time.time()
for scen, (aT, aH) in SCEN.items():
    for est_name in ("FR", "K10"):
        npools = 50 if est_name == "FR" else 22
        stat = (lambda t, r_, w=None: fr_stat(t, r_, 30, w)) if est_name == "FR" else (lambda t, r_, w=None: k10_stat(t, np.arange(npools), r_, 40, w))
        truth = [stat(synth(rng, aT, aH, npools, rows22 if npools == 22 else None), rng) for _ in range(NTRUTH)]
        qs = list(truth[0])
        tv = {q: np.nanmean([x[q] for x in truth]) for q in qs}
        tsd = {q: np.nanstd([x[q] for x in truth]) for q in qs}
        boots = ["weighted"] if est_name == "FR" else ["frozen (duplicates across groups)", "weighted"]
        cov = {(bt, q, it): [] for bt in boots for q in qs for it in ("percentile", "basic", "recentred percentile")}
        shift, width, rej = {(bt, q): [] for bt in boots for q in qs}, {(bt, q): [] for bt in boots for q in qs}, {(bt, q): [] for bt in boots for q in qs}
        for i in range(NDATA):
            t = synth(rng, aT, aH, npools, rows22 if npools == 22 else None)
            est = stat(t, rng) if est_name == "FR" else k10_stat(t, np.arange(npools), rng, 40)
            for bt in boots:
                B = []
                for _ in range(NBOOT):
                    if bt.startswith("frozen"):
                        B.append(k10_stat(t, rng.integers(0, npools, npools), rng, 20))
                    else:
                        w = np.bincount(rng.integers(0, npools, npools), minlength=npools).astype(float)
                        B.append(fr_stat(t, rng, 10, w) if est_name == "FR" else k10_stat(t, None, rng, 20, w))
                for q in qs:
                    iv, b = intervals(est[q], np.array([x[q] for x in B], float))
                    for it, (lo, hi) in iv.items():
                        cov[(bt, q, it)].append(lo <= tv[q] <= hi)
                    shift[(bt, q)].append((np.mean(b) - est[q]) / max(tsd[q], 1e-12))
                    width[(bt, q)].append((iv["percentile"][1] - iv["percentile"][0]) / (2 * 1.96 * max(tsd[q], 1e-12)))
                    rej[(bt, q)].append(np.mean(b <= 0) < 0.05)
            if i % 10 == 9:
                print(scen, est_name, i + 1, f"{time.time() - t0:.0f}s", flush=True)
        for bt in boots:
            for q in qs:
                base = dict(scenario=scen, estimator=est_name, n_pools=npools, bootstrap=bt, quantity=q, estimand=tv[q], sampling_sd=tsd[q],
                            boot_mean_minus_est_in_sd=np.mean(shift[(bt, q)]), percentile_width_over_ideal=np.mean(width[(bt, q)]),
                            one_sided_p_lt_005_rate=np.mean(rej[(bt, q)]), n_datasets=NDATA, n_boot=NBOOT)
                for it in ("percentile", "basic", "recentred percentile"):
                    rows.append({**base, "interval": it, "coverage_95": np.mean(cov[(bt, q, it)])})
        pd.DataFrame(rows).to_csv(L.TB / "strength_order_boot_calibration.csv", index=False)
r = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 60)
print(r.pivot_table(index=["scenario", "estimator", "bootstrap", "quantity"], columns="interval", values="coverage_95").round(3).to_string())
print(r.drop_duplicates(["scenario", "estimator", "bootstrap", "quantity"])[["scenario", "estimator", "bootstrap", "quantity", "estimand", "sampling_sd",
      "boot_mean_minus_est_in_sd", "percentile_width_over_ideal", "one_sided_p_lt_005_rate"]].round(3).to_string())
