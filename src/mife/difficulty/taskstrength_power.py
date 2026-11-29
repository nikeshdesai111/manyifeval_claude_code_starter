"""Free power check for the task-strength test (no API calls): parametric simulation on round-4 responses.

Basis: round-4 responses on the 7 test slots (v1 tasks) at the 14 medium rule values (8,820 rows).
For each mechanism: fit a null logit (rule FE + model FE + seed FE + z(prompt tokens) + z(response tokens)) and
simulate outcomes from it. Prompt tokens are replaced by length-matched values (each seed x mechanism mean plus the
observed within-level noise), mimicking task_levels_v2's +-10% band. An effect of `delta` pp is injected on hard
rows (logit shift solved so the hard-minus-easy AME is delta), optionally with seed-level heterogeneity.
Each simulated dataset is judged by the pre-registered rule (taskstrength.evaluate with n_boot resamples).
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import taskstrength as TS

BASIS = "data/difficulty/pilot/taskstrength_power_basis.parquet"


def _null_probs(df: pd.DataFrame) -> np.ndarray:
    X, _ = TS.design(df.assign(tlev="easy"))                     # no level terms
    S = np.column_stack([(df.seed == s).to_numpy(float) for s in sorted(df.seed.unique())[1:]])
    Xs = np.column_stack([X, S])
    b = TS.fit_logit(Xs, df.viol.to_numpy(float))
    return Xs @ b                                                 # linear predictor


def _shift_for(eta: np.ndarray, hard: np.ndarray, delta: float) -> float:
    if delta == 0:
        return 0.0
    f = lambda d: np.mean(1 / (1 + np.exp(-(eta[hard] + d))) - 1 / (1 + np.exp(-eta[hard]))) - delta
    return brentq(f, -5, 5)


def _one(args):
    df, eta, shift, tau_logit, i, n_boot = args
    rng = np.random.default_rng(1000 + i)
    seeds = sorted(df.seed.unique())
    slope = {s: shift + rng.normal(0, tau_logit) for s in seeds}
    e = eta + np.where(df.tlev == "hard", df.seed.map(slope).to_numpy(float), 0.0)
    y = (rng.random(len(df)) < 1 / (1 + np.exp(-e))).astype(float)
    r = TS.evaluate(df.assign(viol=y), n_boot=n_boot, seed=i)
    return r["ame"], r["ci90"][0], r["passes"]


def run(mech: str, delta: float, tau_pp: float, n_sim: int, n_boot: int, procs: int = 10) -> dict:
    df = pd.read_parquet(BASIS)
    df = df[df.mech == mech].reset_index(drop=True)
    # length-matched prompts (v2-like): seed x mechanism mean + observed within-cell noise
    m = df.groupby(["seed", "model_key"]).prompt_tokens.transform("mean")
    noise = df.prompt_tokens - df.groupby(["seed", "model_key", "tlev"]).prompt_tokens.transform("mean")
    df["prompt_tokens"] = m + noise
    eta = _null_probs(df)
    hard = (df.tlev == "hard").to_numpy()
    shift = _shift_for(eta, hard, delta)
    tau_logit = _shift_for(eta, hard, tau_pp) if tau_pp else 0.0
    with Pool(procs) as pool:
        res = pool.map(_one, [(df, eta, shift, tau_logit, i, n_boot) for i in range(n_sim)])
    a = np.array(res, dtype=float)
    return {"mech": mech, "true_pp": 100 * delta, "seed_sd_pp": 100 * tau_pp, "n_sim": n_sim, "n_boot": n_boot,
            "pass_rate": float(a[:, 2].mean()), "mean_ame_pp": float(100 * a[:, 0].mean()),
            "sd_ame_pp": float(100 * a[:, 0].std(ddof=1)), "ci_lo_above_0": float((a[:, 1] > 0).mean())}


if __name__ == "__main__":
    n_sim, n_boot = int(sys.argv[1]), int(sys.argv[2])
    out = []
    for mech in ("dis", "rea"):
        for delta, tau in ((0.0, 0.0), (0.05, 0.0), (0.05, 0.025)):
            r = run(mech, delta, tau, n_sim, n_boot)
            print(json.dumps(r), flush=True)
            out.append(r)
    pd.DataFrame(out).to_json("results/difficulty/taskstrength_power.json", orient="records", indent=1)
