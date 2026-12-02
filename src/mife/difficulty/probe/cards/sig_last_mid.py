"""Pooled significance of last - middle (and first - middle, for reference), exactly as sigtests.position does for the
other three position contrasts: equal weight per k (k = 3..10), pool bootstrap interval (10,000 draws, seed
20261203) and a sign-flip permutation test on the pool-level k-averaged values (100,000 flips). Holm-adjusted across
the 3 generators within each contrast. Exploratory (chosen after TEST was read; see docs/handoff/SESSION_LOG_new_account.md).

Needs the verification data, so it runs on the Mac only. Run it twice: TRAIN (20 pools) confirms the contrast was not
picked because of TEST; TEST (12 pools, after its prespec) gives the reported numbers.
  cd ~/Documents/manyifeval_difficulty   (difficulty build; TEST only after its prespec)
  MIFE_DPROBE_SPLIT=train MIFE_DPROBE_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python -m mife.difficulty.probe.cards.sig_last_mid
  MIFE_DPROBE_SPLIT=test  MIFE_DPROBE_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python -m mife.difficulty.probe.cards.sig_last_mid
Writes results/difficulty/probe/cards/sig_position_last_mid_{train,test}.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mife.difficulty.probe.ev.common import GENS
from mife.difficulty.probe.ev.paths import SPLIT
from mife.difficulty.probe.ev.position2 import cells, contrasts
from mife.difficulty.probe.ev.sigtests import boot_macro, holm, pool_matrix, signflip
from mife.difficulty.probe.ev.stats import Boot

from mife.difficulty.probe.ev.paths import EVAL_DIR as _EV  # noqa: E402
OUT = _EV / "cards"


def run(split_label=""):
    rows = []
    for gen in GENS:
        c = cells(gen)
        groups = sorted(c.group_id.unique())
        boot = Boot(groups)
        _, C, _ = contrasts(c)
        for name in ("last_mid", "first_mid"):
            tab = pool_matrix(C, name, ["k"], ["task_key", "ctx"], groups)
            est, b = boot_macro(tab, boot)
            pv = np.nanmean(tab.to_numpy(float), axis=0)
            rows.append({"generator": gen, "contrast": name, "pp": 100 * est, "lo": 100 * np.nanquantile(b, 0.025),
                         "hi": 100 * np.nanquantile(b, 0.975), "p_signflip": signflip(pv),
                         "pools_positive": int((pv > 0).sum()), "pools": int(np.isfinite(pv).sum())})
    R = pd.DataFrame(rows)
    R["p_holm"] = np.nan
    for name in R.contrast.unique():
        i = R.contrast == name
        R.loc[i, "p_holm"] = holm(R.loc[i, "p_signflip"].values)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / f"sig_position_last_mid{split_label}.csv", index=False)
    print(R.round(4).to_string())


if __name__ == "__main__":
    run(f"_{SPLIT}")
