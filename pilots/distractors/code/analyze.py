"""Distractor pilot analysis (pilots/distractors/PRESPEC.md). Run from the repo root with PYTHONPATH=src.

    .venv/bin/python pilots/distractors/code/analyze.py manip            # (a) manipulation check, both models
    .venv/bin/python pilots/distractors/code/analyze.py heads llama      # (b) fold-head refit + metrics (needs features)
Reads pilots/distractors/data/; writes only pilots/distractors/tables/.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from mife.config import ROOT

PILOT = ROOT / "pilots" / "distractors"
TAB = PILOT / "tables"
LEVELS = ("d0", "d1k", "d4k")
B, BOOT_SEED = 2000, 20261203


def group_draws(groups: list[str], b: int = B, seed: int = BOOT_SEED) -> np.ndarray:
    """(b, n_groups) multiplicity of each pilot group in each paired group-bootstrap draw (same draws for every
    level, rule class and model, so differences are paired)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(b, len(groups)))
    return np.stack([np.bincount(r, minlength=len(groups)) for r in idx])


def _ci(est: float, boot: np.ndarray) -> dict:
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"estimate": est, "ci_lo": float(lo), "ci_hi": float(hi), "boot_se": float(boot.std(ddof=1)),
            "ci_excludes_0_above": bool(lo > 0)}


def manip() -> pd.DataFrame:
    rows = []
    for m in ("llama", "qwen"):
        v = pd.read_parquet(PILOT / "data/verification" / f"{m}.parquet")
        v["group_id"] = v.base_prompt_id.str.split("-").str[0]
        v["viol"] = ~v.followed
        groups = sorted(v.group_id.unique())
        assert len(groups) == 10
        W = group_draws(groups)
        strata = [("format", v.is_format), ("other", ~v.is_format)]
        strata += [(t, v.type_id == t) for t in sorted(v[v.is_format].type_id.unique())]
        for name, sel in strata:
            d = v[sel]
            # per group x level: violations and checks
            g = d.groupby(["group_id", "distractor_level"]).viol.agg(["sum", "size"]).unstack("distractor_level")
            g = g.reindex(groups).fillna(0)
            vs, ns = g["sum"][list(LEVELS)].to_numpy(), g["size"][list(LEVELS)].to_numpy()
            rate = vs.sum(0) / ns.sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                brate = (W @ vs) / (W @ ns)  # (B, 3)
            for i, L in enumerate(LEVELS):
                rows.append({"model": m, "stratum": name, "quantity": f"rate_{L}", "n_checks": int(ns[:, i].sum()),
                             "n_groups_with_checks": int((ns[:, i] > 0).sum()),
                             **_ci(float(rate[i]), brate[~np.isnan(brate[:, i]), i])})
            for i, L in ((1, "d1k"), (2, "d4k")):
                diff = brate[:, i] - brate[:, 0]
                diff = diff[~np.isnan(diff)]
                rows.append({"model": m, "stratum": name, "quantity": f"diff_{L}_minus_d0",
                             "n_checks": int(ns[:, [0, i]].sum()), "n_groups_with_checks": int((ns[:, 0] > 0).sum()),
                             **_ci(float(rate[i] - rate[0]), diff)})
    out = pd.DataFrame(rows)
    out["bootstrap"] = f"paired group bootstrap, {B} draws, seed {BOOT_SEED}, 10 pilot groups"
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "manipulation_check.csv", index=False)
    crit = out[(out.stratum == "format") & (out.quantity == "diff_d4k_minus_d0")][["model", "estimate", "ci_lo", "ci_hi"]]
    crit["criterion1_met"] = crit.ci_lo > 0
    crit.to_csv(TAB / "criterion1_manipulation.csv", index=False)
    return out


def show(out: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    t = out[out.quantity.str.startswith("diff")].copy()
    for c in ("estimate", "ci_lo", "ci_hi"):
        t[c] = (100 * t[c]).round(2)
    print(t[["model", "stratum", "quantity", "estimate", "ci_lo", "ci_hi", "n_groups_with_checks"]].to_string(index=False))
    print(pd.read_csv(TAB / "criterion1_manipulation.csv").to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manip":
        show(manip())
    elif cmd == "heads":
        from heads import run as run_heads  # pilots/distractors/code/heads.py
        run_heads(sys.argv[2])
    else:
        raise SystemExit(__doc__)
