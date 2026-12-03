"""Run the frozen K10 analyses behind P1-P12 (CONFIRMATION_difficulty_2026-12-02.md) on the difficulty build.

The confirmation spec says: "code reused unchanged except the dataset paths". The K10 scripts are copied byte-for-byte
into k10_scripts/ (hashes in K10_SCRIPTS.sha256). This runner points their `mife.k10paper.*` imports at the
difficulty package (`mife.difficulty.probe.*`, the same function names on the difficulty data) and writes their tables
to tables/full/ (all 20 TRAIN pools) or tables/loo/<pool>/ (one pool left out, for the jackknife-t the confirmation
spec makes primary). Nothing in k10_scripts/ is edited. Adaptations, all outside the scripts:

  1. module aliases            mife.k10paper.* -> mife.difficulty.probe.*; `mife.splits.test_groups` -> difficulty TEST groups
  2. attention placeholder     the K10 scripts still compute A2 (code name RCAP) rows. Attention was removed (amendment
                               2026-12-02) and no attention predictor was fitted, so a placeholder column RCAP = (B2 + H2)/2
                               lets the unchanged code run; every A2 / #3 / #4 row is discarded by collect.py
  3. verification format       new_claims.responses() reads K10's verification layout (group_id, violated); a drop-in
                               reads the difficulty layout (seed_id, passed) with the same split guard
  4. leave-one-pool-out        (--drop POOL) every data entry point filters out one pool; bootstrap draws are cut to
                               B = 200 in those reruns (only their point estimates are used)
  5. output folder             each script's OUT is redirected; K10's own tables are never touched

Usage (difficulty worktree root):  PYTHONPATH=src python pilots/difficulty_confirm/run_k10.py SCRIPT [--drop POOL]
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE / "k10_scripts"
ENTRY = {"sig_last_mid": lambda m: m.run("_train"), "matched_position": lambda m: m.main(), "encompassing": lambda m: m.main(),
         "subset_append": lambda m: m.run(), "append_trend": lambda m: m.main(), "companion_additive": lambda m: m.main(),
         "task_decomposition": lambda m: m.run(), "new_claims": lambda m: m.main()}
B_LOO = 200


def install_aliases():
    import mife.difficulty.probe as dp
    from mife.difficulty.probe import kdata, paths
    from mife.difficulty.probe.ev import common, eval1, eval2, matches, paths as evpaths, position2, sigtests, stats
    sys.modules["mife.k10paper"] = dp
    sys.modules["mife.k10paper.kdata"] = kdata
    sys.modules["mife.k10paper.paths"] = paths
    sys.modules["mife.k10paper.ev"] = dp.ev if hasattr(dp, "ev") else importlib.import_module("mife.difficulty.probe.ev")
    for name, mod in {"common": common, "eval1": eval1, "eval2": eval2, "matches": matches, "paths": evpaths,
                      "position2": position2, "sigtests": sigtests, "stats": stats}.items():
        sys.modules[f"mife.k10paper.ev.{name}"] = mod
    sp = types.ModuleType("mife.splits")
    sp.test_groups = kdata.test_groups
    sys.modules["mife.splits"] = sp
    import mife
    mife.splits = sp
    assert evpaths.SPLIT == "train", "TRAIN only: the difficulty TEST is sealed"
    return kdata, common, matches, evpaths, stats


def sweep(orig, new):
    """Replace every module-level reference to `orig` (e.g. names bound by `from .matches import load`)."""
    for name, m in list(sys.modules.items()):
        if not (name.startswith("mife.difficulty") or (getattr(m, "__file__", "") or "").startswith(str(SCRIPTS))):
            continue
        for k, v in list(vars(m).items()):
            if v is orig:
                setattr(m, k, new)


def attention_placeholder(common):
    """RCAP = (B2 + H2) / 2 in every data() frame; RCAP kept in PREDS so the unchanged K10 code finds its columns."""
    orig = common.data
    if "RCAP" not in common.PREDS:
        common.PREDS.insert(common.PREDS.index("H2") + 1, "RCAP")

    def data(gen):
        common_preds = list(common.PREDS)
        common.PREDS[:] = [p for p in common_preds if p != "RCAP"]
        try:
            d = orig(gen)
        finally:
            common.PREDS[:] = common_preds
        d["RCAP"] = (d["B2"] + d["H2"]) / 2
        return d
    sweep(orig, data)


def drop_pool(pool, kdata, common, matches, evpaths):
    """Filter one TRAIN pool out of every data entry point the K10 scripts reach."""
    P = kdata.prompts("train")
    assert pool in set(P.group_id), f"unknown TRAIN pool {pool}"
    gone = set(P.prompt_id[P.group_id == pool])
    keep_pid = lambda df: df[~df.prompt_id.isin(gone)].reset_index(drop=True)
    keep_grp = lambda df: df[df.group_id != pool].reset_index(drop=True)
    for mod, fn, keep in ((kdata, "prompts", keep_grp), (kdata, "prompt_rules", keep_grp), (matches, "load", keep_grp)):
        o = getattr(mod, fn)
        sweep(o, (lambda o, keep: lambda *a, **k: keep(o(*a, **k)))(o, keep))
    o_lab = kdata.labels_prompt_rule
    sweep(o_lab, lambda model, split="train", o=o_lab: keep_pid(o(model, split)))
    # kdata.allowed_ids is left unfiltered: it guards against TEST prompts, and the left-out pool is still TRAIN
    n = evpaths.N_POOLS - 1
    evpaths.N_POOLS = n
    common.N_POOLS = n
    import mife.difficulty.probe.paths as pp
    pp.N_POOLS = n
    return gone


def responses_dropin(gone=frozenset()):
    def responses(gen, split):
        from mife.difficulty.probe import kdata
        from mife.difficulty.probe.paths import VERIF
        assert split == "train"
        V = pd.read_parquet(VERIF / f"{gen}_{split}.parquet", columns=["prompt_id", "sample_index", "rule_id", "seed_id", "split", "passed"])
        V = V.rename(columns={"seed_id": "group_id"})
        assert V.split.eq("train").all() and not (set(V.group_id) & kdata.test_groups())
        V = V[~V.prompt_id.isin(gone)]
        V["violated"] = (~V.passed.astype(bool)).astype(np.int8)
        return V[["prompt_id", "sample_index", "rule_id", "group_id", "violated"]].reset_index(drop=True)
    return responses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script", choices=sorted(ENTRY))
    ap.add_argument("--drop", default=None)
    a = ap.parse_args()
    kdata, common, matches, evpaths, stats = install_aliases()
    attention_placeholder(common)
    gone = frozenset()
    if a.drop:
        gone = frozenset(drop_pool(a.drop, kdata, common, matches, evpaths))
        stats.Boot.__init__.__defaults__ = (B_LOO, stats.SEED)
    sys.path.insert(0, str(SCRIPTS))
    mod = importlib.import_module(a.script)
    for sib in ("encompassing", "matched_position", "subset_append"):   # siblings some scripts import lazily
        importlib.import_module(sib)
    out = HERE / "tables" / ("full" if not a.drop else f"loo/{a.drop}")
    out.mkdir(parents=True, exist_ok=True)
    for name in list(sys.modules):          # redirect OUT in the script and every sibling it imported
        m = sys.modules[name]
        f = getattr(m, "__file__", None) or ""
        if f.startswith(str(SCRIPTS)):
            if hasattr(m, "OUT"):
                m.OUT = out
            if a.drop:
                if hasattr(m, "B") and isinstance(m.B, int):
                    m.B = B_LOO
                if hasattr(m, "Engine") and hasattr(m.Engine, "run") and m.Engine.run.__defaults__:
                    d = list(m.Engine.run.__defaults__)
                    d[0] = B_LOO
                    m.Engine.run.__defaults__ = tuple(d)
    if a.script == "new_claims":
        mod.responses = responses_dropin(gone)
    if a.script == "companion_additive":   # K10-only comparison with K10's own earlier table: not part of P6
        mod.compare = lambda T, split: (pd.DataFrame(), pd.DataFrame())
    t0 = time.time()
    ENTRY[a.script](mod)
    print(f"[run_k10] {a.script} drop={a.drop} done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
