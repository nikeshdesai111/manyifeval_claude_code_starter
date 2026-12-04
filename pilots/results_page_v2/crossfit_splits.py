"""Cross-fitted TRAIN strong/weak (companion) and high/low (task) splits (spec PRESPEC_crossfit_splits.md, sha256 33324cb1…,
frozen 2026-12-02T15:30:12Z). TRAIN only.
Run: MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/crossfit_splits.py [companion|task]
Writes tables/crossfit_{companion,task}_{probe,diff,stability}_train.csv
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import companion_decomposition as cd  # noqa: E402
import task_decomposition as td  # noqa: E402
from mife.k10paper import kdata  # noqa: E402
from mife.k10paper.ev import eval2, matches  # noqa: E402
from mife.k10paper.ev.common import COMPS, GENS, PREDS, data  # noqa: E402
from mife.k10paper.ev.paths import SPLIT  # noqa: E402
from mife.k10paper.ev.stats import Boot, group_table, macro  # noqa: E402

assert SPLIT == "train", "cross-fitting is TRAIN-only"
HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
FOG = kdata.fold_of_group()
FOLDS = sorted(set(FOG.values()))


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0


def diff_rows(D, mask_a, mask_b, levels, boot, gen, factor, names):
    """Paired bootstrap difference of percent error reduction between two subsets (same draws)."""
    D = D.copy()
    for p in PREDS:
        D[f"se_{p}"] = (D[f"d_{p}"] - D.dobs) ** 2
    cols = [f"se_{p}" for p in PREDS]
    ta = group_table(D[mask_a], cols, ["k"], levels)
    tb = group_table(D[mask_b], cols, ["k"], levels)
    rows = []
    for cid, comp, cand, _, _ in COMPS:
        f = lambda m, c=comp, k=cand: 100 * (m[f"se_{c}"] - m[f"se_{k}"]) / m[f"se_{c}"]
        pa, pb = macro(ta, boot, f, "point"), macro(tb, boot, f, "point")
        ba, bb = macro(ta, boot, f, "boot"), macro(tb, boot, f, "boot")
        d = (ba - bb).ravel()
        d = d[np.isfinite(d)]
        rows.append(dict(split="train", generator=gen, factor=factor, contrast=f"{names[0]}_minus_{names[1]}", comparison=cid,
                         est=float(np.ravel(pa)[0] - np.ravel(pb)[0]), lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975)))
    return rows


# ------------------------------------------------------------------ companion
def companion():
    full = pd.read_csv(HERE / "tables_full" / "companion_strong_pairs_train.csv")
    probe, diffs, stab = [], [], []
    for gen in GENS:
        L = kdata.labels_prompt_rule(gen, SPLIT)
        lab = L.set_index(["prompt_id", "rule_id"])[["v", "n"]]
        h = cd.load_ctx(gen, SPLIT, lab)
        fset = set(map(tuple, full[full.generator == gen][["target_type", "companion_type"]].values))
        sets = {}
        for f in FOLDS:
            hf = h[h.group_id.map(FOG) != f]
            P = cd.pair_table(hf, Boot(sorted(hf.group_id.unique())), gen, SPLIT)
            sets[f] = set(zip(P[P.q_bh < 0.05].target_type, P[P.q_bh < 0.05].companion_type))
            stab.append(dict(generator=gen, factor="companion", fold=f, n_selected=len(sets[f]), n_full=len(fset),
                             jaccard_vs_full=jaccard(sets[f], fset)))
            print(gen, "fold", f, "strong pairs", len(sets[f]), "jaccard", round(jaccard(sets[f], fset), 3), flush=True)
        del h, L, lab
        gc.collect()
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        c = cd.swaps(d)
        del d
        gc.collect()
        fold = c.group_id.map(FOG).values
        strong = np.array([(t, a) in sets[f] or (t, b) in sets[f] for t, a, b, f in zip(c.type_id, c.ct_lo, c.ct_hi, fold)])
        stab.append(dict(generator=gen, factor="companion", fold="all", share_labelled=strong.mean()))
        for sub, mask in (("all", np.ones(len(c), bool)), ("strong", strong), ("weak", ~strong)):
            probe += cd.score(c[mask], "where", sub, "crossfit", boot, gen, SPLIT, with_corr=False)
        diffs += diff_rows(c, strong, ~strong, ["task_key", "ctx", "cmp_id"], boot, gen, "companion", ("strong", "weak"))
        print(gen, "companion done; strong share", round(strong.mean(), 3), flush=True)
        del c
        gc.collect()
    return probe, diffs, stab


# ------------------------------------------------------------------ task
def task_excess(t, lab, gen):
    C = td.cells_from_pairs(t)
    key = pd.MultiIndex.from_arrays([C.prompt_id, C.rule_id])
    C["v"] = lab.v.reindex(key).values
    C["n"] = lab.n.reindex(key).values
    C = C[C.n.notna() & (C.n > 1)].copy()
    C["ctx"] = C.group_id.astype(str) + "|" + C.config_id.astype(str) + "|" + C.rule_id.astype(str)
    out = []
    for ty, h in C.groupby("type_id"):
        full = h.groupby("ctx").task_key.transform("size") == 3
        out.append(dict(type_id=ty, excess=td.perm_type(h[full])["excess"]))
    P = pd.DataFrame(out)
    return set(P[P.excess > P.excess.median()].type_id)


def task():
    full = pd.read_csv(HERE / "tables_full" / "task_sensitivity_split_train.csv")
    probe, diffs, stab = [], [], []
    t = matches.load("task_pairs")
    for gen in GENS:
        L = kdata.labels_prompt_rule(gen, SPLIT)
        lab = L.set_index(["prompt_id", "rule_id"])[["v", "n"]]
        fset = set(full[(full.generator == gen) & (full.group == "high")].type_id)
        sets = {}
        for f in FOLDS:
            sets[f] = task_excess(t[t.group_id.map(FOG) != f], lab, gen)
            stab.append(dict(generator=gen, factor="task", fold=f, n_selected=len(sets[f]), n_full=len(fset),
                             jaccard_vs_full=jaccard(sets[f], fset)))
            print(gen, "fold", f, "high types", sorted(sets[f]), "jaccard", round(jaccard(sets[f], fset), 3), flush=True)
        d = data(gen)
        x, _ = eval2._rates(d)
        del d
        gc.collect()
        # same construction as task_decomposition.analyse, part B
        C = td.cells_from_pairs(t)
        key = pd.MultiIndex.from_arrays([C.prompt_id, C.rule_id])
        C["n"] = lab.n.reindex(key).values
        C = C[C.n.notna() & (C.n > 1)]
        boot = Boot(sorted(C.group_id.unique()))
        T = t.reset_index(drop=True).copy()
        ka = pd.MultiIndex.from_arrays([T.prompt_a, T.rule_id])
        kb = pd.MultiIndex.from_arrays([T.prompt_b, T.rule_id])
        T["dobs"] = x.p_obs.reindex(kb).values - x.p_obs.reindex(ka).values
        for p in PREDS:
            T[f"d_{p}"] = x[p].reindex(kb).values - x[p].reindex(ka).values
        T = T[T.dobs.notna()].copy()
        T["cell"] = T.cmp_id
        lv = ["config_id", "cell"]
        fold = T.group_id.map(FOG).values
        high = np.array([ty in sets[f] for ty, f in zip(T.type_id, fold)])
        stab.append(dict(generator=gen, factor="task", fold="all", share_labelled=high.mean()))
        for sub, mask in (("all", np.ones(len(T), bool)), ("high_task_sensitivity", high), ("low_task_sensitivity", ~high)):
            probe += td.score(T[mask], "where", sub, "crossfit", boot, gen, SPLIT, lv, with_corr=False)
        diffs += diff_rows(T, high, ~high, lv, boot, gen, "task", ("high", "low"))
        print(gen, "task done; high share", round(high.mean(), 3), flush=True)
        del T, x, L, lab
        gc.collect()
    return probe, diffs, stab


def main():
    which = sys.argv[1:] or ["companion", "task"]
    OUT.mkdir(exist_ok=True)
    for w in which:
        probe, diffs, stab = {"companion": companion, "task": task}[w]()
        PR, DF, ST = pd.DataFrame(probe), pd.DataFrame(diffs), pd.DataFrame(stab)
        PR.to_csv(OUT / f"crossfit_{w}_probe_train.csv", index=False)
        DF.to_csv(OUT / f"crossfit_{w}_diff_train.csv", index=False)
        ST.to_csv(OUT / f"crossfit_{w}_stability_train.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_rows", 500):
            print(PR[PR.comparison.isin(["#2", "#3", "#4"]) & (PR.metric == "pct_error_reduction")]
                  [["generator", "subset", "comparison", "est", "lo", "hi"]].round(3).to_string(index=False))
            print(DF.round(3).to_string(index=False))
            print(ST.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
