"""Registered matched contrasts (position, append, companion) reduced to triplets (the same contrast under the pool's
three tasks), with the registered weights, for the block-closure analysis. TRAIN only. Writes cache/reg_<gen>_<factor>.npz.
Per triplet: W (sum of registered weights), weighted means of the observed shift and of each predictor's shift, the
task-dependent sums needed for the three-task correction, and the change in every structure-table column (dF).
  MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/behaviour_factors/bf_reg_build.py [gen ...]
"""
import gc, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bf_guard
bf_guard.require(os.environ.get("MIFE_K10_SPLIT", "train"))   # held-out: only under the hashed specification, before any data import
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "results_page_v2"))
import encompassing as ENC
import explain_fit as EF
from explain_b1 import strip
from mife.k10paper import kdata
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
from mife.k10paper.paths import OUT as KOUT
import bf_lib as L
SFX = "" if SPLIT == "train" else "_test"
LISTS = os.environ.get("MIFE_EXPLAIN_LISTS", "original")   # held-out pools: original chain lists (primary) or all
HW = {"position": ("k", ["task_key", "ctx", "pair_id"]), "append": ("transition", ["task_key", "pair_id"]), "companion": ("k", ["task_key", "ctx", "cmp_id"])}
BASE = ["B2", "H2", "B2+T", "H2+T"]
OLD = ["B2+Tb", "B2+Tp", "B2+Tpn"]
NEW = ["B2+O", "H2+O", "B2+N", "B2+OBN", "B2+Bd", "H2+N", "H2+OBN", "H2+Bd"]


def main(gens):
    PR = kdata.prompt_rules(SPLIT)[["prompt_id", "rule_id"]]
    row = pd.Series(np.arange(len(PR)), index=pd.MultiIndex.from_frame(PR))
    T = np.asarray(EF.build_T(SPLIT), dtype=np.float32)
    fog = kdata.fold_of_group() if SPLIT == "train" else {}
    PP = kdata.prompts(SPLIT)
    origp = set(PP.prompt_id[PP.is_original.astype(bool)]); origs = set(PP.subset_id[PP.is_original.astype(bool)])
    pdir = "predictions" if SPLIT == "train" else "predictions_test"
    orig = common.data
    for gen in gens:
        d = orig(gen)
        preds = list(BASE)
        for n in BASE[2:] + OLD + NEW:
            f = (KOUT / "explain" / pdir / gen / f"{n}.parquet") if n in BASE + OLD else (HERE / "refits" / pdir / gen / f"{n}.parquet")
            if not f.exists():
                continue
            x = pd.read_parquet(f, columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": n})
            d = d.merge(x, on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")
            assert d[n].notna().all()
            if n not in preds: preds.append(n)
        ENC.PREDS, ENC.COMPS = preds, []
        common.data = lambda g, _d=d: _d
        F = ENC.build(gen)
        common.data = orig
        del d; gc.collect()
        cells = None
        for factor in ("position", "append", "companion"):
            D = F[factor][0].copy()
            if factor == "position":
                p = D.pair_id.str.split("|", expand=True)
                D["triplet"] = p[0] + "|" + p[2] + "|" + p[3] + "|" + p[4]
                D["strat"] = D.k
            elif factor == "append":
                D["triplet"] = strip(D.pair_id) + "|" + D.rule_id
                D["strat"] = D.k_before
            else:
                D["triplet"] = strip(D.cmp_id) + "|" + D.rule_id
                D["strat"] = D.k
            if SPLIT != "train" and LISTS == "original":   # original chain lists only; registered weights recomputed on them
                if factor == "position":
                    keep = D.ctx.str.split("|").str[2].isin(origs)
                else:
                    a_, b_ = ("prompt_before", "prompt_after") if factor == "append" else ("prompt_a", "prompt_b")
                    keep = D[a_].isin(origp) & D[b_].isin(origp)
                D = D[keep].copy()
                D["w"] = ENC.hier_weights(D, *HW[factor])
            n3 = D.groupby("triplet").task_key.nunique()
            D = D[D.triplet.map(n3) == 3].reset_index(drop=True)
            t, tri = pd.factorize(D.triplet)
            w, y = D.w.values, D.y.values
            W = np.bincount(t, w)
            mean = lambda v: np.bincount(t, w * v) / W
            yb = mean(y)
            out = {"W": W, "ybar": yb, "wV": np.bincount(t, w * D.V.values), "w2V_over_W": np.bincount(t, w * w * D.V.values) / W,
                   "wyy_dep": np.bincount(t, w * (y - yb[t]) ** 2), "preds": np.array(preds)}
            for pn in preds:
                x = D[f"x_{pn}"].values
                xb = mean(x)
                out[f"xbar|{pn}"] = xb
                out[f"edep|{pn}"] = np.bincount(t, w * ((y - yb[t]) - (x - xb[t])) ** 2)
            first = D.drop_duplicates("triplet").set_index("triplet").loc[tri]
            out["pool_id"] = first.group_id.values.astype(str)
            out["fold"] = first.group_id.map(fog).values.astype(int) if SPLIT == "train" else np.full(len(first), -1)
            out["type"] = first.type_id.map(L.TIX).values
            out["strat"] = first.strat.values
            if factor == "position":
                from mife.k10paper.ev.matches import load
                cc = load("position_cells")
                cc = cc[cc.ctx.isin(set(first.ctx))]
                r = row.reindex(pd.MultiIndex.from_arrays([cc.prompt_id, cc.rule_id])).values
                ck, cu = pd.factorize(pd.MultiIndex.from_arrays([cc.ctx, cc.slot]))
                o = np.argsort(ck, kind="stable")
                st = np.r_[0, np.nonzero(np.diff(ck[o]))[0] + 1]
                Fc = np.add.reduceat(T[r[o]] * cc.a.values[o][:, None].astype(np.float32), st, axis=0)
                loc = pd.Series(np.arange(len(cu)), index=cu)
                dF = Fc[loc.reindex(pd.MultiIndex.from_arrays([first.ctx, first.j])).values] - Fc[loc.reindex(pd.MultiIndex.from_arrays([first.ctx, first.i])).values]
                del Fc, cc
            else:
                a, b = ("prompt_before", "prompt_after") if factor == "append" else ("prompt_a", "prompt_b")
                dF = T[row.reindex(pd.MultiIndex.from_arrays([first[b], first.rule_id])).values] - T[row.reindex(pd.MultiIndex.from_arrays([first[a], first.rule_id])).values]
            out["dF"] = dF.astype(np.float32)
            if factor == "companion":
                out["later"] = (first.replacement_slot.values > first.target_slot.values)
                out["ca"], out["cb"] = first.comp_a_type.map(L.TIX).values, first.comp_b_type.map(L.TIX).values
            if factor == "append":
                out["added"] = first.added_type_id.map(L.TIX).values
            np.savez(L.CACHE / f"reg_{gen}_{factor}{SFX}{'' if SPLIT == 'train' or LISTS == 'original' else '_alllists'}.npz", **out)
            print(gen, factor, len(W), "triplets; preds", preds, flush=True)
            del D; gc.collect()
        del F; gc.collect()


if __name__ == "__main__":
    main(sys.argv[1:] or L.GENS)
