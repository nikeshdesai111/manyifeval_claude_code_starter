"""Other-model hidden state against the generating model's own state and the text baseline.

Predictors with identical heads, penalties and folds / all-training fits:
  registered trio  text B2 | own state H2 | other state XH2_<src>
  table trio       text B2+T | own H2+T | other XH2T_<src>   (all three with the existing structure table; held-out only,
                   because the other-state-plus-table predictor has no out-of-fold fit on training pools)
  XH2 = structure + ANOTHER model's hidden state for the same prompt (that model's selected layer) + instruction
  embedding, fitted to the target model's violations at the target's H2 penalties (not re-tuned).
Scored on (a) Evaluation 1: pooled and type-macro NLL per response, pooled and within-type AUROC (all prompts of the
split); (b) the registered contrasts with the registered weights for position, matched position, appending, companions
and task (squared error of the shift; noise cancels in every difference); (c) the corrected task-general / task-specific
split for position, appending and companions (triplets). For each: own-minus-text and other-minus-text advantages,
own-minus-other, and the share of the own-state advantage that the other state recovers.
TRAIN: out of fold, 2,000 pool resamples. HELD-OUT (only under the hashed PRESPEC_other_model): all-training heads,
10,000 pool resamples; contrasts on the original chain lists (MIFE_EXPLAIN_LISTS=original, primary) or all lists.
  MIFE_K10_SPLIT=train|test MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/behaviour_factors python pilots/behaviour_factors/bf_other.py
"""
import gc, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bf_guard2
SPLIT = os.environ.get("MIFE_K10_SPLIT", "train")
bf_guard2.require_named(SPLIT, "PRESPEC_other_model")       # before any data import
import numpy as np, pandas as pd
sys.path.insert(0, str(HERE.parent / "results_page_v2"))
from mife.k10paper.paths import OUT as KOUT
PRIMARY = {"llama": "gemma9b", "gemma2b": "gemma9b", "gemma9b": "llama"}   # fixed in advance: the larger other model
GENS = ["llama", "gemma2b", "gemma9b"]
TYPES = None
SEED = 20261206
LISTS = os.environ.get("MIFE_EXPLAIN_LISTS", "original")
BOOT = 2000 if SPLIT == "train" else 10000
SFX = SPLIT + ("" if SPLIT == "train" or LISTS == "original" else "_alllists")
HW = {"position": ("k", ["task_key", "ctx", "pair_id"]), "position_matched": ("k", ["task_key", "ctx", "pair_id"]), "append": ("transition", ["task_key", "pair_id"]),
      "companion": ("k", ["task_key", "ctx", "cmp_id"]), "task": ("k", ["cfg_target", "cmp_id"])}


def xfile(gen, src, table=False):
    nm = f"XH2T_{src}" if table else f"XH2_{src}"
    cands = ([KOUT / "explain" / "predictions" / gen / f"{nm}.parquet", HERE / "refits" / "predictions" / gen / f"{nm}.parquet"] if SPLIT == "train"
             else [HERE / "refits" / "predictions_test" / gen / f"{nm}.parquet"])
    for p in cands:
        if p.exists():
            return p


def trio(text, own, other):
    return {"own_minus_text_advantage": text - own, "other_minus_text_advantage": text - other, "own_minus_other_advantage": other - own,
            "share_of_own_advantage_recovered_by_other": (text - other) / (text - own)}


def boot(M, derive, n=None):
    n = n or BOOT
    est = derive(M.sum(0))
    idx = np.random.default_rng(SEED).integers(0, len(M), (n, len(M)))
    bs = np.array([list(derive(M[i].sum(0)).values()) for i in idx])
    return est, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0), (bs <= 0).mean(0)


def auc_fn(p, pos, neg):
    o = np.argsort(p, kind="stable")
    def f(m):
        a, b = (pos * m)[o], (neg * m)[o]
        return float((a * (np.cumsum(b) - 0.5 * b)).sum() / (a.sum() * b.sum()))
    return f


def main():
    import encompassing as ENC
    from explain_b1 import strip
    from mife.k10paper import kdata
    from mife.k10paper.ev import common
    import bf_lib as L
    rows = []
    def add(gen, src, pairname, block, factor, est, lo, hi, p):
        for i, q in enumerate(est):
            rows.append(dict(split=SPLIT, generator=gen, source=src, role="primary" if PRIMARY[gen] == src else "second", pair=pairname, block=block, factor=factor,
                             quantity=q, est=list(est.values())[i], lo=lo[i], hi=hi[i], p_le0=p[i]))
    PP = kdata.prompts(SPLIT)
    origp = set(PP.prompt_id[PP.is_original.astype(bool)]); origs = set(PP.subset_id[PP.is_original.astype(bool)])
    orig = common.data
    for gen in GENS:
        d = orig(gen)
        trios = []
        def addcol(name, f):
            nonlocal d
            x = pd.read_parquet(f, columns=["prompt_id", "position", "rule_id", "selected"]).rename(columns={"selected": name})
            d = d.merge(x, on=["prompt_id", "position", "rule_id"], how="left", validate="one_to_one")
            assert d[name].notna().all()
        for s in GENS:
            if s != gen and xfile(gen, s) is not None:
                addcol(f"XH2_{s}", xfile(gen, s)); trios.append((s, "registered", "B2", "H2", f"XH2_{s}"))
        tdir = KOUT / "explain" / ("predictions" if SPLIT == "train" else "predictions_test") / gen
        for s in GENS:
            if s != gen and xfile(gen, s, True) is not None:
                for nm in ("B2+T", "H2+T"):
                    if nm not in d: addcol(nm, tdir / f"{nm}.parquet")
                addcol(f"XH2T_{s}", xfile(gen, s, True)); trios.append((s, "table", "B2+T", "H2+T", f"XH2T_{s}"))
        preds = sorted({p for t in trios for p in t[2:]})
        pool = pd.factorize(d.group_id, sort=True)[0]; npool = pool.max() + 1
        typ = d.type_id.map(L.TIX).values
        v, n = d.v.values.astype(float), d.n.values.astype(float)
        nll = {}
        for p in preds:
            q = d[p].values.clip(1e-9, 1 - 1e-9)
            nll[p] = -(v * np.log(q) + (n - v) * np.log(1 - q))
        key = pool * 15 + typ
        for s, pn, T_, O_, X in trios:
            M = np.c_[[np.bincount(pool, nll[p], npool) for p in (T_, O_, X)] + [np.bincount(pool, n, npool)]].T
            add(gen, s, pn, "eval1", "pooled NLL per response", *boot(M, lambda t: {"text": t[0] / t[3], "own": t[1] / t[3], "other": t[2] / t[3], **trio(t[0] / t[3], t[1] / t[3], t[2] / t[3])}))
            Mt = np.stack([np.bincount(key, nll[p], npool * 15).reshape(npool, 15) for p in (T_, O_, X)] + [np.bincount(key, n, npool * 15).reshape(npool, 15)], 1)
            def mac(t):
                ok = t[3] > 0
                a = [np.mean(t[i][ok] / t[3][ok]) for i in range(3)]
                return {"text": a[0], "own": a[1], "other": a[2], **trio(*a)}
            est = mac(Mt.sum(0)); idx = np.random.default_rng(SEED).integers(0, npool, (2000, npool))
            bs = np.array([list(mac(Mt[i].sum(0)).values()) for i in idx])
            add(gen, s, pn, "eval1", "type-macro NLL per response", est, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0), (bs <= 0).mean(0))
        pos, neg = v, n - v
        fs = {p: auc_fn(d[p].values, pos, neg) for p in preds}
        tl = [t for t in range(15) if (typ == t).any() and pos[typ == t].sum() > 0 and neg[typ == t].sum() > 0]
        msk = {t: typ == t for t in tl}
        ft = {(p, t): auc_fn(d[p].values[msk[t]], pos[msk[t]], neg[msk[t]]) for p in preds for t in tl}
        rng = np.random.default_rng(SEED)
        draws = [np.ones(len(pool))] + [np.bincount(rng.integers(0, npool, npool), minlength=npool)[pool].astype(float) for _ in range(300)]
        A = {p: np.array([fs[p](m) for m in draws]) for p in preds}
        def within(p):
            out = []
            for m in draws:
                vals = [ft[(p, t)](m[msk[t]]) for t in tl if (pos[msk[t]] * m[msk[t]]).sum() > 0 and (neg[msk[t]] * m[msk[t]]).sum() > 0]
                out.append(np.mean(vals))
            return np.array(out)
        Wn = {p: within(p) for p in preds}
        for s, pn, T_, O_, X in trios:
            for nm, S_ in (("pooled AUROC", A), ("within-type AUROC (macro)", Wn)):
                t = {"text": S_[T_], "own": S_[O_], "other": S_[X], "own_minus_text_advantage": S_[O_] - S_[T_], "other_minus_text_advantage": S_[X] - S_[T_],
                     "own_minus_other_advantage": S_[O_] - S_[X], "share_of_own_advantage_recovered_by_other": (S_[X] - S_[T_]) / (S_[O_] - S_[T_])}
                add(gen, s, pn, "eval1", nm, {k: float(a[0]) for k, a in t.items()}, [np.percentile(a[1:], 2.5) for a in t.values()],
                    [np.percentile(a[1:], 97.5) for a in t.values()], [(a[1:] <= 0).mean() for a in t.values()])
        del nll, A, Wn, fs, ft; gc.collect()
        ENC.PREDS, ENC.COMPS = preds, []
        common.data = lambda g, _d=d: _d
        F = ENC.build(gen)
        common.data = orig
        del d; gc.collect()
        for factor in ("position", "position_matched", "append", "companion", "task"):
            D = F[factor][0]
            if SPLIT != "train" and LISTS == "original":   # original chain lists; registered weights recomputed on them
                if factor == "position":
                    keep = D.ctx.str.split("|").str[2].isin(origs)
                else:
                    a_, b_ = ("prompt_before", "prompt_after") if factor == "append" else ("prompt_a", "prompt_b")
                    keep = D[a_].isin(origp) & D[b_].isin(origp)
                D = D[keep].copy()
                D["w"] = ENC.hier_weights(D, *HW[factor])
            pl = pd.factorize(D.group_id, sort=True)[0]; npl = pl.max() + 1
            w, y = D.w.values, D.y.values
            Ws = w.sum()
            for s, pn, T_, O_, X in trios:
                M = np.c_[[np.bincount(pl, w * (y - D[f"x_{p}"].values) ** 2, npl) / Ws for p in (T_, O_, X)]].T
                add(gen, s, pn, "factor, overall (x1e3)", factor, *boot(M, lambda t: {k: (1e3 * v_ if "share" not in k else v_) for k, v_ in trio(t[0], t[1], t[2]).items()}))
            if factor in ("position", "append", "companion"):
                if factor == "position":
                    pp = D.pair_id.str.split("|", expand=True); tri = pp[0] + "|" + pp[2] + "|" + pp[3] + "|" + pp[4]
                else:
                    tri = strip(D.pair_id if factor == "append" else D.cmp_id) + "|" + D.rule_id
                n3 = D.groupby(tri).task_key.transform("nunique").values == 3
                t_, _ = pd.factorize(tri[n3]); w3, y3, pl3 = w[n3], y[n3], pl[n3]
                Wt = np.bincount(t_, w3); mean = lambda a: (np.bincount(t_, w3 * a) / Wt)[t_]
                yb = mean(y3); W3 = w3.sum()
                ea, ed = {}, {}
                for p in preds:
                    x = D[f"x_{p}"].values[n3]; xb = mean(x)
                    ea[p] = np.bincount(pl3, w3 * (yb - xb) ** 2, npl) / W3
                    ed[p] = np.bincount(pl3, w3 * ((y3 - yb) - (x - xb)) ** 2, npl) / W3
                for s, pn, T_, O_, X in trios:
                    M = np.c_[[ea[p] for p in (T_, O_, X)] + [ed[p] for p in (T_, O_, X)]].T
                    def comp(t):
                        g = [t[i] - 0.5 * t[i + 3] for i in range(3)]; sp = [1.5 * t[i + 3] for i in range(3)]
                        o = {f"task-general|{k}": (1e3 * v_ if "share" not in k else v_) for k, v_ in trio(*g).items()}
                        o.update({f"task-specific|{k}": (1e3 * v_ if "share" not in k else v_) for k, v_ in trio(*sp).items()})
                        return o
                    add(gen, s, pn, "factor, corrected split (x1e3)", factor, *boot(M, comp))
            print(gen, factor, "done", flush=True)
        del F; gc.collect()
        pd.DataFrame(rows).to_csv(L.TB / f"other_model_{SFX}.csv", index=False)


if __name__ == "__main__":
    main()
