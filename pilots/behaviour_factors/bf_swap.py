"""Appending and companion behaviour (TRAIN, exploratory). Targets are the task-averaged shifts of the registered matched
contrasts: append = rate in the (k+1)-list minus rate in the k-list (target among the first k);
companion = rate with companion b minus rate with companion a in the same slot. Descriptions are fitted on other pools,
across target types (so that general, target-specific and pair-specific parts can be separated).
  PYTHONPATH=src .venv/bin/python pilots/behaviour_factors/bf_swap.py
"""
import numpy as np, pandas as pd, scipy.sparse as sp
import bf_lib as L
M = L.HERE.parents[1] / "results/k10_paper/matches"
strip = lambda s: s.str.rsplit("-t", n=1).str[0]
T = 15


def oh(idx, n, val=None):
    return sp.csr_matrix((np.ones(len(idx)) if val is None else val, (np.arange(len(idx)), idx)), shape=(len(idx), n))


def shifts(d, la, pa, lb, pb):
    ix = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_frame(d[["list", "position"]]))
    ia = ix.reindex(pd.MultiIndex.from_arrays([la, pa])).values
    ib = ix.reindex(pd.MultiIndex.from_arrays([lb, pb])).values
    return {v: L.cols3(d, v)[ib] - L.cols3(d, v)[ia] for v in L.VALS}, ia


res, beh = [], []
AP = pd.read_parquet(M / "append.parquet")
AP["la"], AP["lb"] = strip(AP.prompt_before), strip(AP.prompt_after)
AP = AP.drop_duplicates(["la", "lb", "rule_id"]).reset_index(drop=True)
CP = pd.read_parquet(M / "companion_pairs.parquet")
CP["la"], CP["lb"] = strip(CP.prompt_a), strip(CP.prompt_b)
CP = CP.drop_duplicates(["la", "lb", "rule_id", "target_slot"]).reset_index(drop=True)
print(len(AP), len(CP), list(CP.columns), flush=True)
for gen in L.GENS:
    d = L.load(gen)
    # ------------------------------------------------------------------ appending
    Z, ia = shifts(d, AP.la.values, AP.slot.values, AP.lb.values, AP.slot.values)
    pool, fold = d.pool.values[ia], d.fold.values[ia]
    t, a = AP.type_id.map(L.TIX).values, AP.added_type_id.map(L.TIX).values
    kb, s = AP.k_before.values.astype(float), AP.slot.values.astype(float)
    kc = (kb - 5) / 4
    fl = ((s == kb) & (kb >= 2)).astype(float)
    u = np.where(kb > 1, (s - 1) / np.maximum(kb - 1, 1), 0.5)
    one = sp.csr_matrix(np.c_[np.ones(len(AP)), kc])
    Tt, Ta, Tp = oh(t, T), oh(a, T), oh(t * T + a, T * T)
    Tk, Ak = oh(t, T, kc), oh(a, T, kc)
    role, posn = oh(t, T, fl), oh(t, T, u - 0.5)
    H = lambda *x: sp.hstack(x).tocsr()
    F = {"1 common burden (level, count)": one,
         "2 + target type": H(one, Tt, Tk),
         "3 + added type": H(one, Tt, Tk, Ta),
         "4 + target x added type": H(one, Tt, Tk, Ta, Tp),
         "5 + former-last role": H(one, Tt, Tk, Ta, Tp, role),
         "6 + target position": H(one, Tt, Tk, Ta, Tp, role, posn),
         "7 + added type x count": H(one, Tt, Tk, Ta, Tp, role, posn, Ak),
         "alone: target type": H(Tt, Tk), "alone: added type": Ta, "alone: target x added type": Tp,
         "alone: former-last role": H(sp.csr_matrix(fl[:, None]), role),
         "burden + target + added + former-last role (no pair)": H(one, Tt, Tk, Ta, role)}
    w = L.weights(AP.k_before.values)
    res.append(L.analyse(gen, "appending", "append shift", Z, F, pool, w, fold, np.zeros(len(AP), int)))
    y = 100 * (0.4 * Z["ya"] + 0.6 * Z["yb"]).mean(1)
    b = pd.DataFrame({"pool": pool, "y": y, "t": t, "a": a, "kb": AP.k_before.values, "fl": fl})
    def add(pp, measure, band="all"):
        x = L.boot_mean(pp); x["measure"], x["band"], x["generator"] = measure, band, gen; beh.append(x)
    b2 = b[b.kb >= 2]
    r = b2.groupby(["pool", "kb", "fl"]).y.mean().unstack("fl"); r.columns = ["others", "former_last"]; r["former_last_minus_others"] = r.former_last - r.others
    for q in r.columns:
        add(r[q].unstack("kb").rename(columns=lambda c: f"k {c}->{c + 1}"), "append:" + q)
        add(r[q].groupby(level=0).mean().to_frame("all transitions"), "append:" + q)
    for q, col in (("target", "t"), ("added", "a")):
        pp = b.groupby(["pool", "kb", col]).y.mean().groupby(level=[0, 2]).mean().unstack(col); pp.columns = [L.SHORT[L.TYPES[c]] for c in pp.columns]
        add(pp, f"append:mean shift by {q} type")
    for flv, nm in ((1.0, "former last"), (0.0, "others")):
        pp = b2[b2.fl == flv].groupby(["pool", "kb", "t"]).y.mean().groupby(level=[0, 2]).mean().unstack("t"); pp.columns = [L.SHORT[L.TYPES[c]] for c in pp.columns]
        add(pp, f"append:shift by target type, {nm}")
    # ------------------------------------------------------------------ companions
    Z, ia = shifts(d, CP.la.values, CP.target_slot.values, CP.lb.values, CP.target_slot.values)
    pool, fold = d.pool.values[ia], d.fold.values[ia]
    t = CP.type_id.map(L.TIX).values
    ca, cb = CP.comp_a_type.map(L.TIX).values, CP.comp_b_type.map(L.TIX).values
    k, ts, rs = CP.k.values.astype(float), CP.target_slot.values, CP.replacement_slot.values
    kc = (k - 6) / 4
    later, adj, lastc = (rs > ts).astype(float), (np.abs(rs - ts) == 1).astype(float), (rs == k).astype(float)
    anti = lambda n, ib, ia_, val=None: oh(ib, n, val) - oh(ia_, n, val)
    G_ = anti(T, cb, ca)
    Pr = anti(T * T, t * T + cb, t * T + ca)
    F = {"1 general disruptiveness of the companion type": G_,
         "2 + target x companion type": H(G_, Pr),
         "3 + side (companion before/after)": H(G_, Pr, anti(T * T, t * T + cb, t * T + ca, later - 0.5)),
         "4 + adjacency": H(G_, Pr, anti(T * T, t * T + cb, t * T + ca, later - 0.5), anti(T * T, t * T + cb, t * T + ca, adj - adj.mean())),
         "5 + count": H(G_, Pr, anti(T * T, t * T + cb, t * T + ca, later - 0.5), anti(T * T, t * T + cb, t * T + ca, adj - adj.mean()), anti(T * T, t * T + cb, t * T + ca, kc)),
         "6 + companion in last slot": H(G_, Pr, anti(T * T, t * T + cb, t * T + ca, later - 0.5), anti(T * T, t * T + cb, t * T + ca, adj - adj.mean()), anti(T * T, t * T + cb, t * T + ca, kc), anti(T * T, t * T + cb, t * T + ca, lastc - lastc.mean())),
         "alone: side modifier": anti(T * T, t * T + cb, t * T + ca, later - 0.5),
         "alone: adjacency modifier": anti(T * T, t * T + cb, t * T + ca, adj - adj.mean()),
         "alone: count modifier": anti(T * T, t * T + cb, t * T + ca, kc),
         "pair + side only": H(G_, Pr, anti(T * T, t * T + cb, t * T + ca, later - 0.5))}
    w = L.weights(CP.k.values)
    res.append(L.analyse(gen, "companions", "swap shift", Z, F, pool, w, fold, np.zeros(len(CP), int)))
    y = 100 * (0.4 * Z["ya"] + 0.6 * Z["yb"]).mean(1)
    for nm, m in (("companion before target", later == 0), ("companion after target", later == 1)):
        key = pool[m] * 225 + t[m] * T
        sm = np.bincount(key + cb[m], y[m], 50 * 225) - np.bincount(key + ca[m], y[m], 50 * 225)
        cn = np.bincount(key + cb[m], minlength=50 * 225) + np.bincount(key + ca[m], minlength=50 * 225)
        with np.errstate(all="ignore"):
            pp = pd.DataFrame((sm / cn).reshape(50, 225), columns=[f"{L.SHORT[x]} <- {L.SHORT[c]}" for x in L.TYPES for c in L.TYPES])
        add(pp.dropna(axis=1, how="all"), "companion:relative effect on target", nm)
    print(gen, "done", flush=True)
pd.concat(res).to_csv(L.TB / "swap_components_train.csv", index=False)
pd.concat(beh).to_csv(L.TB / "swap_behaviour_train.csv", index=False)
