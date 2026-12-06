"""Position behaviour (TRAIN, exploratory). Two targets, both task-averaged and centred so that nothing but placement varies:
  placement    rate of an instruction at slot s of a k-list, averaged over the lists and orderings that put it there,
               minus its mean over slots (cell = pool x instruction x k). What ABSOLUTE placement does.
  arrangement  rate in one ordering minus the mean over the k-1 orderings with the same set and the same target slot
               (cell = pool x set x instruction x slot). What RELATIONAL placement does with the slot held fixed.
Descriptions are fitted per target instruction type on other pools.
  PYTHONPATH=src .venv/bin/python pilots/behaviour_factors/bf_position.py
"""
import numpy as np, pandas as pd, scipy.sparse as sp
import bf_lib as L

res, beh = [], []
for gen in L.GENS:
    d = L.load(gen)
    d = d[d.k >= 2].reset_index(drop=True)
    vc = [f"{v}{i}" for v in L.VALS for i in range(3)]
    # ---------------------------------------------------------------- placement
    a = d.groupby(["pool", "fold", "subset_id", "rule_id", "t", "k", "position"], as_index=False)[vc].mean()
    cell = pd.factorize(pd.MultiIndex.from_frame(a[["pool", "subset_id", "rule_id"]]))[0]
    st = d.drop_duplicates("subset_id").set_index("subset_id").types
    pres = np.zeros((len(a), len(L.TYPES)))
    for i, (ty, t_) in enumerate(zip(a.subset_id.map(st).values, a.t.values)):
        for tt in ty.split("|"):
            pres[i, L.TIX[tt]] = 1
        pres[i, t_] = 0
    Z = {v: L.demean(L.cols3(a, v), cell) for v in L.VALS}
    k, s = a.k.values.astype(float), a.position.values.astype(float)
    u = (s - 1) / (k - 1)
    first, last = (s == 1).astype(float), (s == k).astype(float)
    kc = (k - 6) / 4
    sat = np.zeros((len(a), 54)); off = {kk: sum(range(2, kk)) for kk in range(2, 11)}
    sat[np.arange(len(a)), [off[int(x)] + int(y) - 1 for x, y in zip(k, s)]] = 1
    start = np.eye(10)[s.astype(int) - 1]; end = np.eye(10)[(k - s).astype(int)]
    F = {"boundary (first, last)": np.c_[first, last],
         "last only": np.c_[last], "first only": np.c_[first],
         "absolute slot (linear)": np.c_[s],
         "relative position (linear)": np.c_[u],
         "boundary + relative": np.c_[first, last, u],
         "boundary x count": np.c_[first, last, first * kc, last * kc],
         "boundary + next-to-boundary": np.c_[first, last, (s == 2) & (k > 2), (s == k - 1) & (k > 2)].astype(float),
         "slot counted from start": start, "slot counted from end": end,
         "every slot at every count": sat,
         "relative x which companion types are present": np.c_[u[:, None] * pres],
         "boundary + relative x companion types": np.c_[first, last, u[:, None] * pres]}
    w = L.weights(a.k.values)
    res.append(L.analyse(gen, "position", "placement", Z, {n: L.demean(X, cell) for n, X in F.items()}, a.pool.values, w, a.fold.values, a.t.values))
    # behaviour by type: last - interior, first - interior, interior slope (per pool, then over pools), k >= 3
    a["y"] = (0.4 * L.cols3(a, "ya") + 0.6 * L.cols3(a, "yb")).mean(1)
    a["cls"] = np.where(a.position == 1, "first", np.where(a.position == a.k, "last", "interior"))
    a["u"] = u
    b = a[a.k >= 3]
    for band, (k0, k1) in {"all": (3, 10), "k3-5": (3, 5), "k6-10": (6, 10)}.items():
        bb = b[(b.k >= k0) & (b.k <= k1)]
        r = bb.groupby(["pool", "t", "k", "cls"]).y.mean().unstack("cls").groupby(level=[0, 1]).mean()
        r["last_minus_interior"], r["first_minus_interior"] = r["last"] - r["interior"], r["first"] - r["interior"]
        it = bb[(bb.cls == "interior") & (bb.k >= 4)]
        g = [it.pool.values, it.t.values, it.k.values]
        yc, uc = it.y - it.y.groupby(g).transform("mean"), it.u - it.u.groupby(g).transform("mean")
        sl = pd.DataFrame({"a": uc * yc, "b": uc * uc, "pool": it.pool, "t": it.t}).groupby(["pool", "t"]).sum()
        r["interior_slope"] = sl.a / sl.b
        for q in ["last_minus_interior", "first_minus_interior", "interior_slope"]:
            pp = r[q].unstack("t"); pp.columns = [L.TYPES[c] for c in pp.columns]
            x = L.boot_mean(100 * pp); x["measure"], x["band"], x["generator"] = q, band, gen
            beh.append(x)
            allm = L.boot_mean(100 * r[q].groupby(level=0).mean().to_frame("ALL TYPES")); allm["measure"], allm["band"], allm["generator"] = q, band, gen
            beh.append(allm)
    # slot profile by type for the figure (relative position bins), k >= 4
    prof = a[a.k >= 4].assign(e=lambda x: np.where(x.position == 1, "first", np.where(x.position == x.k, "last", np.where(x.position == 2, "second", np.where(x.position == x.k - 1, "next-to-last", "middle")))))
    prof["dev"] = prof.y - prof.groupby(["pool", "subset_id", "rule_id"]).y.transform("mean")
    pf = prof.groupby(["pool", "t", "e"]).dev.mean().unstack("e")
    for t in sorted(prof.t.unique()):
        x = L.boot_mean(100 * pf.xs(t, level="t")); x["measure"], x["band"], x["generator"] = "profile:" + L.TYPES[t], "k>=4", gen
        beh.append(x)
    # ---------------------------------------------------------------- arrangement (relational, slot fixed)
    e = d[d.k >= 3].reset_index(drop=True)
    cell = pd.factorize(pd.MultiIndex.from_frame(e[["pool", "subset_id", "rule_id", "position"]]))[0]
    Z = {v: L.demean(L.cols3(e, v), cell) for v in L.VALS}
    n, T = len(e), len(L.TYPES)
    rows = {q: ([], []) for q in ["before", "prev", "next", "lastslot", "firstslot", "near_before", "near_after"]}
    val = {"near_before": [], "near_after": []}
    pos, kk = e.position.values, e.k.values
    for i, ty in enumerate(e.types.values):
        tl = ty.split("|"); s_ = pos[i]
        for j, tt in enumerate(tl, 1):
            if j == s_:
                continue
            c = L.TIX[tt]
            if j < s_:
                rows["before"][0].append(i); rows["before"][1].append(c)
                rows["near_before"][0].append(i); rows["near_before"][1].append(c); val["near_before"].append(1.0 / (s_ - j))
            else:
                rows["near_after"][0].append(i); rows["near_after"][1].append(c); val["near_after"].append(1.0 / (j - s_))
            if j == s_ - 1: rows["prev"][0].append(i); rows["prev"][1].append(c)
            if j == s_ + 1: rows["next"][0].append(i); rows["next"][1].append(c)
            if j == kk[i]: rows["lastslot"][0].append(i); rows["lastslot"][1].append(c)
            if j == 1: rows["firstslot"][0].append(i); rows["firstslot"][1].append(c)
    X = {}
    for q, (r_, c_) in rows.items():
        m = sp.csr_matrix((val.get(q, np.ones(len(r_))), (r_, c_)), shape=(n, T)).toarray()
        X[q] = L.demean(m, cell)
    F = {"side (each companion type before/after)": X["before"],
         "previous neighbour's type": X["prev"], "next neighbour's type": X["next"],
         "both neighbours' types": np.c_[X["prev"], X["next"]],
         "type in the last slot": X["lastslot"], "type in the first slot": X["firstslot"],
         "side + neighbours": np.c_[X["before"], X["prev"], X["next"]],
         "side + neighbours + last-slot type": np.c_[X["before"], X["prev"], X["next"], X["lastslot"]],
         "proximity (1/distance by side)": np.c_[X["near_before"], X["near_after"]],
         "all relational": np.c_[X["before"], X["prev"], X["next"], X["lastslot"], X["firstslot"], X["near_before"], X["near_after"]]}
    w = L.weights(e.k.values)
    res.append(L.analyse(gen, "position", "arrangement", Z, F, e.pool.values, w, e.fold.values, e.t.values))
    # interpretable pairs: target's rate when companion type B comes before it minus when B comes after (slot fixed)
    zz = (0.4 * Z["ya"] + 0.6 * Z["yb"]).mean(1)
    Bf = sp.csr_matrix((np.ones(len(rows["before"][0])), rows["before"]), shape=(n, T)).toarray()
    Af = sp.csr_matrix((np.ones(len(rows["near_after"][0])), rows["near_after"]), shape=(n, T)).toarray()
    key = e.pool.values * 15 + e.t.values
    for c in range(T):
        nb, na = np.bincount(key, Bf[:, c], 750), np.bincount(key, Af[:, c], 750)
        with np.errstate(all="ignore"):
            diff = np.bincount(key, Bf[:, c] * zz, 750) / nb - np.bincount(key, Af[:, c] * zz, 750) / na
        pp = pd.DataFrame(100 * diff.reshape(50, 15), columns=[f"{L.SHORT[t]} <- {L.SHORT[L.TYPES[c]]}" for t in L.TYPES])
        x = L.boot_mean(pp.dropna(axis=1, how="all")); x["measure"], x["band"], x["generator"] = "before_minus_after", "k>=3", gen
        beh.append(x)
    print(gen, "done", flush=True)
pd.concat(res).to_csv(L.TB / "position_components_train.csv", index=False)
pd.concat(beh).to_csv(L.TB / "position_behaviour_train.csv", index=False)
