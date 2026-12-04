"""Group-bootstrap (50 TRAIN groups, 300 draws) of probe-minus-baseline AUROC gaps for forgotten vs attempted.
Only cells (type x k x position) with >=10 forgotten AND >=10 attempted AND >=10 pass responses are used, so both
outcomes are scored on the same cells with equal cell weight. letter_frequency is analysed separately; quirks,
near misses and unclear cases are dropped from each comparison (they are neither positive nor negative)."""
import pandas as pd, numpy as np, sys
sys.path.insert(0,'code'); from analyze import wauc
W='/home/user/fva'; P=['B2','H2','RCAP','H1']; NB=300
def prep(C):
    ok=C.groupby(['typ','k','position'])[['forgotten','attempted','pass']].sum()
    ok=ok[(ok>=10).all(1)].index
    C=C.set_index(['typ','k','position']).loc[ok].reset_index()
    return C
def stats(C,w):
    out={}
    for o in ['forgotten','attempted']:
        acc={p:[] for p in P}
        for _,c in C.groupby(['typ','k','position']):
            ww=w[c.gi.values]; pos=c[o].values*ww; neg=c['pass'].values*ww
            for p in P: acc[p].append(wauc(c[p].values,pos,neg))
        for p in P: out[(o,p)]=np.nanmean(acc[p])
    return out
def run(C,label,gen,rng):
    C=prep(C)
    if C.empty: return []
    gs=np.array(sorted(C.group_id.unique())); C['gi']=np.searchsorted(gs,C.group_id)
    pt=stats(C,np.ones(len(gs)))
    bs=[]
    for b in range(NB):
        w=np.bincount(rng.integers(0,len(gs),len(gs)),minlength=len(gs)).astype(float); bs.append(stats(C,w))
    rows=[]
    for p in ['H2','RCAP','H1']:
        def f(d,o): return d[(o,p)]-d[(o,'B2')]
        for name,fn in [('gap_forgotten',lambda d:f(d,'forgotten')),('gap_attempted',lambda d:f(d,'attempted')),('forgotten_minus_attempted',lambda d:f(d,'forgotten')-f(d,'attempted'))]:
            v=np.array([fn(d) for d in bs])
            rows.append(dict(model=gen,slice=label,probe=p,stat=name,est=fn(pt),lo=np.nanpercentile(v,2.5),hi=np.nanpercentile(v,97.5),cells=C.groupby(['typ','k','position']).ngroups,
                             n_forgotten=int(C.forgotten.sum()),n_attempted=int(C.attempted.sum())))
    for o in ['forgotten','attempted']:
        for p in P: rows.append(dict(model=gen,slice=label,probe=p,stat='auc_'+o,est=pt[(o,p)],cells=C.groupby(['typ','k','position']).ngroups))
    return rows
if __name__=='__main__':
    rng=np.random.default_rng(20261125); res=[]
    for gen in ['llama','qwen']:
        C=pd.read_parquet(f'{W}/counts_{gen}.parquet'); X=C[C.typ!='letter_frequency']
        for lab,sub in [('all (no letter_freq)',X),('k=1-2',X[X.k<=2]),('k=4-5',X[X.k>=4]),('position 1-2',X[X.position<=2]),('position 4-5',X[X.position>=4]),
                        ('letter_frequency',C[C.typ=='letter_frequency'])]:
            res+=run(sub,lab,gen,rng); print(gen,lab,flush=True)
    R=pd.DataFrame(res); R.to_csv(f'{W}/tables_gap_boot.csv',index=False)
    pd.set_option('display.width',250)
    print(R[R.stat.str.startswith(('gap','forg'))].round(3).to_string())
