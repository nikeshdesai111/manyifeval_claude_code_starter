# Probe-minus-B2 gap per k, per (k, position) cell, and slopes, with group-bootstrap CIs.
import sys, numpy as np, pandas as pd
from common import *
SPLIT=sys.argv[1]; B=int(sys.argv[2]); SEED=20261125
SUBSETS={'all':lambda d:np.ones(len(d),bool),'format':lambda d:d.type_id.isin(FORMAT).values,
         'all_minus_letter':lambda d:(d.type_id!='keywords:letter_frequency').values}
PROBES=['H2','RCAP']; MET=['nll','auroc','brier','ece']
KS=np.arange(1,6)
def slope_k(gk):            # OLS slope of gap on k, equal weight on k=1..5
    x=KS-KS.mean(); return float((x*(gk-gk.mean())).sum()/(x*x).sum())
def slope_pos(cells):       # gap_cell = a_k + b*position over k>=2 cells (k fixed effects), equal weight per cell
    num=den=0.0
    for k in range(2,6):
        pos=np.arange(1,k+1); g=np.array([cells[(k,p)] for p in pos]); x=pos-pos.mean()
        num+=(x*(g-g.mean())).sum(); den+=(x*x).sum()
    return num/den
def compute(C,w=None):
    out={}
    for key,c in C.items():
        if w is not None: wr=w[c.gid]
        else: wr=None
        mb=c.metrics('B2',wr); out[(key,'B2')]=mb
        for p in PROBES+['REF_structure']:
            mc=c.metrics(p,wr); out[(key,p)]=mc
    return out
rows=[]; slopes=[]
for gen in ['llama','qwen']:
    d=load_train(gen) if SPLIT=='train' else load_test(gen)
    d['gidx']=pd.factorize(d.group_id)[0]; G=d.gidx.max()+1
    for sub,f in SUBSETS.items():
        s=d[f(d)].reset_index(drop=True)
        C={}
        for k in range(1,6): C[('k',k)]=Cell(s[s.k==k],PREDS)
        for (k,p),c in s.groupby(['k','position']): C[('kp',k,p)]=Cell(c,PREDS)
        for p in range(1,6): C[('pos',p)]=Cell(s[s.position==p],PREDS)   # marginal position (confounded with k; descriptive only)
        def summ(o):
            r={}
            for pr in PROBES:
                for m in MET:
                    gk=np.array([gap(o[(('k',k),pr)],o[(('k',k),'B2')])[m] for k in KS])
                    cells={(k,p):gap(o[(('kp',k,p),pr)],o[(('kp',k,p),'B2')])[m] for k in KS for p in range(1,k+1)}
                    g5=np.array([cells[(5,p)] for p in range(1,6)])
                    r[(pr,m,'k_slope')]=slope_k(gk); r[(pr,m,'pos_slope_within_k')]=slope_pos(cells)
                    r[(pr,m,'pos_slope_k5_only')]=slope_k(g5); r[(pr,m,'k5_minus_k1')]=gk[4]-gk[0]
            return r
        obs=compute(C); so=summ(obs)
        rng=np.random.default_rng(SEED); bs={key:np.empty(B) for key in so}
        for b in range(B):
            w=np.bincount(rng.integers(0,G,G),minlength=G).astype(float)
            sb=summ(compute(C,w))
            for key in so: bs[key][b]=sb[key]
        for key,val in so.items():
            x=bs[key]; lo,hi=np.nanpercentile(x,[2.5,97.5]); pv=max(min(1,2*min((x<=0).mean(),(x>=0).mean())),1/B)
            slopes.append(dict(split=SPLIT,gen=gen,subset=sub,probe=key[0],metric=key[1],statistic=key[2],estimate=val,ci_lo=lo,ci_hi=hi,p_two_sided=pv,groups=G,B=B))
        for key,c in C.items():
            base=dict(split=SPLIT,gen=gen,subset=sub,slice=key[0],k=key[1] if key[0]!='pos' else None,position=(key[2] if key[0]=='kp' else key[1] if key[0]=='pos' else None),
                      rows=len(c.v),responses=int(c.n.sum()),viol_rate=c.v.sum()/c.n.sum())
            for p in ['REF_structure','B2']+PROBES:
                rows.append(dict(base,kind='metric',predictor=p,**{m:obs[(key,p)][m] for m in MET}))
            for p in PROBES:
                rows.append(dict(base,kind='gap_vs_B2',predictor=p,**gap(obs[(key,p)],obs[(key,'B2')])))
        print(gen,sub,'done',flush=True)
pd.DataFrame(rows).to_csv(f'../tables/{SPLIT}_by_k_position.csv',index=False)
pd.DataFrame(slopes).to_csv(f'../tables/{SPLIT}_slopes.csv',index=False)
