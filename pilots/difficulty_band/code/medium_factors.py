# POST HOC (asked by Nicky 2026-11-26): inside the medium band (D1 10-90%), does the H2/RCAP - B2 gain vary with
# k, rule position or companion rules? TRAIN grouped CV only. Group bootstrap.
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from common import load_train, gap, is_mid, U
B=int(sys.argv[1]) if len(sys.argv)>1 else 300; SEED=20261126
MET=['auroc_wt','auroc','rel_nll','rel_brier']; PROBES=['H2','RCAP']
FORMAT={'detectable_format:title','detectable_format:number_bullet_lists','detectable_content:number_placeholders','startend:quotation'}
def prep(gen):
    d=load_train(gen); d=d[is_mid(d.D1)].reset_index(drop=True)
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','ordered_type_ids'])
    d=d.merge(P,on='prompt_id',validate='many_to_one')
    types=sorted(d.type_id.unique()); ot=d.ordered_type_ids.map(lambda x:list(x))
    comp={T:np.array([(T in o) for o in ot])&(d.type_id.values!=T) for T in types}   # T is a companion (another rule in the prompt)
    fmt=np.array([any((t in FORMAT) for i,t in enumerate(o) if i!=p-1) for o,p in zip(ot,d.position)])
    d['gidx']=pd.factorize(d.group_id)[0]
    cells={}
    for k in range(1,6): cells[('k',k)]=(d.k==k).values
    for k in range(2,6):
        for p in range(1,k+1): cells[('kpos',(k,p))]=((d.k==k)&(d.position==p)).values
    for k in range(2,6):
        for f in [0,1]: cells[('fmt',(k,f))]=((d.k==k)&(fmt==bool(f))).values
        for T in types:
            notT=(d.k==k).values&(d.type_id.values!=T)
            cells[('comp',(T,k,1))]=notT&comp[T]; cells[('comp',(T,k,0))]=notT&~comp[T]
    return d,cells,types
def evaluate(d,cells,w):
    out={}
    for key,m in cells.items():
        if m.sum()==0: continue
        sub=d[m]; ww=None if w is None else w[m]
        for p in PROBES:
            r=gap(sub,p,'B2',ww); out[(key,p)]=np.array([r[x] for x in MET])
    return out
def stats(o,types):
    S={}
    for p in PROBES:
        g=lambda key: o.get((key,p),np.full(len(MET),np.nan))
        kk=np.arange(1,6); Y=np.stack([g(('k',k)) for k in kk]); S[('k_slope',p)]=np.polyfit(kk,Y,1)[0]
        # position slope with separate intercept per k (k>=2)
        X=[];Yp=[]
        for k in range(2,6):
            for q in range(1,k+1): X.append([q]+[1.0*(k==j) for j in range(2,6)]); Yp.append(g(('kpos',(k,q))))
        X=np.array(X); Yp=np.stack(Yp); ok=np.isfinite(Yp).all(1)
        S[('pos_slope',p)]=np.linalg.lstsq(X[ok],Yp[ok],rcond=None)[0][0]
        S[('fmt_present_minus_absent',p)]=np.nanmean([g(('fmt',(k,1)))-g(('fmt',(k,0))) for k in range(2,6)],0)
        for T in types:
            S[('comp:'+T,p)]=np.nanmean([g(('comp',(T,k,1)))-g(('comp',(T,k,0))) for k in range(2,6)],0)
    return S
def boot(args):
    gen,i=args; d,cells,types=DATA[gen]; G=d.gidx.max()+1
    w=np.bincount(np.random.default_rng(SEED+i).integers(0,G,G),minlength=G)[d.gidx.values].astype(float)
    return stats(evaluate(d,cells,w),types)
DATA={g:prep(g) for g in ['llama','qwen']}
if __name__=='__main__':
    rows=[]; cellrows=[]
    for gen,(d,cells,types) in DATA.items():
        o=evaluate(d,cells,None); S=stats(o,types)
        for (key,p),v in o.items():
            cellrows.append(dict(model=gen,factor=key[0],level=str(key[1]),probe=p,rows=int(cells[key].sum()),**dict(zip(MET,v))))
        with Pool(4) as pool: bs=pool.map(boot,[(gen,i) for i in range(B)])
        for key,v in S.items():
            X=np.stack([b[key] for b in bs])
            for j,m in enumerate(MET):
                x=X[:,j]; x=x[np.isfinite(x)]; lo,hi=np.percentile(x,[2.5,97.5]); pv=max(min(1,2*min((x<=0).mean(),(x>=0).mean())),1/len(x))
                rows.append(dict(model=gen,statistic=key[0],probe=key[1],metric=m,value=v[j],lo=lo,hi=hi,p=pv,nboot=len(x)))
        print(gen,'done',flush=True)
    pd.DataFrame(cellrows).to_csv('../tables/train_medium_cells.csv',index=False)
    R=pd.DataFrame(rows); R.to_csv('../tables/train_medium_factors.csv',index=False)
    pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
    print(R[R.metric.isin(['auroc_wt','rel_nll'])].round(4).to_string(index=False))
