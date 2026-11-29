import numpy as np, pandas as pd, load, sys
def wauc(p, v, n):
    # AUROC over response x rule outcomes: each row has v positives, n-v negatives, score p
    pos=v.astype(float); neg=(n-v).astype(float)
    if pos.sum()==0 or neg.sum()==0: return np.nan
    o=np.argsort(p,kind='mergesort'); p=p[o]; pos=pos[o]; neg=neg[o]
    # handle ties by grouping
    u,idx=np.unique(p,return_inverse=True)
    P=np.bincount(idx,pos); N=np.bincount(idx,neg)
    cn=np.cumsum(N)-N
    return float(((P*(cn+0.5*N)).sum())/(pos.sum()*neg.sum()))
def wnll(p,v,n):
    p=np.clip(p,1e-6,1-1e-6); return float(-(v*np.log(p)+(n-v)*np.log(1-p)).sum()/n.sum())
CAND=['H2','RCAP','B2+H1+A1']
def cellstats(c):
    v=c.v.values; n=c.n.values; out={'rows':len(c),'groups':c.group_id.nunique(),'viol':v.sum()/n.sum(),'viols':int(v.sum())}
    for m in ['B2','REF_structure','H1','XH1']+CAND:
        out['auc_'+m]=wauc(c[m].values,v,n); out['nll_'+m]=wnll(c[m].values,v,n)
    return out
if __name__=='__main__':
    res=[]
    for gen in ['llama','qwen']:
        d=load.load(gen); d.to_parquet(f'd_{gen}.parquet')
        rng=np.random.default_rng(20261125)
        groups=np.array(sorted(d.group_id.unique()))
        for rep in range(20):
            A=set(rng.permutation(groups)[:25])
            d['half']=np.where(d.group_id.isin(A),'A','B')
            for (t,k,pos,h),c in d.groupby(['type_id','k','position','half']):
                s=cellstats(c); s.update(gen=gen,type=t.split(':')[1],k=k,pos=pos,half=h,rep=rep); res.append(s)
        print(gen,'done',flush=True)
    pd.DataFrame(res).to_parquet('cells.parquet')
