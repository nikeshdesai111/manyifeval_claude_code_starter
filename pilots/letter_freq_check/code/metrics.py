import numpy as np, pandas as pd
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
def wbrier(p,v,n):
    return float(((v*(1-p)**2+(n-v)*p**2)).sum()/n.sum())
def wece(p,v,n,edges=None,nb=10):
    if edges is None:
        edges=np.unique(np.quantile(p,np.linspace(0,1,nb+1)))
    if len(edges)<2: return float(abs((p*n).sum()-v.sum())/n.sum())
    b=np.clip(np.searchsorted(edges,p,side='right')-1,0,len(edges)-2)
    N=np.bincount(b,n,len(edges)-1); P=np.bincount(b,p*n,len(edges)-1); V=np.bincount(b,v,len(edges)-1)
    m=N>0; return float((np.abs(P[m]-V[m])).sum()/N.sum())
MET={'nll':wnll,'auroc':wauc,'brier':wbrier,'ece':wece}
def allm(p,v,n): return {k:f(p,v,n) for k,f in MET.items()}
# gaps oriented so positive favours the candidate
def gaps(c,b,v,n):
    a=allm(c,v,n); z=allm(b,v,n)
    return {'nll':z['nll']-a['nll'],'auroc':a['auroc']-z['auroc'],'brier':z['brier']-a['brier'],'ece':z['ece']-a['ece']}
def boot_gaps(g,cand,comp,B,seed):
    v=g.v.values.astype(float); n=g.n.values.astype(float); C=g[cand].values; Z=g[comp].values
    gid=pd.factorize(g.group_id)[0]; G=gid.max()+1; idx=[np.where(gid==i)[0] for i in range(G)]
    rng=np.random.default_rng(seed); out={k:np.empty(B) for k in MET}
    for i in range(B):
        ii=np.concatenate([idx[j] for j in rng.integers(0,G,G)])
        r=gaps(C[ii],Z[ii],v[ii],n[ii])
        for k in r: out[k][i]=r[k]
    return out
def perm_p(g,cand,comp,B,seed,metric='auroc'):
    v=g.v.values.astype(float); n=g.n.values.astype(float); C=g[cand].values; Z=g[comp].values
    gid=pd.factorize(g.group_id)[0]; G=gid.max()+1; rng=np.random.default_rng(seed)
    obs=gaps(C,Z,v,n)[metric]; cnt=0
    for i in range(B):
        f=(rng.random(G)<0.5)[gid]; X=np.where(f,Z,C); Y=np.where(f,C,Z)
        cnt+=abs(gaps(X,Y,v,n)[metric])>=abs(obs)
    return (1+cnt)/(B+1)
def summarize(obs,bs):
    r={}
    for k in obs:
        lo,hi=np.percentile(bs[k],[2.5,97.5]); p=max(min(1,2*min((bs[k]<=0).mean(),(bs[k]>=0).mean())),1/len(bs[k]))
        r[k]=obs[k]; r[k+'_lo']=lo; r[k+'_hi']=hi; r[k+'_p']=p
    return r
