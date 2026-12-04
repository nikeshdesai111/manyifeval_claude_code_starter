import pandas as pd, numpy as np
from slice import wauc, wnll
B=10000
def run(gen,t,a,b,seed):
    d=pd.read_parquet(f'd_{gen}.parquet'); g=d[d.type_id.str.endswith(':'+t)].reset_index(drop=True)
    v=g.v.values; n=g.n.values; A=g[a].values; Bb=g[b].values
    gid=pd.factorize(g.group_id)[0]; G=gid.max()+1
    idx=[np.where(gid==i)[0] for i in range(G)]
    obs=wauc(A,v,n)-wauc(Bb,v,n); obs_nll=wnll(Bb,v,n)-wnll(A,v,n)
    rng=np.random.default_rng(seed)
    bs=np.empty(B); bsn=np.empty(B)
    for i in range(B):
        ii=np.concatenate([idx[j] for j in rng.integers(0,G,G)])
        bs[i]=wauc(A[ii],v[ii],n[ii])-wauc(Bb[ii],v[ii],n[ii])
        bsn[i]=wnll(Bb[ii],v[ii],n[ii])-wnll(A[ii],v[ii],n[ii])
    # paired permutation: swap the two predictors' scores within whole groups
    pm=np.empty(B)
    for i in range(B):
        flip=rng.random(G)<0.5; f=flip[gid]
        X=np.where(f,Bb,A); Y=np.where(f,A,Bb)
        pm[i]=wauc(X,v,n)-wauc(Y,v,n)
    p_perm=(1+np.sum(np.abs(pm)>=abs(obs)))/(B+1)
    p_boot=min(1.0,2*min((bs<=0).mean(),(bs>=0).mean())); p_boot=max(p_boot,1/B)
    return dict(gen=gen,rule=t,candidate=a,comparator=b,groups=G,rows=len(g),violations=int(v.sum()),viol_rate=v.sum()/n.sum(),
        auc_candidate=wauc(A,v,n),auc_comparator=wauc(Bb,v,n),auc_gap=obs,ci_lo=np.percentile(bs,2.5),ci_hi=np.percentile(bs,97.5),
        p_boot_two_sided=p_boot,p_perm_two_sided=p_perm,nll_reduction=obs_nll,nll_ci_lo=np.percentile(bsn,2.5),nll_ci_hi=np.percentile(bsn,97.5))
rows=[]
for gen,t in [('qwen','quotation'),('llama','number_bullet_lists')]:
    for a,b in [('H2','B2'),('H1','B2'),('H1','XH1'),('XH1','B2'),('RCAP','B2')]:
        r=run(gen,t,a,b,20261125); rows.append(r); print({k:(round(x,4) if isinstance(x,float) else x) for k,x in r.items()},flush=True)
pd.DataFrame(rows).to_csv('/mnt/project-files/pilots/slice_search/tables/two_claims_stats.csv',index=False)
