# Conditional (within-stratum) likelihood machinery. A stratum = same rule, same configuration, the group's 3 tasks.
# Given the stratum total V, the split of violations over tasks is Fisher's noncentral multivariate hypergeometric
# with log-odds eta_t; anything constant within the stratum cancels.
import numpy as np, pandas as pd
from scipy.special import gammaln, logsumexp
NMAX=20
def build(d, cols):
    d=d.sort_values(['stratum','task_key']).copy()
    d['slot']=d.groupby('stratum').cumcount()
    assert d.slot.max()<=2 and (d.n<=NMAX).all()
    S=d.stratum.nunique(); sid=pd.factorize(d.stratum,sort=True)[0]
    out={'v':np.zeros((S,3)),'n':np.zeros((S,3))}
    out['v'][sid,d.slot]=d.v; out['n'][sid,d.slot]=d.n
    for c in cols:
        a=np.zeros((S,3)); a[sid,d.slot]=d[c].values; out[c]=a
    out['group']=d.groupby(sid).group_id.first().values
    out['type']=d.groupby(sid).type_id.first().values
    out['ntask']=d.groupby(sid).size().values
    V=out['v'].sum(1); N=out['n'].sum(1); out['inf']=(V>0)&(V<N)&(out['ntask']>=2)
    return out
U1,U2=np.meshgrid(np.arange(NMAX+1),np.arange(NMAX+1),indexing='ij'); U1=U1.ravel(); U2=U2.ravel()
def lC(n,k):
    ok=(k>=0)&(k<=n); r=gammaln(n+1)-gammaln(np.clip(k,0,None)+1)-gammaln(np.clip(n-k,0,None)+1)
    return np.where(ok,r,-np.inf)
class Strata:
    """Precomputed support for a fixed set of strata (v,n: S x 3)."""
    def __init__(self,v,n):
        self.v=v; self.n=n; V=v.sum(1)
        self.u=np.stack([np.broadcast_to(U1,(len(v),len(U1))),np.broadcast_to(U2,(len(v),len(U1))),V[:,None]-U1[None]-U2[None]],-1).astype(float)  # S x K x 3
        self.base=lC(n[:,None,0],self.u[...,0])+lC(n[:,None,1],self.u[...,1])+lC(n[:,None,2],self.u[...,2])
        self.obsbase=lC(n,v).sum(1); self.u[~np.isfinite(self.base)]=0
    def ll(self,eta,want_E=False):
        lw=self.base+(self.u*eta[:,None,:]).sum(-1); lz=logsumexp(lw,axis=1)
        ll=self.obsbase+(self.v*eta).sum(1)-lz
        if not want_E: return ll
        w=np.exp(lw-lz[:,None]); return ll,(w[...,None]*self.u).sum(1)
    def fit(self,Z,iters=30):
        """Newton-Raphson for coefficients b with eta = sum b_j Z_j (Z_j: S x 3)."""
        Z=np.stack(Z,-1); k=Z.shape[-1]; b=np.zeros(k)   # S x 3 x k
        uz=np.einsum('skt,stj->skj',self.u,Z)               # S x K x k
        vz=np.einsum('st,stj->sj',self.v,Z).sum(0)
        for _ in range(iters):
            eta=Z@b; lw=self.base+(self.u*eta[:,None,:]).sum(-1); lz=logsumexp(lw,axis=1); w=np.exp(lw-lz[:,None])
            m=np.einsum('sk,skj->sj',w,uz); g=vz-m.sum(0)
            H=np.einsum('sk,skj,skl->jl',w,uz,uz)-np.einsum('sj,sl->jl',m,m)
            step=np.linalg.solve(H+1e-9*np.eye(k),g); b=b+step
            if np.abs(step).max()<1e-6: break
        return b
def logit(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
