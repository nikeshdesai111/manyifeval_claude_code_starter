# General within-stratum evaluation for any set of prediction columns (same method as step2_train.py).
import numpy as np, pandas as pd, json
from common import U
from cond import build, Strata, logit
folds=json.load(open(f'{U}/results/cv_s3/folds.json'))['fold_of_group']
class Eval:
    def __init__(self,d,preds,seed=20261125,B=2000,cross_fit=True):
        d=d.copy(); d['stratum']=d.config_id+'|'+d.rule_id
        for p in preds: d['z_'+p]=logit(d[p].values)
        A=build(d,['z_'+p for p in preds]+preds); self.A=A; inf=A['inf']; self.inf=inf
        v,n=A['v'],A['n']; fold=np.array([int(folds[g]) for g in A['group']])
        self.SI=Strata(v[inf],n[inf]); SF={f:Strata(v[inf&(fold!=f)],n[inf&(fold!=f)]) for f in sorted(set(fold))}
        gid=pd.factorize(A['group'],sort=True)[0]; self.G=gid.max()+1; gi=gid[inf]; self.gid=gid; self.gi=gi
        self.nll={}; self.beta={}
        for p in preds:
            eta=np.zeros_like(v); bs=[]
            for f in sorted(set(fold)):
                tr=inf&(fold!=f); te=fold==f
                b=SF[f].fit([A['z_'+p][tr]])[0] if cross_fit else 1.0; bs.append(b); eta[te]=b*A['z_'+p][te]
            self.nll[p]=-self.SI.ll(eta[inf]); self.beta[p]=np.array(bs)
        self.nll['null']=-self.SI.ll(np.zeros((inf.sum(),3)))
        self.auc={}
        for p in preds:
            P=A[p]; c=np.zeros(len(v)); w=np.zeros(len(v))
            for t in range(3):
                for s in range(3):
                    if t!=s: pw=v[:,t]*(n[:,s]-v[:,s]); c+=pw*((P[:,t]>P[:,s])+0.5*(P[:,t]==P[:,s])); w+=pw
            self.auc[p]=(np.bincount(gid,c,self.G),np.bincount(gid,w,self.G))
        self.cnt=np.bincount(gi,np.ones(len(gi)),self.G)
        self.gnll={p:np.bincount(gi,x,self.G) for p,x in self.nll.items()}
        rng=np.random.default_rng(seed); self.W=np.stack([np.bincount(rng.integers(0,self.G,self.G),minlength=self.G) for _ in range(B)]).astype(float)
        self.groups=np.array(sorted(set(A['group'])))
    def level(self,p):
        r=dict(pred=p,nll=self.gnll[p].sum()/self.cnt.sum())
        if p in self.auc: c,w=self.auc[p]; r['auc']=c.sum()/w.sum(); x=(self.W@c)/(self.W@w); r['auc_lo'],r['auc_hi']=np.percentile(x,[2.5,97.5])
        if p in self.beta: r['beta_mean']=self.beta[p].mean()
        return r
    def gap(self,base,cand,perm=False):
        dn=self.gnll[base]-self.gnll[cand]; o=dn.sum()/self.cnt.sum(); x=(self.W@dn)/(self.W@self.cnt)
        r=dict(base=base,cand=cand,dnll=o,dnll_lo=np.percentile(x,2.5),dnll_hi=np.percentile(x,97.5),dnll_p=max(min(1,2*min((x<=0).mean(),(x>=0).mean())),1/len(x)))
        if base in self.auc and cand in self.auc:
            cb,wb=self.auc[base]; cc,wc=self.auc[cand]; o2=cc.sum()/wc.sum()-cb.sum()/wb.sum(); y=(self.W@cc)/(self.W@wc)-(self.W@cb)/(self.W@wb)
            r.update(dauc=o2,dauc_lo=np.percentile(y,2.5),dauc_hi=np.percentile(y,97.5))
        r['strata']=int(self.cnt.sum()); r['groups']=int((self.cnt>0).sum())
        return r
    def gap_dropgroup(self,base,cand):
        dn=self.gnll[base]-self.gnll[cand]; tot=dn.sum(); c=self.cnt.sum()
        return pd.DataFrame(dict(group=self.groups,dnll_without=(tot-dn)/(c-self.cnt)))
