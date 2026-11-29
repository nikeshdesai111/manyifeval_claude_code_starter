"""Probe vs text baseline on letter_frequency, with the baseline given the rule explicitly.
Arms (all scored per response x rule):
  raw     : B2, H2, RCAP (= A2) as saved.
  EXPL    : explicit rule features only.  AUG_X : logit(X) + explicit features, refit on letter_frequency rows.
  AUGT_X  : AUG_X + task-level natural-frequency 'oracle' features (needs same-task generations).
Explicit features: is_less, log N, log nat_corpus, r=log(nat_corpus/N), is_less*r, (1-is_less)*r.
Oracle extras   : log nat_task, logit p_ok_task, is_less*log(nat_task/N), (1-is_less)*log(nat_task/N).
Stacker: L2 logistic (C=1, standardized), binomial weights v / n-v. TRAIN: out-of-fold over results/cv_s3 folds.
TEST: fit on all TRAIN rows (raw OOF scores as inputs), applied to TEST scores. Nothing is tuned."""
import numpy as np, pandas as pd, sys, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from metrics import wauc, wnll, wbrier, wece
W='/home/user/lfc/work'
def lg(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def expl(d,oracle=False):
    il=(d.relation=='less than').astype(float).values; r=np.log(d.nat_corpus/d.N).values
    X=[il,np.log(d.N),np.log(d.nat_corpus),r,il*r,(1-il)*r]
    if oracle:
        rt=np.log(np.maximum(d.nat_task,0.05)/d.N).values
        X+=[np.log(np.maximum(d.nat_task,0.05)),lg(np.clip(d.p_ok_task,0.01,0.99)),il*rt,(1-il)*rt]
    return np.column_stack(X)
def design(d,arm):
    if arm=='EXPL': return expl(d)
    if arm=='EXPLT': return expl(d,True)
    kind,x=arm.split('_',1)
    return np.column_stack([lg(d[x].values),expl(d,kind=='AUGT')])
def fit(X,v,n):
    sc=StandardScaler().fit(X); A=sc.transform(X)
    lr=LogisticRegression(C=1.0,max_iter=2000).fit(np.vstack([A,A]),np.r_[np.ones(len(A)),np.zeros(len(A))],sample_weight=np.r_[v,n-v])
    return lambda Z: lr.predict_proba(sc.transform(Z))[:,1]
ARMS=['EXPL','EXPLT']+[f'{k}_{x}' for k in ['AUG','AUGT'] for x in ['B2','H2','RCAP']]
def stack(tr,te=None):
    out={}
    for a in ARMS:
        if te is None:
            p=np.empty(len(tr))
            for f in range(5):
                m=(tr.fold==f).values; p[m]=fit(design(tr[~m],a),tr.v[~m].values,tr.n[~m].values)(design(tr[m],a))
        else: p=fit(design(tr,a),tr.v.values,tr.n.values)(design(te,a))
        out[a]=p
    return pd.DataFrame(out,index=(tr if te is None else te).index)
def within_rule_auc(p,d):
    a=[wauc(p[m],d.v.values[m],d.n.values[m]) for m in [(d.rule_id==r).values for r in d.rule_id.unique()]]
    return float(np.nanmean(a))
def calib(p,v,n):
    z=lg(p)[:,None]; lr=LogisticRegression(C=1e6,max_iter=1000).fit(np.vstack([z,z]),np.r_[np.ones(len(z)),np.zeros(len(z))],sample_weight=np.r_[v,n-v])
    return float(lr.coef_[0,0]),float(lr.intercept_[0])
def mets(p,d):
    v=d.v.values.astype(float); n=d.n.values.astype(float)
    return dict(nll=wnll(p,v,n),auroc=wauc(p,v,n),brier=wbrier(p,v,n),ece=wece(p,v,n),wr_auroc=within_rule_auc(p,d))
SIGN={'nll':-1,'auroc':1,'brier':-1,'ece':-1,'wr_auroc':1}   # gap = candidate better if positive
PAIRS=[('B2','H2'),('B2','RCAP'),('AUG_B2','AUG_H2'),('AUG_B2','AUG_RCAP'),('AUG_B2','H2'),('AUG_B2','RCAP'),
       ('AUGT_B2','AUGT_H2'),('AUGT_B2','AUGT_RCAP'),('B2','AUG_B2'),('B2','AUGT_B2'),
       ('EXPL','AUG_B2'),('EXPL','AUG_H2'),('EXPL','AUG_RCAP'),('EXPLT','AUGT_B2'),('EXPLT','AUGT_H2'),('EXPLT','AUGT_RCAP'),('B2','EXPL')]
def evaluate(d,tag,B,seed):
    rows=[]; preds=['B2','H2','RCAP','REF_structure']+ARMS
    gid=pd.factorize(d.group_id)[0]; G=gid.max()+1; idx=[np.where(gid==i)[0] for i in range(G)]
    rng=np.random.default_rng(seed); draws=[np.concatenate([idx[j] for j in rng.integers(0,G,G)]) for _ in range(B)]
    for sub in ['all','at least','less than']:
        m=np.ones(len(d),bool) if sub=='all' else (d.relation==sub).values
        s=d[m].reset_index(drop=True); sg=pd.factorize(s.group_id)[0]; Gs=sg.max()+1; si=[np.where(sg==i)[0] for i in range(Gs)]
        r2=np.random.default_rng(seed); sd=[np.concatenate([si[j] for j in r2.integers(0,Gs,Gs)]) for _ in range(B)]
        base=dict(split=tag,subset=sub,rows=len(s),groups=Gs,viol_rate=s.v.sum()/s.n.sum())
        M={p:mets(s[p].values,s) for p in preds}
        for p in preds:
            sl,ic=calib(s[p].values,s.v.values.astype(float),s.n.values.astype(float))
            rows.append(dict(base,kind='metric',predictor=p,**M[p],cal_slope=sl,cal_int=ic))
        BS={p:[mets(s[p].values[ii],s.iloc[ii]) for ii in sd] for p in set(x for pr in PAIRS for x in pr)}
        for a,b in PAIRS:
            r=dict(base,kind='gap',predictor=f'{a}->{b}')
            for k,sgn in SIGN.items():
                obs=sgn*(M[b][k]-M[a][k]); bs=np.array([sgn*(BS[b][i][k]-BS[a][i][k]) for i in range(B)])
                lo,hi=np.nanpercentile(bs,[2.5,97.5]); pv=max(min(1,2*min(np.nanmean(bs<=0),np.nanmean(bs>=0))),1/B)
                r.update({k:obs,k+'_lo':lo,k+'_hi':hi,k+'_p':pv})
            rows.append(r)
    return rows
if __name__=='__main__':
    split=sys.argv[1]; B=int(sys.argv[2]) if len(sys.argv)>2 else 2000
    out=[]
    gens=sys.argv[3:] or ['llama','qwen']
    for gen in gens:
        tr=pd.read_parquet(f'{W}/lf_{gen}_train.parquet')
        if split=='train': d=tr; d=pd.concat([d,stack(tr)],axis=1)
        else: te=pd.read_parquet(f'{W}/lf_{gen}_test.parquet'); d=pd.concat([te,stack(tr,te)],axis=1)
        d.to_parquet(f'{W}/scored_{gen}_{split}.parquet')
        for r in evaluate(d,split,B,20261125): out.append(dict(gen=gen,**r))
        print(gen,'done',flush=True)
    pd.DataFrame(out).to_csv(f'{W}/lf_{split}'+('' if len(gens)==2 else '_'+gens[0])+'.csv',index=False)
