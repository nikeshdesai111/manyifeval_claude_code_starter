# Post hoc (chosen after results were seen): Qwen, its four highest-variance rule types by share of prompt x rule pairs with a
# 0.2-0.8 violation rate (pilots/slice_search/tables/viol_summary.csv): number_words, capital_word_frequency, number_bullet_lists,
# english_capital; each alone and pooled. Copy of three_rules.py with gen and subsets changed. 8 comparisons per subset = {NLL, within-stratum AUROC, Brier, ECE} x {TRAIN grouped-CV, TEST},
# B2 -> H2 (and B2 -> A2 as a secondary). Same method as step2_train.py / step3_test.py.
import numpy as np, pandas as pd, json
from common import U, KEYS
from cond import build, Strata, logit
from round2_test import train_rows, test_rows
B=10000; SEED=20261125; gen='qwen'
folds=json.load(open(f'{U}/results/cv_s3/folds.json'))['fold_of_group']
SUB={'number_words':['length_constraints:number_words'],'capital_word_frequency':['change_case:capital_word_frequency'],
     'number_bullet_lists':['detectable_format:number_bullet_lists'],'english_capital':['change_case:english_capital']}
SUB['pooled (4 rules)']=sum(SUB.values(),[])
P3=['B2','H2','RCAP']
def strata(d):
    d=d.copy(); d['stratum']=d.config_id+'|'+d.rule_id
    for p in P3: d['z_'+p]=logit(d[p].values)
    return build(d,['z_'+p for p in P3]+P3)
def stats(A,etas):
    inf=A['inf']; v,n=A['v'],A['n']; S=Strata(v[inf],n[inf]); gid=pd.factorize(A['group'],sort=True)[0]; G=gid.max()+1; gi=gid[inf]
    st={}
    for p,eta in etas.items():
        ll,E=S.ll(eta[inf],True); r=v[inf]/n[inf]; e=E/n[inf]
        st[p]=dict(nll=np.bincount(gi,-ll,G),se=np.bincount(gi,((r-e)**2).sum(1),G),e=e.ravel(),r=r.ravel(),g=np.repeat(gi,3))
        Pp=A[p]; c=np.zeros(len(v)); w=np.zeros(len(v))
        for t in range(3):
            for s in range(3):
                if t!=s: pw=v[:,t]*(n[:,s]-v[:,s]); c+=pw*((Pp[:,t]>Pp[:,s])+0.5*(Pp[:,t]==Pp[:,s])); w+=pw
        st[p]['ac']=np.bincount(gid,c,G); st[p]['aw']=np.bincount(gid,w,G)
        edges=np.unique(np.quantile(st[p]['e'],np.linspace(0,1,11))); b=np.clip(np.searchsorted(edges,st[p]['e'],side='right')-1,0,len(edges)-2); K=len(edges)-1
        idx=st[p]['g']*K+b; st[p]['ece']=[np.bincount(idx,x,G*K).reshape(G,K) for x in (np.ones_like(st[p]['e']),st[p]['e'],st[p]['r'])]
    cnt=np.bincount(gi,np.ones(len(gi)),G)
    def met(w,p):
        s=st[p]; N,Ep,R=s['ece']
        return dict(nll=(w@s['nll'])/(w@cnt),brier=(w@s['se'])/(w@cnt*3),auroc=(w@s['ac'])/(w@s['aw']),ece=np.abs(w@Ep-w@R).sum()/(w@N).sum())
    rng=np.random.default_rng(SEED); W=np.stack([np.bincount(rng.integers(0,G,G),minlength=G) for _ in range(B)]).astype(float)
    return met,W,G,int(inf.sum())
def compare(met,W,base,cand):
    o0,o1=met(np.ones(W.shape[1]),base),met(np.ones(W.shape[1]),cand); bs=[(met(w,base),met(w,cand)) for w in W]
    rows=[]
    for m in ['nll','auroc','brier','ece']:
        sg=1 if m=='auroc' else -1; x=np.array([sg*(b1[m]-b0[m]) for b0,b1 in bs])
        rows.append(dict(metric=m,base_value=o0[m],cand_value=o1[m],gain=sg*(o1[m]-o0[m]),lo=np.percentile(x,2.5),hi=np.percentile(x,97.5),
                         boot_p=max(min(1,2*min((x<=0).mean(),(x>=0).mean())),1/len(x))))
    return rows
tr_all=train_rows(gen,P3); te_all=test_rows(gen)
te_all=te_all.merge(pd.read_parquet(f'{U}/data/eval_s3/predictions/{gen}_obj1.parquet',columns=KEYS+['RCAP']),on=KEYS)
out=[]
for name,T in SUB.items():
    tr=tr_all[tr_all.type_id.isin(T)]; te=te_all[te_all.type_id.isin(T)]
    A=strata(tr); inf=A['inf']; fold=np.array([int(folds[g]) for g in A['group']])
    etas={}; beta_all={}
    SI=Strata(A['v'][inf],A['n'][inf])
    for p in P3:
        eta=np.zeros_like(A['v'])
        for f in sorted(set(fold)):
            trm=inf&(fold!=f); b=Strata(A['v'][trm],A['n'][trm]).fit([A['z_'+p][trm]])[0]; eta[fold==f]=b*A['z_'+p][fold==f]
        etas[p]=eta; beta_all[p]=SI.fit([A['z_'+p][inf]])[0]
    met,W,G,ns=stats(A,etas)
    for c in ['H2','RCAP']:
        for r in compare(met,W,'B2',c): out.append(dict(subset=name,split='TRAIN (grouped CV)',comparison=f'B2 -> {c}',groups=G,informative_strata=ns,**r))
    At=strata(te); met,W,G,ns=stats(At,{p:beta_all[p]*At['z_'+p] for p in P3})
    for c in ['H2','RCAP']:
        for r in compare(met,W,'B2',c): out.append(dict(subset=name,split='TEST (frozen TRAIN beta)',comparison=f'B2 -> {c}',groups=G,informative_strata=ns,**r))
    print(name,'done',flush=True)
R=pd.DataFrame(out); R.to_csv('../tables/four_rules_qwen.csv',index=False)
pd.set_option('display.width',250); print(R[R.comparison=='B2 -> H2'].round(4).to_string(index=False)); print(R[R.comparison=='B2 -> RCAP'].round(4).to_string(index=False))
