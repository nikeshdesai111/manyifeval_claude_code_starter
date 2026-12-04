# POST HOC (asked by Nicky 2026-11-26 after seeing the band results): rule x task interaction metric
# (pilots/rule_task_interaction, within-stratum = same rule + same configuration, the group's 3 tasks) split by difficulty band.
# Stratum difficulty = violation rate of the same rule over the group's OTHER configurations (all 3 tasks), so the
# stratum's own labels are not used. Bands: easy <10%, medium 10-90%, hard >=90%. TRAIN grouped CV only.
# 8 comparisons per band = {NLL, within-stratum cross-task AUROC, Brier, ECE} for B2->H2 and B2->RCAP; beta cross-fitted in each band.
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import importlib.util as iu
def _imp(name,path):
    sp=iu.spec_from_file_location(name,path); m=iu.module_from_spec(sp); sp.loader.exec_module(m); return m
_c=_imp('db_common','/mnt/project-files/pilots/difficulty_band/code/common.py'); load_train=_c.load_train; U=_c.U
_k=_imp('rti_cond','/mnt/project-files/pilots/rule_task_interaction/code/cond.py'); build,Strata,logit=_k.build,_k.Strata,_k.logit
B=int(sys.argv[1]) if len(sys.argv)>1 else 2000; SEED=20261126
folds=json.load(open(f'{U}/results/cv_s3/folds.json'))['fold_of_group']
P3=['B2','H2','RCAP']
def strata(d):
    d=d.copy(); d['stratum']=d.config_id+'|'+d.rule_id
    for p in P3: d['z_'+p]=logit(d[p].values)
    return build(d,['z_'+p for p in P3]+P3)
def stats(A,etas):
    inf=A['inf']; v,n=A['v'],A['n']; S=Strata(v[inf],n[inf]); gid=pd.factorize(A['group'],sort=True)[0]; G=gid.max()+1; gi=gid[inf]
    st={}
    for p,eta in etas.items():
        ll,E=S.ll(eta[inf],True); r=v[inf]/n[inf]; e=E/n[inf]; msk=(n[inf]>0)
        st[p]=dict(nll=np.bincount(gi,-ll,G),se=np.bincount(gi,(((r-e)**2)*msk).sum(1),G),nc=np.bincount(gi,msk.sum(1),G),
                   e=e[msk],r=r[msk],g=np.repeat(gi,msk.sum(1)))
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
        return dict(nll=(w@s['nll'])/(w@cnt),brier=(w@s['se'])/(w@s['nc']),auroc=(w@s['ac'])/(w@s['aw']),ece=np.abs(w@Ep-w@R).sum()/(w@N).sum())
    rng=np.random.default_rng(SEED); W=np.stack([np.bincount(rng.integers(0,G,G),minlength=G) for _ in range(B)]).astype(float)
    return met,W,G,int(inf.sum())
def compare(met,W,base,cand):
    one=np.ones(W.shape[1]); o0,o1=met(one,base),met(one,cand); bs=[(met(w,base),met(w,cand)) for w in W]
    rows=[]
    for m in ['nll','auroc','brier','ece']:
        sg=1 if m=='auroc' else -1; x=np.array([sg*(b1[m]-b0[m]) for b0,b1 in bs]); x=x[np.isfinite(x)]
        rows.append(dict(metric=m,base_value=o0[m],cand_value=o1[m],gain=sg*(o1[m]-o0[m]),lo=np.percentile(x,2.5),hi=np.percentile(x,97.5),
                         boot_p=max(min(1,2*min((x<=0).mean(),(x>=0).mean())),1/len(x)),nboot=len(x)))
    return rows
out=[]
for gen in ['llama','qwen']:
    d=load_train(gen)
    g=d.groupby(['group_id','rule_id'])[['v','n']].transform('sum'); s=d.groupby(['config_id','rule_id'])[['v','n']].transform('sum')
    d['SD']=(g.v-s.v)/(g.n-s.n)                                    # same rule, other configurations of the group
    assert (d.groupby(['config_id','rule_id']).SD.nunique()==1).all()
    d['band']=np.select([d.SD<0.10,d.SD<0.90],['easy','medium'],'hard')
    for band in ['easy','medium','hard','all']:
        tr=d if band=='all' else d[d.band==band]
        A=strata(tr); inf=A['inf']; fold=np.array([int(folds[x]) for x in A['group']])
        etas={}
        for p in P3:
            eta=np.zeros_like(A['v'])
            for f in sorted(set(fold)):
                trm=inf&(fold!=f); bb=Strata(A['v'][trm],A['n'][trm]).fit([A['z_'+p][trm]])[0]; eta[fold==f]=bb*A['z_'+p][fold==f]
            etas[p]=eta
        met,W,G,ns=stats(A,etas)
        viol=tr.v.sum()/tr.n.sum()
        for c in ['H2','RCAP']:
            for r in compare(met,W,'B2',c):
                out.append(dict(model=gen,band=band,comparison=f'B2 -> {c}',rows=len(tr),viol=viol,groups=G,strata=len(inf),informative_strata=ns,**r))
        print(gen,band,'rows',len(tr),'informative strata',ns,'groups',G,flush=True)
R=pd.DataFrame(out); R.to_csv('../tables/train_rti_by_band.csv',index=False)
pd.set_option('display.width',250); print(R.round(4).to_string(index=False))
