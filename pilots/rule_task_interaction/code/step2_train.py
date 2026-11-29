# Step 2: planned TRAIN test (prespec_train.md). Run once per model.
import numpy as np, pandas as pd, json, sys
from common import U, KEYS, train_labels
from cond import build, Strata, logit
PRED=['B2','H2','RCAP','REF_structure']; B=2000; SEED=20261125
sel=pd.read_csv('../tables/step1_type_selection.csv'); folds=json.load(open(f'{U}/results/cv_s3/folds.json'))['fold_of_group']
def load(gen):
    d=train_labels(gen)
    # task general difficulty: same task, the group's other rules (all configs)
    tv=d.groupby(['group_id','task_key','rule_id'])[['v','n']].sum().reset_index()
    tt=tv.groupby(['group_id','task_key'])[['v','n']].transform('sum')
    tv['taskmain']=logit((tt.v-tv.v+0.5)/(tt.n-tv.n+1))
    d=d.merge(tv[['group_id','task_key','rule_id','taskmain']],on=['group_id','task_key','rule_id'])
    T=set(sel.type_id[(sel.model==gen)&sel.selected]); d=d[d.type_id.isin(T)]
    for p in PRED:
        x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=KEYS+['selected','fold'])
        x=x[x.prompt_id.isin(set(d.prompt_id))].rename(columns={'selected':p,'fold':'fold_'+p})
        d=d.merge(x,on=KEYS,validate='one_to_one',how='left'); assert d[p].notna().all()
        assert (d['fold_'+p].astype(int)==d.group_id.map(folds).astype(int)).all()
    d['stratum']=d.config_id+'|'+d.rule_id
    for p in PRED: d['z_'+p]=logit(d[p].values)
    return d
def run(gen):
    d=load(gen); A=build(d,['z_'+p for p in PRED]+['taskmain']+PRED)
    inf=A['inf']; print(gen,'strata',len(inf),'informative',inf.sum(),'ntask counts',np.bincount(A['ntask']),flush=True)
    fold=np.array([int(folds[g]) for g in A['group']])
    v,n=A['v'],A['n']
    SI=Strata(v[inf],n[inf]); finf=fold[inf]
    SF={f:Strata(v[inf&(fold!=f)],n[inf&(fold!=f)]) for f in sorted(set(fold))}
    def xfit(cov):   # cross-fitted linear predictor eta (S x 3)
        eta=np.zeros_like(v); coefs=[]
        for f in sorted(set(fold)):
            tr=inf&(fold!=f); te=fold==f
            b=SF[f].fit([A[c][tr] for c in cov]); coefs.append(b)
            eta[te]=sum(bi*A[c][te] for bi,c in zip(b,cov))
        return eta,np.array(coefs)
    models={}
    for p in ['B2','H2','RCAP']:
        models[p]=xfit(['z_'+p]); models[p+'_raw']=(A['z_'+p],None)
        models[p+'+task']=xfit(['z_'+p,'taskmain'])
    models['B2+H2']=xfit(['z_B2','z_H2']); models['B2+RCAP']=xfit(['z_B2','z_RCAP'])
    models['task']=xfit(['taskmain']); models['null']=(np.zeros_like(v),None)
    # full-TRAIN calibration slope
    slope={p:SI.fit([A['z_'+p][inf]])[0] for p in ['B2','H2','RCAP']}
    # cluster-robust (group) SE of the slope: sandwich with per-group scores
    slope_se={}
    for p in ['B2','H2','RCAP']:
        Z=A['z_'+p][inf]; b=slope[p]; ll,E=SI.ll(b*Z,True)
        sc=((v[inf]-E)*Z).sum(1); uz=(SI.u*Z[:,None,:]).sum(-1)
        lw=SI.base+b*uz; w=np.exp(lw-np.max(lw,1,keepdims=True)); w/=w.sum(1,keepdims=True)
        H=((w*uz**2).sum(1)-(w*uz).sum(1)**2).sum()
        gsc=np.bincount(pd.factorize(A['group'][inf],sort=True)[0],sc); slope_se[p]=np.sqrt((gsc**2).sum())/H
    gid=pd.factorize(A['group'],sort=True)[0]; G=gid.max()+1
    # per-stratum sufficient stats
    st={}
    for m,(eta,coefs) in models.items():
        ll,E=SI.ll(eta[inf],True)
        r=v[inf]/n[inf]; e=E/n[inf]; msk=n[inf]>0
        st[m]=dict(nll=-ll,se=((r-e)**2*msk).sum(1),ncell=msk.sum(1),E=e,r=r,msk=msk,coefs=coefs)
    gi=gid[inf]
    # within-stratum cross-task AUROC (all strata; uninformative ones contribute 0 pairs)
    def auc_parts(p):
        P=A[p]; c=np.zeros(len(v)); w=np.zeros(len(v))
        for t in range(3):
            for s in range(3):
                if t==s: continue
                pw=v[:,t]*(n[:,s]-v[:,s]); c+=pw*((P[:,t]>P[:,s])+0.5*(P[:,t]==P[:,s])); w+=pw
        return np.bincount(gid,c,G),np.bincount(gid,w,G)
    AU={p:auc_parts(p) for p in PRED}
    # task-component ECE with fixed bin edges per model (10 quantile bins of predicted rate)
    def ece_parts(m):
        e=st[m]['E'][st[m]['msk']]; r=st[m]['r'][st[m]['msk']]; g=np.repeat(gi,st[m]['msk'].sum(1))
        edges=np.unique(np.quantile(e,np.linspace(0,1,11))); b=np.clip(np.searchsorted(edges,e,side='right')-1,0,len(edges)-2)
        K=len(edges)-1; idx=g*K+b
        return [np.bincount(idx,x,G*K).reshape(G,K) for x in (np.ones_like(e),e,r)]
    EC={m:ece_parts(m) for m in st}
    GS={m:(np.bincount(gi,st[m]['nll'],G),np.bincount(gi,np.ones(len(gi)),G),np.bincount(gi,st[m]['se'],G),np.bincount(gi,st[m]['ncell'],G)) for m in st}
    def metrics(w):   # w: group weights (bootstrap multiplicities)
        out={}
        for m in st:
            a,c,se,nc=GS[m]; out[m+'|nll']=(w@a)/(w@c); out[m+'|brier']=(w@se)/(w@nc)
            N,Ep,R=EC[m]; N=w@N; Ep=w@Ep; R=w@R; out[m+'|ece']=np.abs(Ep-R).sum()/N.sum()
        for p in PRED:
            c,t=AU[p]; out[p+'|auc']=(w@c)/(w@t)
        return out
    obs=metrics(np.ones(G)); rng=np.random.default_rng(SEED)
    bs=[metrics(np.bincount(rng.integers(0,G,G),minlength=G).astype(float)) for _ in range(B)]
    bs=pd.DataFrame(bs)
    # comparisons: positive favours the candidate
    comps=[('primary','B2','H2','nll'),('','B2','RCAP','nll'),('raw beta=1','B2_raw','H2_raw','nll'),('raw beta=1','B2_raw','RCAP_raw','nll'),
           ('adds to B2','B2','B2+H2','nll'),('adds to B2','B2','B2+RCAP','nll'),
           ('interaction only (task difficulty controlled)','B2+task','H2+task','nll'),('interaction only (task difficulty controlled)','B2+task','RCAP+task','nll'),
           ('','B2','H2','brier'),('','B2','RCAP','brier'),('','B2','H2','ece'),('','B2','RCAP','ece'),
           ('','B2','H2','auc'),('','B2','RCAP','auc')]
    rows=[]
    for note,b,c,met in comps:
        sgn=1 if met=='auc' else -1
        o=sgn*(obs[f'{c}|{met}']-obs[f'{b}|{met}']); x=sgn*(bs[f'{c}|{met}']-bs[f'{b}|{met}'])
        lo,hi=np.percentile(x,[2.5,97.5]); p=max(min(1,2*min((x<=0).mean(),(x>=0).mean())),1/B)
        rows.append(dict(model=gen,comparison=f'{b} -> {c}',metric=met,note=note,gain=o,lo=lo,hi=hi,boot_p=p,
                         base=obs[f'{b}|{met}'],cand=obs[f'{c}|{met}']))
    # permutation p for the primary (swap B2/H2 within whole groups)
    dg=GS['B2'][0]-GS['H2'][0]; cnt=GS['B2'][1]; o=dg.sum()/cnt.sum(); rp=np.random.default_rng(SEED+1)
    perm=np.array([(np.where(rp.random(G)<0.5,-1,1)*dg).sum()/cnt.sum() for _ in range(B)])
    rows[0]['perm_p']=(1+(np.abs(perm)>=abs(o)).sum())/(B+1)
    res=pd.DataFrame(rows)
    lev=pd.DataFrame([dict(model=gen,model_name=m,nll=obs[m+'|nll'],brier=obs[m+'|brier'],ece=obs[m+'|ece'],
        nll_lo=np.percentile(bs[m+'|nll'],2.5),nll_hi=np.percentile(bs[m+'|nll'],97.5),
        coefs=None if st[m]['coefs'] is None else np.round(st[m]['coefs'],3).tolist()) for m in st]
        +[dict(model=gen,model_name=p+' (auc)',auc=obs[p+'|auc'],auc_lo=np.percentile(bs[p+'|auc'],2.5),auc_hi=np.percentile(bs[p+'|auc'],97.5)) for p in PRED]
        +[dict(model=gen,model_name=p+' calibration slope (all TRAIN)',slope=slope[p]) for p in slope])
    for p in ['B2','H2','RCAP']:
        lev.loc[lev.model_name==p+' calibration slope (all TRAIN)',['slope_lo','slope_hi']]=[slope[p]-1.96*slope_se[p],slope[p]+1.96*slope_se[p]]
    # per-type, descriptive
    pt=[]
    for T in sorted(set(A['type'])):
        mT=A['type'][inf]==T; mA=A['type']==T
        r=dict(model=gen,type_id=T,informative_strata=int(mT.sum()),groups=len(set(A['group'][mA])))
        for m in ['B2','H2','RCAP','null']: r['nll_'+m]=st[m]['nll'][mT].mean()
        for p in PRED:
            c,t=auc_parts_mask(A,p,mA,v,n); r['auc_'+p]=c/t
        pt.append(r)
    return res,lev,pd.DataFrame(pt)
def auc_parts_mask(A,p,m,v,n):
    P=A[p][m]; vv=v[m]; nn=n[m]; c=w=0.
    for t in range(3):
        for s in range(3):
            if t==s: continue
            pw=vv[:,t]*(nn[:,s]-vv[:,s]); c+=(pw*((P[:,t]>P[:,s])+0.5*(P[:,t]==P[:,s]))).sum(); w+=pw.sum()
    return c,w
if __name__=='__main__':
    R,L,P=[],[],[]
    for gen in ['llama','qwen']:
        a,b,c=run(gen); R.append(a); L.append(b); P.append(c)
        pd.set_option('display.width',250); print(a.round(4).to_string(index=False),flush=True)
    pd.concat(R).to_csv('../tables/step2_train_gaps.csv',index=False)
    pd.concat(L).to_csv('../tables/step2_train_levels.csv',index=False)
    pd.concat(P).to_csv('../tables/step2_train_by_type.csv',index=False)
