# Pre-specified TEST check (prespec_test_rti_bands.md): rule x task edge, medium vs easy band. Frozen TRAIN beta per band.
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import importlib.util as iu
def _imp(name,path):
    sp=iu.spec_from_file_location(name,path); m=iu.module_from_spec(sp); sp.loader.exec_module(m); return m
_c=_imp('db_common','/mnt/project-files/pilots/difficulty_band/code/common.py'); load_train=_c.load_train; U=_c.U; KEYS=_c.KEYS
_k=_imp('rti_cond','/mnt/project-files/pilots/rule_task_interaction/code/cond.py'); build,Strata,logit=_k.build,_k.Strata,_k.logit
B=10000; SEED=20261126; P3=['B2','H2','RCAP']
def load_test(gen):
    sp=json.load(open(f'{U}/results/split_s3/proposed_split.json')); te=set(sp['test_groups'])
    P=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','is_original','prompt_sha256','group_id','task_key','config_id','k'])
    assert set(P.group_id)<=te
    PR=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompt_rules.parquet',columns=KEYS+['type_id'])
    orig=set(P.prompt_id[P.is_original])
    m=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=KEYS+['v','n','prompt_sha256']); m=m[m.prompt_id.isin(orig)]
    sha=P.set_index('prompt_id').prompt_sha256; assert (m.prompt_sha256.values==sha.loc[m.prompt_id].values).all()
    e=pd.read_parquet(f'{U}/data/verification/{gen}/expansion_s3_20261123/labels_prompt_rule.parquet',columns=KEYS+['v','n'])
    d=PR.merge(pd.concat([m[KEYS+['v','n']],e]),on=KEYS,how='left',validate='one_to_one'); assert d.n.notna().all()
    d=d.merge(P.drop(columns=['is_original','prompt_sha256']),on='prompt_id',validate='many_to_one')
    pr=pd.read_parquet(f'{U}/data/eval_s3/predictions/{gen}_obj1.parquet',columns=KEYS+P3)
    d=d.merge(pr,on=KEYS,validate='one_to_one'); assert d.group_id.nunique()==22
    return d
def band(d):
    g=d.groupby(['group_id','rule_id'])[['v','n']].transform('sum'); s=d.groupby(['config_id','rule_id'])[['v','n']].transform('sum')
    d=d.copy(); d['SD']=(g.v-s.v)/(g.n-s.n); d['band']=np.select([d.SD<0.10,d.SD<0.90],['easy','medium'],'hard'); return d
def strata(d):
    d=d.copy(); d['stratum']=d.config_id+'|'+d.rule_id
    for p in P3: d['z_'+p]=logit(d[p].values)
    return build(d,['z_'+p for p in P3]+P3)
def parts(A,etas,GL):
    """per-group sufficient stats on a global group index GL"""
    inf=A['inf']; v,n=A['v'],A['n']; S=Strata(v[inf],n[inf]); gmap={g:i for i,g in enumerate(GL)}; G=len(GL)
    gid=np.array([gmap[g] for g in A['group']]); gi=gid[inf]; out={'cnt':np.bincount(gi,minlength=G).astype(float)}
    for p,eta in etas.items():
        ll,E=S.ll(eta[inf],True); msk=n[inf]>0; r=np.where(msk,v[inf]/np.maximum(n[inf],1),0); e=np.where(msk,E/np.maximum(n[inf],1),0)
        o=dict(nll=np.bincount(gi,-ll,G),se=np.bincount(gi,(((r-e)**2)*msk).sum(1),G),nc=np.bincount(gi,msk.sum(1),G))
        Pp=A[p]; c=np.zeros(len(v)); w=np.zeros(len(v))
        for t in range(3):
            for s in range(3):
                if t!=s: pw=v[:,t]*(n[:,s]-v[:,s]); c+=pw*((Pp[:,t]>Pp[:,s])+0.5*(Pp[:,t]==Pp[:,s])); w+=pw
        o['ac']=np.bincount(gid,c,G); o['aw']=np.bincount(gid,w,G)
        ee=e[msk]; rr=r[msk]; gg=np.repeat(gi,msk.sum(1))
        edges=np.unique(np.quantile(ee,np.linspace(0,1,11))); b=np.clip(np.searchsorted(edges,ee,side='right')-1,0,len(edges)-2); K=len(edges)-1
        idx=gg*K+b; o['ece']=[np.bincount(idx,x,G*K).reshape(G,K) for x in (np.ones_like(ee),ee,rr)]
        out[p]=o
    out['ninf']=int(inf.sum()); return out
def met(W,Pt,p):   # W: draws x G
    o=Pt[p]; N,Ep,R=o['ece']; c=W@Pt['cnt']
    return dict(nll=(W@o['nll'])/c,brier=(W@o['se'])/(W@o['nc']),auroc=(W@o['ac'])/(W@o['aw']),
                ece=np.abs(np.einsum('bg,gk->bk',W,Ep)-np.einsum('bg,gk->bk',W,R)).sum(1)/np.einsum('bg,gk->bk',W,N).sum(1))
def gain(W,Pt,c,m): sg=1 if m=='auroc' else -1; return sg*(met(W,Pt,c)[m]-met(W,Pt,'B2')[m])
def ci(x): x=x[np.isfinite(x)]; return np.percentile(x,2.5),np.percentile(x,97.5),max(min(1,2*min((x<=0).mean(),(x>=0).mean())),1/len(x))
rows=[]; con=[]
for gen in ['llama','qwen']:
    tr=band(load_train(gen)); te=band(load_test(gen)); GL=sorted(te.group_id.unique()); G=len(GL)
    rng=np.random.default_rng(SEED); W=np.stack([np.bincount(rng.integers(0,G,G),minlength=G) for _ in range(B)]).astype(float); W1=np.ones((1,G))
    PT={}
    for bd in ['easy','medium','hard']:
        Atr=strata(tr[tr.band==bd]); i=Atr['inf']; S=Strata(Atr['v'][i],Atr['n'][i]); beta={p:S.fit([Atr['z_'+p][i]])[0] for p in P3}
        A=strata(te[te.band==bd]); print(gen,bd,'TEST rows',int((te.band==bd).sum()),'informative',int(A['inf'].sum()),flush=True)
        if A['inf'].sum()==0: continue
        PT[bd]=parts(A,{p:beta[p]*A['z_'+p] for p in P3},GL)
        for c in ['H2','RCAP']:
            for m in ['nll','auroc','brier','ece']:
                lo,hi,pv=ci(gain(W,PT[bd],c,m))
                rows.append(dict(model=gen,band=bd,comparison=f'B2 -> {c}',metric=m,informative_strata=PT[bd]['ninf'],
                    groups=int((PT[bd]['cnt']>0).sum()),beta_B2=beta['B2'],beta_cand=beta[c],
                    base_value=met(W1,PT[bd],'B2')[m][0],cand_value=met(W1,PT[bd],c)[m][0],gain=gain(W1,PT[bd],c,m)[0],lo=lo,hi=hi,boot_p=pv))
    for c in ['H2','RCAP']:
        for m in ['auroc','nll']:
            obs=gain(W1,PT['medium'],c,m)[0]-gain(W1,PT['easy'],c,m)[0]; x=gain(W,PT['medium'],c,m)-gain(W,PT['easy'],c,m); lo,hi,pv=ci(x)
            verdict='confirmed' if lo>0 else ('reversed' if hi<0 else 'not confirmed')
            con.append(dict(model=gen,comparison=f'B2 -> {c}',metric=m,contrast='medium - easy',value=obs,lo=lo,hi=hi,boot_p=pv,
                            verdict=verdict,primary=(gen=='llama' and c=='H2' and m=='auroc')))
    print(gen,'done',flush=True)
R=pd.DataFrame(rows); C=pd.DataFrame(con)
R.to_csv('../tables/test_rti_by_band.csv',index=False); C.to_csv('../tables/test_rti_contrast.csv',index=False)
pd.set_option('display.width',250); print(C.round(4).to_string(index=False)); print(R.round(4).to_string(index=False))
