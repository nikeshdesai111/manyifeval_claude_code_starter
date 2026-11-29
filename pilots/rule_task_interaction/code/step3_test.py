# Step 3: pre-specified TEST check (prespec_test.md). Llama only.
import numpy as np, pandas as pd, json
from common import U, KEYS, train_labels, split
from cond import build, Strata, logit
import step2_train as S2
gen='llama'; B=10000; SEED=20261125; PRED=['B2','H2','RCAP','REF_structure']
sel=pd.read_csv('../tables/step1_type_selection.csv'); TYPES=set(sel.type_id[(sel.model==gen)&sel.selected])
def taskmain(d):
    tv=d.groupby(['group_id','task_key','rule_id'])[['v','n']].sum().reset_index()
    tt=tv.groupby(['group_id','task_key'])[['v','n']].transform('sum')
    tv['taskmain']=logit((tt.v-tv.v+0.5)/(tt.n-tv.n+1)); return d.merge(tv[['group_id','task_key','rule_id','taskmain']],on=['group_id','task_key','rule_id'])
# --- frozen coefficients from all TRAIN strata
dtr=S2.load(gen); Atr=build(dtr,['z_'+p for p in PRED]+['taskmain']); inf=Atr['inf']; SI=Strata(Atr['v'][inf],Atr['n'][inf])
COV={'B2':['z_B2'],'H2':['z_H2'],'RCAP':['z_RCAP'],'B2+H2':['z_B2','z_H2'],'B2+RCAP':['z_B2','z_RCAP'],
     'B2+task':['z_B2','taskmain'],'H2+task':['z_H2','taskmain'],'RCAP+task':['z_RCAP','taskmain']}
BETA={m:SI.fit([Atr[c][inf] for c in cov]) for m,cov in COV.items()}
print({m:np.round(b,4) for m,b in BETA.items()},flush=True)
# --- TEST assembly
tr,te=split()
P=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','is_original','prompt_sha256','group_id','task_key','config_id'])
assert set(P.group_id)<=te
PR=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompt_rules.parquet',columns=KEYS+['type_id'])
orig=set(P.prompt_id[P.is_original])
m=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=KEYS+['v','n','prompt_sha256'])
m=m[m.prompt_id.isin(orig)]; sha=P.set_index('prompt_id').prompt_sha256; assert (m.prompt_sha256.values==sha.loc[m.prompt_id].values).all()
e=pd.read_parquet(f'{U}/data/verification/{gen}/expansion_s3_20261123/labels_prompt_rule.parquet',columns=KEYS+['v','n'])
L=pd.concat([m[KEYS+['v','n']],e],ignore_index=True)
d=PR.merge(L,on=KEYS,how='left',validate='one_to_one'); assert d.n.notna().all()
d=d.merge(P[['prompt_id','group_id','task_key','config_id']],on='prompt_id',validate='many_to_one')
d=taskmain(d); d=d[d.type_id.isin(TYPES)]
pr=pd.read_parquet(f'{U}/data/eval_s3/predictions/{gen}_obj1.parquet',columns=KEYS+PRED)
d=d.merge(pr,on=KEYS,validate='one_to_one',how='left'); assert d[PRED].notna().all().all()
d['stratum']=d.config_id+'|'+d.rule_id
for p in PRED: d['z_'+p]=logit(d[p].values)
A=build(d,['z_'+p for p in PRED]+['taskmain']+PRED); inf=A['inf']; v,n=A['v'],A['n']
print('TEST rows',len(d),'groups',d.group_id.nunique(),'strata',len(inf),'informative',inf.sum(),np.bincount(A['ntask']),flush=True)
ST=Strata(v[inf],n[inf]); gid=pd.factorize(A['group'],sort=True)[0]; G=gid.max()+1; gi=gid[inf]
models={m:sum(b*A[c] for b,c in zip(BETA[m],COV[m])) for m in COV}
for p in ['B2','H2','RCAP']: models[p+'_raw']=A['z_'+p]
models['null']=np.zeros_like(v)
st={}
for mname,eta in models.items():
    ll,E=ST.ll(eta[inf],True); r=v[inf]/n[inf]; ee=E/n[inf]
    st[mname]=dict(nll=-ll,se=((r-ee)**2).sum(1),E=ee,r=r)
GS={m:(np.bincount(gi,st[m]['nll'],G),np.bincount(gi,np.ones(len(gi)),G),np.bincount(gi,st[m]['se'],G),np.bincount(gi,np.full(len(gi),3.),G)) for m in st}
def ece_parts(mname):
    e=st[mname]['E'].ravel(); r=st[mname]['r'].ravel(); g=np.repeat(gi,3)
    edges=np.unique(np.quantile(e,np.linspace(0,1,11))); b=np.clip(np.searchsorted(edges,e,side='right')-1,0,len(edges)-2); K=len(edges)-1
    return [np.bincount(g*K+b,x,G*K).reshape(G,K) for x in (np.ones_like(e),e,r)]
EC={m:ece_parts(m) for m in st}
def auc_parts(p,mask=None):
    P_=A[p]; c=np.zeros(len(v)); w=np.zeros(len(v))
    for t in range(3):
        for s in range(3):
            if t!=s: pw=v[:,t]*(n[:,s]-v[:,s]); c+=pw*((P_[:,t]>P_[:,s])+0.5*(P_[:,t]==P_[:,s])); w+=pw
    return np.bincount(gid,c,G),np.bincount(gid,w,G)
AU={p:auc_parts(p) for p in PRED}
def metrics(w):
    out={}
    for mname in st:
        a,c,se,nc=GS[mname]; out[mname+'|nll']=(w@a)/(w@c); out[mname+'|brier']=(w@se)/(w@nc)
        N,Ep,R=EC[mname]; out[mname+'|ece']=np.abs(w@Ep-w@R).sum()/(w@N).sum()
    for p in PRED: c,t=AU[p]; out[p+'|auc']=(w@c)/(w@t)
    return out
obs=metrics(np.ones(G)); rng=np.random.default_rng(SEED)
bs=pd.DataFrame([metrics(np.bincount(rng.integers(0,G,G),minlength=G).astype(float)) for _ in range(B)])
comps=[('PRIMARY','B2','H2','nll'),('','B2','RCAP','nll'),('raw beta=1','B2_raw','H2_raw','nll'),('raw beta=1','B2_raw','RCAP_raw','nll'),
       ('adds to B2','B2','B2+H2','nll'),('adds to B2','B2','B2+RCAP','nll'),
       ('interaction only','B2+task','H2+task','nll'),('interaction only','B2+task','RCAP+task','nll'),
       ('','B2','H2','brier'),('','B2','RCAP','brier'),('','B2','H2','ece'),('','B2','RCAP','ece'),('','B2','H2','auc'),('','B2','RCAP','auc')]
rows=[]
for note,b,c,met in comps:
    sg=1 if met=='auc' else -1; o=sg*(obs[f'{c}|{met}']-obs[f'{b}|{met}']); x=sg*(bs[f'{c}|{met}']-bs[f'{b}|{met}'])
    lo,hi=np.percentile(x,[2.5,97.5]); p=max(min(1,2*min((x<=0).mean(),(x>=0).mean())),1/B)
    rows.append(dict(model=gen,split='TEST',comparison=f'{b} -> {c}',metric=met,note=note,gain=o,lo=lo,hi=hi,boot_p=p,base=obs[f'{b}|{met}'],cand=obs[f'{c}|{met}']))
dg=GS['B2'][0]-GS['H2'][0]; cnt=GS['B2'][1]; o=dg.sum()/cnt.sum(); rp=np.random.default_rng(SEED+1)
perm=np.array([(np.where(rp.random(G)<0.5,-1,1)*dg).sum()/cnt.sum() for _ in range(B)]); rows[0]['perm_p']=(1+(np.abs(perm)>=abs(o)).sum())/(B+1)
rows[0]['confirmed']=bool(rows[0]['lo']>0)
res=pd.DataFrame(rows); res.to_csv('../tables/step3_test_gaps.csv',index=False)
lev=[dict(model_name=k,nll=obs[k+'|nll'],brier=obs[k+'|brier'],ece=obs[k+'|ece']) for k in st]
lev+=[dict(model_name=p+' (auc)',auc=obs[p+'|auc'],auc_lo=np.percentile(bs[p+'|auc'],2.5),auc_hi=np.percentile(bs[p+'|auc'],97.5)) for p in PRED]
lev+=[dict(model_name=p+' slope refit on TEST (descriptive)',slope=ST.fit([A['z_'+p][inf]])[0]) for p in ['B2','H2','RCAP']]
pd.DataFrame(lev).assign(model=gen,split='TEST',groups=G,informative_strata=int(inf.sum())).to_csv('../tables/step3_test_levels.csv',index=False)
pt=[]
for T in sorted(set(A['type'])):
    mT=A['type'][inf]==T; mA=A['type']==T; r=dict(model=gen,type_id=T,informative_strata=int(mT.sum()),groups=len(set(A['group'][mA])))
    for mname in ['B2','H2','RCAP','null']: r['nll_'+mname]=st[mname]['nll'][mT].mean()
    for p in PRED: c,w=S2.auc_parts_mask(A,p,mA,v,n); r['auc_'+p]=c/w if w>0 else np.nan
    pt.append(r)
pd.DataFrame(pt).to_csv('../tables/step3_test_by_type.csv',index=False)
pd.set_option('display.width',250); print(res.round(4).to_string(index=False)); print(pd.DataFrame(lev).round(4).to_string()); print(pd.DataFrame(pt).round(3).to_string())
