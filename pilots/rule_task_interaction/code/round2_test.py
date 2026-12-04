# Round-2 pre-specified TEST checks (prespec_test_round2.md): T1 text baseline, T2 no caps, T3 Qwen all types.
import numpy as np, pandas as pd, json, warnings, sys
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from common import U, KEYS, train_labels, split
from cond import build, Strata, logit
warnings.filterwarnings('ignore')
B=10000; SEED=20261125
sel=pd.read_csv('../tables/step1_type_selection.csv'); folds=json.load(open(f'{U}/results/cv_s3/folds.json'))
CAPS={'change_case:capital_word_frequency','change_case:english_capital'}
GRID=[1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,0.1,1.0]
ALLT=sorted(sel.type_id.unique())
def test_rows(gen):
    tr,te=split()
    P=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','is_original','prompt_sha256','group_id','task_key','config_id','k','ordered_type_ids'])
    assert set(P.group_id)<=te
    PR=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompt_rules.parquet',columns=KEYS+['type_id'])
    orig=set(P.prompt_id[P.is_original])
    m=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=KEYS+['v','n','prompt_sha256']); m=m[m.prompt_id.isin(orig)]
    sha=P.set_index('prompt_id').prompt_sha256; assert (m.prompt_sha256.values==sha.loc[m.prompt_id].values).all()
    e=pd.read_parquet(f'{U}/data/verification/{gen}/expansion_s3_20261123/labels_prompt_rule.parquet',columns=KEYS+['v','n'])
    d=PR.merge(pd.concat([m[KEYS+['v','n']],e]),on=KEYS,how='left',validate='one_to_one'); assert d.n.notna().all()
    d=d.merge(P.drop(columns=['is_original','prompt_sha256']),on='prompt_id',validate='many_to_one')
    pr=pd.read_parquet(f'{U}/data/eval_s3/predictions/{gen}_obj1.parquet',columns=KEYS+['B2','H2'])
    return d.merge(pr,on=KEYS,validate='one_to_one')
def train_rows(gen,preds=('B2','H2')):
    d=train_labels(gen)
    for p in preds:
        x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=KEYS+['selected']).rename(columns={'selected':p})
        d=d.merge(x,on=KEYS,validate='one_to_one')
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','ordered_type_ids'])
    return d.merge(P,on='prompt_id')
def strata(d,preds):
    d=d.copy(); d['stratum']=d.config_id+'|'+d.rule_id
    for p in preds: d['z_'+p]=logit(d[p].values)
    return build(d,['z_'+p for p in preds]+list(preds))
def check(name,dtr,dte,base,cand):
    Atr=strata(dtr,[base,cand]); i=Atr['inf']; S=Strata(Atr['v'][i],Atr['n'][i])
    beta={p:S.fit([Atr['z_'+p][i]])[0] for p in [base,cand]}
    A=strata(dte,[base,cand]); inf=A['inf']; v,n=A['v'],A['n']; ST=Strata(v[inf],n[inf])
    gid=pd.factorize(A['group'],sort=True)[0]; G=gid.max()+1; gi=gid[inf]
    gn={p:np.bincount(gi,-ST.ll(beta[p]*A['z_'+p][inf]),G) for p in [base,cand]}; cnt=np.bincount(gi,np.ones(len(gi)),G)
    au={}
    for p in [base,cand]:
        P_=A[p]; c=np.zeros(len(v)); w=np.zeros(len(v))
        for t in range(3):
            for s in range(3):
                if t!=s: pw=v[:,t]*(n[:,s]-v[:,s]); c+=pw*((P_[:,t]>P_[:,s])+0.5*(P_[:,t]==P_[:,s])); w+=pw
        au[p]=(np.bincount(gid,c,G),np.bincount(gid,w,G))
    rng=np.random.default_rng(SEED); W=np.stack([np.bincount(rng.integers(0,G,G),minlength=G) for _ in range(B)]).astype(float)
    dn=gn[base]-gn[cand]; x=(W@dn)/(W@cnt)
    y=(W@au[cand][0])/(W@au[cand][1])-(W@au[base][0])/(W@au[base][1])
    rp=np.random.default_rng(SEED+1); o=dn.sum()/cnt.sum()
    perm=np.array([(np.where(rp.random(G)<0.5,-1,1)*dn).sum()/cnt.sum() for _ in range(B)])
    r=dict(check=name,base=base,cand=cand,beta_base=beta[base],beta_cand=beta[cand],groups=G,informative_strata=int(inf.sum()),
           nll_base=gn[base].sum()/cnt.sum(),nll_cand=gn[cand].sum()/cnt.sum(),dnll=o,dnll_lo=np.percentile(x,2.5),dnll_hi=np.percentile(x,97.5),
           perm_p=(1+(np.abs(perm)>=abs(o)).sum())/(B+1),
           auc_base=au[base][0].sum()/au[base][1].sum(),auc_cand=au[cand][0].sum()/au[cand][1].sum(),dauc_lo=np.percentile(y,2.5),dauc_hi=np.percentile(y,97.5))
    r['dauc']=r['auc_cand']-r['auc_base']; r['confirmed']=bool(r['dnll_lo']>0); print(r,flush=True); return r
# ---------- T1 feature construction
def struct(d):
    S=np.zeros((len(d),2+len(ALLT)),np.float32); S[:,0]=d.k.values; S[:,1]=d.position.values
    ix={t:j for j,t in enumerate(ALLT)}
    for r,(L,t) in enumerate(zip(d.ordered_type_ids.values,d.type_id.values)):
        for x in L:
            if x!=t: S[r,2+ix[x]]=1
    return S
def task_emb(EP,keys,tkey):
    tk=tkey.loc[keys.prompt_id].values; ut,ti=np.unique(tk,return_inverse=True)
    return np.stack([EP[ti==j].mean(0) for j in range(len(ut))]),ti
def fitpred(Xtr,pos,neg,Xte,Cv):
    sc=StandardScaler().fit(Xtr); A=sc.transform(Xtr); Xd=np.vstack([A,A]); y=np.r_[np.ones(len(A)),np.zeros(len(A))]; w=np.r_[pos,neg]; m=w>0
    return LogisticRegression(C=Cv,max_iter=500).fit(Xd[m],y[m],sample_weight=w[m]).predict_proba(sc.transform(Xte))[:,1]
def wnll(p,pos,neg): p=np.clip(p,1e-6,1-1e-6); return -(pos*np.log(p)+neg*np.log(1-p)).sum()/max((pos+neg).sum(),1)
def cvone(t,fo,X,c):
    m=(c.type_id==t).values; g=c.group_id.values[m]; x=X[m]; pos=c.v.values[m].astype(float); neg=(c.n-c.v).values[m].astype(float)
    te=np.isin(g,folds['folds'][fo]); tr=~te
    if te.sum()==0: return t,np.array([],int),np.array([]),np.nan
    inner=np.isin(g,folds['folds'][(fo+1)%5])&tr; itr=tr&~inner; best=None
    for Cv in GRID:
        if inner.sum()==0 or pos[itr].sum()<5 or pos[inner].sum()<1: break
        l=wnll(fitpred(x[itr],pos[itr],neg[itr],x[inner],Cv),pos[inner],neg[inner])
        if best is None or l<best[0]: best=(l,Cv)
    Cv=best[1] if best else 1e-3
    return t,np.where(m)[0][te],fitpred(x[tr],pos[tr],neg[tr],x[te],Cv),Cv
def T1():
    gen='llama'; T=set(sel.type_id[(sel.model==gen)&sel.selected])
    tr=train_rows(gen,('H2',)); tr=tr[tr.type_id.isin(T)].reset_index(drop=True)
    te=test_rows(gen); te=te[te.type_id.isin(T)].reset_index(drop=True)
    F=U+'/data/probing_features_v2'
    EPtr=np.load(f'{F}/split_s3/shared/EP_train.npy'); ktr=pd.read_parquet(f'{F}/split_s3/shared/EP_train_keys.parquet')
    EPte=np.load(f'{F}/test_s3/shared/EP_test.npy'); kte=pd.read_parquet(f'{F}/test_s3/shared/EP_test_keys.parquet')
    ERtr=np.load(f'{F}/split_s3/shared/ER_rules_train.npy'); rtr=pd.read_parquet(f'{F}/split_s3/shared/ER_rules_train_keys.parquet')
    ERte=np.load(f'{F}/test_s3/shared/ER_test.npy'); rte=pd.read_parquet(f'{F}/test_s3/shared/ER_test_keys.parquet')
    tkey=pd.concat([pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','task_key']),
                    pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','task_key'])]).drop_duplicates('prompt_id').set_index('prompt_id').task_key
    pe=PCA(256,random_state=0).fit(EPtr); pr=PCA(32,random_state=0).fit(ERtr)
    TEtr,titr=task_emb(EPtr,ktr,tkey); TEte,tite=task_emb(EPte,kte,tkey); pt=PCA(32,random_state=0).fit(TEtr)
    def X(d,EP,keys,ER,rkeys,TE,ti):
        ip=pd.Series(np.arange(len(keys)),index=keys.prompt_id).loc[d.prompt_id].values
        ir=pd.Series(np.arange(len(rkeys)),index=rkeys.rule_id).loc[d.rule_id].values
        return struct(d),pe.transform(EP)[ip],pr.transform(ER)[ir],pt.transform(TE)[ti][ip]
    Str,Etr,Rtr,Ttr=X(tr,EPtr,ktr,ERtr,rtr,TEtr,titr); Ste,Ete,Rte,Tte=X(te,EPte,kte,ERte,rte,TEte,tite)
    mt,st=Ttr[:,:16].mean(0),Ttr[:,:16].std(0)+1e-6; mr,sr=Rtr[:,:16].mean(0),Rtr[:,:16].std(0)+1e-6
    inter=lambda T_,R_:(((T_[:,:16]-mt)/st)[:,:,None]*((R_[:,:16]-mr)/sr)[:,None,:]).reshape(len(T_),-1)
    Xtr=np.hstack([Str,Etr,Rtr,Ttr,inter(Ttr,Rtr)]).astype(np.float32); Xte=np.hstack([Ste,Ete,Rte,Tte,inter(Tte,Rte)]).astype(np.float32)
    out=Parallel(n_jobs=4)(delayed(cvone)(t,fo,Xtr,tr) for t in sorted(T) for fo in range(5))
    tr['TEXTX_T']=np.nan; cs={}
    for t,idx,p,Cv in out:
        if len(idx): tr.loc[idx,'TEXTX_T']=p; cs.setdefault(t,[]).append(Cv)
    te['TEXTX_T']=np.nan
    for t in sorted(T):
        Cv=float(np.exp(np.median(np.log(cs[t])))); m=(tr.type_id==t).values; mt_=(te.type_id==t).values
        te.loc[mt_,'TEXTX_T']=fitpred(Xtr[m],tr.v.values[m].astype(float),(tr.n-tr.v).values[m].astype(float),Xte[mt_],Cv)
    assert tr.TEXTX_T.notna().all() and te.TEXTX_T.notna().all()
    pd.DataFrame([(t,c) for t in cs for c in cs[t]],columns=['type_id','C']).to_csv('../tables/round2_T1_textx_C.csv',index=False)
    return check('T1 text baseline (Llama)',tr,te,'TEXTX_T','H2')
if __name__=='__main__':
    rows=[T1()]
    trl=train_rows('llama'); tel=test_rows('llama'); T=set(sel.type_id[(sel.model=='llama')&sel.selected])-CAPS
    rows.append(check('T2 no caps rules (Llama)',trl[trl.type_id.isin(T)],tel[tel.type_id.isin(T)],'B2','H2'))
    trq=train_rows('qwen'); teq=test_rows('qwen')
    rows.append(check('T3 Qwen all 15 types (post hoc)',trq,teq,'B2','H2'))
    pd.DataFrame(rows).to_csv('../tables/round2_test_checks.csv',index=False)
