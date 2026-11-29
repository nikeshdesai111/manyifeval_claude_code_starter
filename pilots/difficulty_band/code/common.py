# Loaders, difficulty scores and metrics for the difficulty-band pilot (exploratory, 2026-11-26).
import json, numpy as np, pandas as pd
U='/mnt/user-data/uploads/manyifeval_claude_code_starter'
KEYS=['prompt_id','position','rule_id']
PREDS=['REF_structure','B2','H2','RCAP']

def load_train(gen):
    d=None
    for p in PREDS:
        x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=KEYS+['type_id','fold','selected']).rename(columns={'selected':p})
        if d is not None: x=x.drop(columns=['type_id','fold'])
        d=x if d is None else d.merge(x,on=KEYS,validate='one_to_one')
    L=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=KEYS+['n','v'])
    L=L[L.prompt_id.isin(set(d.prompt_id))]          # TRAIN (OOF) rows only; TEST rows dropped before use
    d=d.merge(L,on=KEYS,validate='one_to_one')
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','group_id','k','task_key','task_family','config_id'])
    d=d.merge(P,on='prompt_id',validate='many_to_one')
    sp=json.load(open(f'{U}/results/split_s3/proposed_split.json'))
    assert not set(d.group_id)&set(sp['test_groups']) and d.group_id.nunique()==50 and len(d)==153900
    fo=json.load(open(f'{U}/results/cv_s3/folds.json'))['fold_of_group']
    assert (d.group_id.map(fo)==d.fold).all()
    return add_difficulty(d.reset_index(drop=True))

def add_difficulty(d):
    d=d.copy(); r=d.v/d.n
    # D1 (primary): same rule + same task, other configurations (leave this prompt out). Uses other prompts' labels only.
    g=d.groupby(['rule_id','task_key']); S=g.v.transform('sum'); N=g.n.transform('sum')
    d['D1']=(S-d.v)/(N-d.n)
    # D2: rule type x task family violation rate from the OTHER 4 CV folds only (no same-group labels at all).
    D2=np.empty(len(d))
    for f in sorted(d.fold.unique()):
        tr=d[d.fold!=f]; m=(tr.groupby(['type_id','task_family']).v.sum()/tr.groupby(['type_id','task_family']).n.sum())
        mt=tr.groupby('type_id').v.sum()/tr.groupby('type_id').n.sum()
        te=d.fold==f; key=pd.MultiIndex.from_frame(d.loc[te,['type_id','task_family']])
        val=m.reindex(key).values; fb=mt.reindex(d.loc[te,'type_id']).values
        D2[te.values]=np.where(np.isnan(val),fb,val)
    d['D2']=D2
    d['D3']=d.B2                      # B2's own OOF prediction (comparator-defined; caveated)
    d['D4']=(d.B2+d.H2)/2             # symmetric predictor-defined score
    return d

# bands (pre-specified in PRESPEC.md)
EDGES6=[0,0.02,0.10,0.30,0.70,0.90,1.0000001]
BAND6=['<2%','2-10%','10-30%','30-70%','70-90%','>=90%']
def band6(x): return pd.cut(x,EDGES6,right=False,labels=BAND6)
def is_mid(x): return (x>=0.10)&(x<0.90)

# ---- weighted metrics: rows carry v violations out of n; w = bootstrap multiplicity ----
def _auc(x,v,ng):
    V=v.sum(); G=ng.sum()
    if V<=0 or G<=0: return np.nan,0.0
    o=np.argsort(x,kind='mergesort'); x=x[o]; v=v[o]; ng=ng[o]
    u,idx=np.unique(x,return_inverse=True)
    Pp=np.bincount(idx,v,len(u)); Nn=np.bincount(idx,ng,len(u)); cn=np.cumsum(Nn)-Nn
    return (Pp*(cn+0.5*Nn)).sum()/(V*G), V*G

def metrics(df,p,w=None):
    v=df.v.values.astype(float); n=df.n.values.astype(float)
    if w is not None: v=v*w; n=n*w
    ng=n-v; x=df[p].values.astype(float); xc=np.clip(x,1e-6,1-1e-6); N=n.sum()
    nll=-(v*np.log(xc)+ng*np.log(1-xc)).sum()/N
    brier=(v*(1-x)**2+ng*x**2).sum()/N
    auc,_=_auc(x,v,ng)
    # within-type AUROC: per-type AUROC, weighted by V*(N-V) pairs
    t=df.type_id.values; num=0.0; den=0.0
    for ty in np.unique(t):
        m=t==ty; a,wt=_auc(x[m],v[m],ng[m])
        if wt>0: num+=a*wt; den+=wt
    return dict(nll=nll,brier=brier,auroc=auc,auroc_wt=num/den if den>0 else np.nan,viol=v.sum()/N,N=N)

def gap(df,c,b='B2',w=None):
    mc=metrics(df,c,w); mb=metrics(df,b,w)
    return dict(auroc_wt=mc['auroc_wt']-mb['auroc_wt'],auroc=mc['auroc']-mb['auroc'],
                nll=mb['nll']-mc['nll'],brier=mb['brier']-mc['brier'],
                rel_nll=(mb['nll']-mc['nll'])/mb['nll'],rel_brier=(mb['brier']-mc['brier'])/mb['brier'],
                viol=mb['viol'],N=mb['N'])
