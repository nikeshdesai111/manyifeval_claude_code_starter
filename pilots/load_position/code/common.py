# Shared loaders and metrics for the load/position pilot (exploratory, 2026-11-25).
import json, numpy as np, pandas as pd
U='/mnt/user-data/uploads/manyifeval_claude_code_starter'
KEYS=['prompt_id','position','rule_id']
PREDS=['REF_structure','B2','H2','RCAP']
FORMAT=['detectable_format:title','detectable_format:number_bullet_lists','detectable_content:number_placeholders','startend:quotation']

def load_train(gen):
    d=None
    for p in PREDS:
        x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=KEYS+['type_id','selected']).rename(columns={'selected':p})
        if d is not None: x=x.drop(columns='type_id')
        d=x if d is None else d.merge(x,on=KEYS,validate='one_to_one')
    L=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=KEYS+['n','v'])
    L=L[L.prompt_id.isin(set(d.prompt_id))]          # TRAIN (OOF) rows only; TEST rows dropped before use
    d=d.merge(L,on=KEYS,validate='one_to_one')
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','group_id','k'])
    d=d.merge(P,on='prompt_id',validate='many_to_one')
    sp=json.load(open(f'{U}/results/split_s3/proposed_split.json'))
    assert not set(d.group_id)&set(sp['test_groups']) and d.group_id.nunique()==50 and len(d)==153900
    return d.reset_index(drop=True)

def load_test(gen):
    PR=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompt_rules.parquet',columns=KEYS+['type_id','group_id','k'])
    P=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','is_original','prompt_sha256'])
    orig=set(P.prompt_id[P.is_original])
    m=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=KEYS+['v','n','prompt_sha256'])
    m=m[m.prompt_id.isin(orig)&m.prompt_id.isin(set(PR.prompt_id))]
    sha=P.set_index('prompt_id').prompt_sha256; assert (m.prompt_sha256.values==sha.loc[m.prompt_id].values).all()
    e=pd.read_parquet(f'{U}/data/verification/{gen}/expansion_s3_20261123/labels_prompt_rule.parquet',columns=KEYS+['v','n'])
    L=pd.concat([m[KEYS+['v','n']],e],ignore_index=True)
    g=PR.merge(L,on=KEYS,how='left',validate='one_to_one'); assert g.n.notna().all() and (g.n==20).all()
    pr=pd.read_parquet(f'{U}/data/eval_s3/predictions/{gen}_obj1.parquet',columns=KEYS+PREDS)
    g=g.merge(pr,on=KEYS,validate='one_to_one')
    sp=json.load(open(f'{U}/results/split_s3/proposed_split.json'))
    assert set(g.group_id)<=set(sp['test_groups']) and g.group_id.nunique()==22 and g.prompt_id.nunique()==30096 and len(g)==115236
    return g.reset_index(drop=True)

# ---- weighted metrics (each row = v violations out of n responses; w = bootstrap multiplicity) ----
class Cell:
    """Pre-sorted slice so bootstrap draws only re-weight rows."""
    def __init__(s,df,preds):
        s.gid=df.gidx.values; s.v=df.v.values.astype(float); s.n=df.n.values.astype(float); s.P={}
        for p in preds:
            x=df[p].values.astype(float); u,idx=np.unique(x,return_inverse=True)
            xc=np.clip(x,1e-6,1-1e-6)
            edges=np.unique(np.quantile(x,np.linspace(0,1,11))); b=np.clip(np.searchsorted(edges,x,side='right')-1,0,max(len(edges)-2,0))
            s.P[p]=dict(x=x,idx=idx,nu=len(u),l1=np.log(xc),l0=np.log(1-xc),b=b,nb=max(len(edges)-1,1))
    def metrics(s,p,w=None):
        v=s.v if w is None else s.v*w; n=s.n if w is None else s.n*w; q=s.P[p]; ng=n-v
        N=n.sum(); V=v.sum()
        nll=-(v*q['l1']+ng*q['l0']).sum()/N
        brier=(v*(1-q['x'])**2+ng*q['x']**2).sum()/N
        Pp=np.bincount(q['idx'],v,q['nu']); Nn=np.bincount(q['idx'],ng,q['nu']); cn=np.cumsum(Nn)-Nn
        auc=(Pp*(cn+0.5*Nn)).sum()/(V*(N-V)) if 0<V<N else np.nan
        bn=np.bincount(q['b'],n,q['nb']); bp=np.bincount(q['b'],q['x']*n,q['nb']); bv=np.bincount(q['b'],v,q['nb'])
        ece=np.abs(bp-bv).sum()/N
        return dict(nll=nll,auroc=auc,brier=brier,ece=ece,viol=V/N)

def gap(mc,mb):
    # oriented so positive = probe better than B2
    return dict(nll=mb['nll']-mc['nll'],auroc=mc['auroc']-mb['auroc'],brier=mb['brier']-mc['brier'],ece=mb['ece']-mc['ece'])
