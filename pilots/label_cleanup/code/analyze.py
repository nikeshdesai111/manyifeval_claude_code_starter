"""Held-out check: does the probe's edge over the text baseline differ for 'forgotten' vs 'attempted' violations?
Scores = saved grouped-CV out-of-fold predictions (results/v2_s3/predictions/<gen>/obj1/*.parquet, column 'selected').
Within each (rule type x k x position) cell, AUROC of the score for responses with outcome O vs responses that passed
(other buckets dropped). Cells are averaged with equal weight, so every type/k/position combination counts the same
(balanced over the factor design). Group bootstrap over the 50 TRAIN groups for intervals."""
import pandas as pd, numpy as np, sys
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'; W='/home/user/fva'
PRED=['B2','H2','RCAP','H1','XH1','REF_structure']
def wauc(p,pos,neg):
    if pos.sum()==0 or neg.sum()==0: return np.nan
    u,idx=np.unique(p,return_inverse=True); P=np.bincount(idx,pos); N=np.bincount(idx,neg)
    cn=np.cumsum(N)-N; return float((P*(cn+0.5*N)).sum()/(pos.sum()*neg.sum()))
def table(gen):
    B=pd.read_parquet(f'{W}/buckets_{gen}.parquet')
    C=B.pivot_table(index=['prompt_id','position','rule_id','typ','k','group_id','task_key'],columns='bucket',values='response_id',aggfunc='count',fill_value=0).reset_index()
    for c in ['pass','forgotten','attempted','near_miss','quirk','unclear']:
        if c not in C: C[c]=0
    keys=['prompt_id','position','rule_id']
    for p in PRED:
        x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=keys+['selected']).rename(columns={'selected':p})
        C=C.merge(x,on=keys,validate='one_to_one')
    assert len(C)==153900
    C['model']=gen
    return C
def cellaucs(C,outcome,by,groups=None):
    rows=[]
    for key,c in C.groupby(by):
        pos=c[outcome].values.astype(float); neg=c['pass'].values.astype(float)
        if pos.sum()<5 or neg.sum()<5: continue
        r=dict(zip(by,key if isinstance(key,tuple) else (key,))); r.update(npos=pos.sum(),nneg=neg.sum())
        for p in PRED: r[p]=wauc(c[p].values,pos,neg)
        rows.append(r)
    return pd.DataFrame(rows)
if __name__=='__main__':
    for gen in ['llama','qwen']:
        C=table(gen); C.to_parquet(f'{W}/counts_{gen}.parquet'); print(gen,'ok',C[['pass','forgotten','attempted','near_miss','quirk','unclear']].sum().to_dict())
