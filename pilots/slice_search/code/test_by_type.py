# S3 TEST per-rule-type table (Objective 1 unblinded 2026-11-24; requested by Nicky 2026-11-25). Frozen refits, nothing tuned.
import numpy as np, pandas as pd
from multiprocessing import Pool
from metrics import *
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'
def frame(gen):
    PR=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompt_rules.parquet',columns=['prompt_id','position','rule_id','type_id','group_id'])
    P=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','is_original','prompt_sha256'])
    orig=set(P.prompt_id[P.is_original])
    m=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=['prompt_id','position','rule_id','v','n','prompt_sha256'])
    m=m[m.prompt_id.isin(orig)]
    sha=P.set_index('prompt_id').prompt_sha256; assert (m.prompt_sha256.values==sha.loc[m.prompt_id].values).all()
    e=pd.read_parquet(f'{U}/data/verification/{gen}/expansion_s3_20261123/labels_prompt_rule.parquet',columns=['prompt_id','position','rule_id','v','n'])
    L=pd.concat([m[['prompt_id','position','rule_id','v','n']],e],ignore_index=True)
    g=PR.merge(L,on=['prompt_id','position','rule_id'],how='left',validate='one_to_one'); assert len(g)==115236 and (g.n==20).all()
    pr=pd.read_parquet(f'{U}/data/eval_s3/predictions/{gen}_obj1.parquet').drop(columns=['type_id','group_id'])
    return g.merge(pr,on=['prompt_id','position','rule_id'],validate='one_to_one')
def job(a):
    gen,t=a; g=pd.read_parquet(f'test_{gen}.parquet'); g=g[g.type_id==t].reset_index(drop=True)
    v=g.v.values.astype(float); n=g.n.values.astype(float)
    base=dict(gen=gen,type=t.split(':')[1],viol_rate=v.sum()/n.sum(),violations=int(v.sum()),pools=g.group_id.nunique())
    rows=[dict(base,kind='metric',predictor=p,**allm(g[p].values,v,n)) for p in ['REF_structure','B2','H2','RCAP']]
    for cand in ['H2','RCAP']:
        obs=gaps(g[cand].values,g.B2.values,v,n); bs=boot_gaps(g,cand,'B2',4000,20261125)
        rows.append(dict(base,kind='gap',predictor=f'B2->{cand}',**summarize(obs,bs)))
    return rows
if __name__=='__main__':
    for gen in ['llama','qwen']:
        d=frame(gen); d.to_parquet(f'test_{gen}.parquet'); print(gen,len(d),flush=True)
    jobs=[(gen,t) for gen in ['llama','qwen'] for t in sorted(pd.read_parquet(f'test_{gen}.parquet',columns=['type_id']).type_id.unique())]
    with Pool(4) as P: res=P.map(job,jobs)
    pd.DataFrame([r for x in res for r in x]).to_csv('test_by_type.csv',index=False); print('done')
