# Pre-specified TEST check (prespec_test_bullets.md): number_bullet_lists only.
import numpy as np, pandas as pd, json
from metrics import *
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'
T='detectable_format:number_bullet_lists'
out=[]
for gen in ['llama','qwen']:
    PR=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompt_rules.parquet',columns=['prompt_id','position','rule_id','type_id','group_id'])
    PR=PR[PR.type_id==T]
    P=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','is_original','prompt_sha256'])
    orig=set(P.prompt_id[P.is_original])
    m=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=['prompt_id','position','rule_id','type_id','v','n','prompt_sha256'])
    m=m[(m.type_id==T)&m.prompt_id.isin(orig)&m.prompt_id.isin(set(PR.prompt_id))]
    sha=P.set_index('prompt_id').prompt_sha256; assert (m.prompt_sha256.values==sha.loc[m.prompt_id].values).all()
    e=pd.read_parquet(f'{U}/data/verification/{gen}/expansion_s3_20261123/labels_prompt_rule.parquet',columns=['prompt_id','position','rule_id','v','n'])
    L=pd.concat([m[['prompt_id','position','rule_id','v','n']],e],ignore_index=True)
    g=PR.merge(L,on=['prompt_id','position','rule_id'],how='left',validate='one_to_one')
    assert g.n.notna().all() and (g.n==20).all()
    pr=pd.read_parquet(f'{U}/data/eval_s3/predictions/{gen}_obj1.parquet'); pr=pr[pr.type_id==T].drop(columns=['type_id','group_id'])
    g=g.merge(pr,on=['prompt_id','position','rule_id'],validate='one_to_one').reset_index(drop=True)
    v=g.v.values.astype(float); n=g.n.values.astype(float)
    base=dict(gen=gen,type='number_bullet_lists',split='TEST',rows=len(g),viol_rate=v.sum()/n.sum(),violations=int(v.sum()),pools=g.group_id.nunique())
    for p in ['REF_structure','B2','H2','RCAP']: out.append(dict(base,kind='metric',predictor=p,**allm(g[p].values,v,n)))
    for cand in ['H2','RCAP']:
        obs=gaps(g[cand].values,g.B2.values,v,n); bs=boot_gaps(g,cand,'B2',10000,20261125)
        r=dict(base,kind='gap',predictor=f'B2->{cand}',**summarize(obs,bs)); r['auroc_perm_p']=perm_p(g,cand,'B2',10000,20261125); out.append(r)
    g.to_parquet(f'test_bullets_{gen}.parquet')
    print(gen,'done',flush=True)
pd.DataFrame(out).to_csv('test_bullets.csv',index=False)
