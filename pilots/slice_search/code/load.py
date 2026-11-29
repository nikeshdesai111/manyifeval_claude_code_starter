import pandas as pd, numpy as np, json
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'
REPO='/home/user/manyifeval_claude_code_starter'
PRED=['B2','H2','RCAP','H1','XH1','REF_structure','B2+H1+A1']
def load(gen):
    keys=['prompt_id','position','rule_id']
    d=None
    for p in PRED:
        x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=keys+['type_id','fold','selected'])
        x=x.rename(columns={'selected':p,'fold':'fold_'+p})
        if d is not None: x=x.drop(columns='type_id')
        d=x if d is None else d.merge(x,on=keys,validate='one_to_one')
    L=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=keys+['n','v'])
    L=L[L.prompt_id.isin(set(d.prompt_id))]   # TRAIN rows only; test rows dropped before use
    d=d.merge(L,on=keys,validate='one_to_one')
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','group_id','k','task_family','task_key'])
    d=d.merge(P,on='prompt_id',validate='many_to_one')
    sp=json.load(open(f'{REPO}/results/split_s3/proposed_split.json'))
    assert not set(d.group_id)&set(sp['test_groups']) and d.group_id.nunique()==50 and len(d)==153900
    PR=pd.read_parquet(f'{U}/data/manifest/prompt_rules.parquet',columns=keys+['kwargs_json'])
    d=d.merge(PR,on=keys,validate='one_to_one')
    return d
