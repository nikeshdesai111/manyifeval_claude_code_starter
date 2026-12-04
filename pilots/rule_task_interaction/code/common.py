import pandas as pd, numpy as np, json
U='/mnt/user-data/uploads/manyifeval_claude_code_starter'
KEYS=['prompt_id','position','rule_id']
def split():
    s=json.load(open(f'{U}/results/split_s3/proposed_split.json')); return set(s['train_groups']),set(s['test_groups'])
def train_labels(gen):
    tr,te=split()
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','group_id','task_key','config_id','k'])
    P=P[P.group_id.isin(tr)]
    L=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=KEYS+['type_id','n','v'])
    L=L[L.prompt_id.isin(set(P.prompt_id))]          # TEST rows dropped before use
    d=L.merge(P,on='prompt_id',validate='many_to_one')
    assert d.group_id.nunique()==50 and not set(d.group_id)&te and len(d)==153900
    return d
