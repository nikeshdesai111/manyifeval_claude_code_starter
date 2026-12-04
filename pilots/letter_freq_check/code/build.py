"""Build the letter_frequency analysis table for one model and one split (TRAIN or TEST).
Explicit rule features: letter, target N, relation (at least / less than).
Natural frequency of the letter, two versions:
  nat_corpus: mean count of that letter per response over ALL S3-TRAIN responses of the same model whose prompt has no
              letter_frequency rule on that letter (one number per model x letter; uses TRAIN responses only, so it is
              available before any TEST response is seen).
  nat_task  : mean count over the same model's responses to prompts of the SAME TASK that do not contain this rule
              (the same split's responses; an 'oracle' that needs generations of the task). Also p_ok_task: share of those
              responses that would already satisfy the rule."""
import pandas as pd, numpy as np, json, sys
U='/mnt/user-data/uploads/manyifeval_claude_code_starter'; W='/home/user/lfc/work'
T='keywords:letter_frequency'
sp=json.load(open(f'{U}/results/split_s3/proposed_split.json')); TRG=set(sp['train_groups']); TEG=set(sp['test_groups'])
fold_of=json.load(open(f'{U}/results/cv_s3/folds.json'))['fold_of_group']
def manifest(split):
    if split=='train':
        P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','group_id','task_key','k'])
        PR=pd.read_parquet(f'{U}/data/manifest/prompt_rules.parquet',columns=['prompt_id','position','rule_id','type_id','kwargs_json','group_id'])
        P=P[P.group_id.isin(TRG)]; PR=PR[PR.group_id.isin(TRG)]
    else:
        P=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','group_id','task_key','k'])
        PR=pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompt_rules.parquet',columns=['prompt_id','position','rule_id','type_id','kwargs_json','group_id'])
        assert set(P.group_id)<=TEG
    return P,PR
def nat_corpus(gen):
    P,PR=manifest('train'); Lt=pd.read_parquet(f'{W}/letters_{gen}.parquet'); Lt=Lt[Lt.prompt_id.isin(set(P.prompt_id))]
    lf=PR[PR.type_id==T].copy(); lf['letter']=[json.loads(k)['letter'] for k in lf.kwargs_json]
    out={}
    for l in [chr(i) for i in range(97,123)]:   # all letters, so TEST letters absent from TRAIN rules are covered
        bad=set(lf.prompt_id[lf.letter==l]); out[l]=float(Lt[~Lt.prompt_id.isin(bad)][l].mean())
    return out
def build(gen,split):
    P,PR=manifest(split)
    Lt=pd.read_parquet(f'{W}/letters_{gen}.parquet'); Lt=Lt[Lt.prompt_id.isin(set(P.prompt_id))]
    if split=='test': Lt=Lt.drop_duplicates('response_id')
    Lt=Lt.merge(P[['prompt_id','task_key']],on='prompt_id')
    lf=PR[PR.type_id==T].copy(); kw=[json.loads(k) for k in lf.kwargs_json]
    lf['letter']=[k['letter'] for k in kw]; lf['N']=[k['let_frequency'] for k in kw]; lf['relation']=[k['let_relation'] for k in kw]
    lf=lf.merge(P[['prompt_id','task_key','k']],on='prompt_id')
    nc=json.load(open(f'{W}/nat_corpus_{gen}.json')); lf['nat_corpus']=lf.letter.map(nc)
    # nat_task: per (task, rule) mean count over responses of same-task prompts WITHOUT this rule
    rows=[]
    for (tk,rid),c in lf.groupby(['task_key','rule_id']):
        l=c.letter.iloc[0]; N=c.N.iloc[0]; rel=c.relation.iloc[0]
        r=Lt[(Lt.task_key==tk)&~Lt.prompt_id.isin(set(c.prompt_id))][l].values
        ok=(r<N) if rel=='less than' else (r>=N)
        rows.append((tk,rid,r.mean(),np.median(r),ok.mean(),len(r)))
    nt=pd.DataFrame(rows,columns=['task_key','rule_id','nat_task','nat_task_med','p_ok_task','n_nat'])
    lf=lf.merge(nt,on=['task_key','rule_id'])
    # labels + predictions
    keys=['prompt_id','position','rule_id']
    if split=='train':
        L=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=keys+['v','n'])
        d=None
        for p in ['B2','H2','RCAP','REF_structure']:
            x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=keys+['type_id','fold','selected'])
            x=x[x.type_id==T][keys+(['fold'] if d is None else [])+['selected']].rename(columns={'selected':p})
            d=x if d is None else d.merge(x,on=keys,validate='one_to_one')
        lf=lf.merge(d,on=keys,validate='one_to_one')
        assert (lf.fold==lf.group_id.map(fold_of)).all()
    else:
        orig=set(pd.read_parquet(f'{U}/data/evaluation_expansion_s3/prompts.parquet',columns=['prompt_id','is_original']).query('is_original').prompt_id)
        m=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=keys+['v','n'])
        m=m[m.prompt_id.isin(orig)]
        e=pd.read_parquet(f'{U}/data/verification/{gen}/expansion_s3_20261123/labels_prompt_rule.parquet',columns=keys+['v','n'])
        L=pd.concat([m,e]).drop_duplicates(keys)
        pr=pd.read_parquet(f'{U}/data/eval_s3/predictions/{gen}_obj1.parquet',columns=keys+['B2','H2','RCAP','REF_structure'])
        lf=lf.merge(pr,on=keys,validate='one_to_one'); lf['fold']=-1
    lf=lf.merge(L,on=keys,how='left',validate='one_to_one'); assert lf.n.notna().all() and (lf.n==20).all()
    return lf
if __name__=='__main__':
    gen,split=sys.argv[1],sys.argv[2]
    if split=='train': json.dump(nat_corpus(gen),open(f'{W}/nat_corpus_{gen}.json','w'),indent=1)
    d=build(gen,split); d.to_parquet(f'{W}/lf_{gen}_{split}.parquet')
    print(gen,split,len(d),'groups',d.group_id.nunique(),'viol',round(d.v.sum()/d.n.sum(),3),d.relation.value_counts().to_dict(),flush=True)
