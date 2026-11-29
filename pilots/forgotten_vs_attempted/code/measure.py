"""Measure, for every S3-TRAIN response x pool rule of its group, the quantity the official checker uses.
Rows where the rule is in the prompt are classified later; rows where it is absent give the per-task baseline."""
import pandas as pd, numpy as np, json, re, glob, sys, collections
from nltk.tokenize import TreebankWordTokenizer
from concurrent.futures import ProcessPoolExecutor
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'
TB=TreebankWordTokenizer()
def caps_words(t):
    w=TB.tokenize(t); return sum(x.isupper() for x in w), sum(x=='I' for x in w)
def measure_rule(t,typ,kw):
    tl=t.lower()
    if typ=='letter_frequency': return collections.Counter(tl)[kw['letter']], np.nan
    if typ=='frequency': return len(re.findall(kw['keyword'],t,flags=re.I)), np.nan
    if typ=='existence': return sum(bool(re.search(k,t,flags=re.I)) for k in kw['keywords']), len(kw['keywords'])
    if typ=='forbidden_words': return sum(bool(re.search(r'\b'+k+r'\b',t,flags=re.I)) for k in kw['forbidden_words']), sum(len(re.findall(r'\b'+k+r'\b',t,flags=re.I)) for k in kw['forbidden_words'])
    if typ=='capital_word_frequency': return caps_words(t)
    return np.nan, np.nan
def measure_text(t):
    s=t.strip()
    letters=[c for c in t if c.isalpha()]
    nl=max(len(letters),1)
    star=len(re.findall(r"^\s*\*[^\*].*$",t,flags=re.M)); dash=len(re.findall(r"^\s*-.*$",t,flags=re.M))
    paras=re.split(r"\s?\*\*\*\s?",t); npar=len(paras); broken=False
    for i,p in enumerate(paras):
        if not p.strip():
            if i==0 or i==len(paras)-1: npar-=1
            else: broken=True
    first=s.split('\n',1)[0].strip()
    return dict(frac_upper=sum(c.isupper() for c in letters)/nl, frac_lower=sum(c.islower() for c in letters)/nl,
        is_upper=t.isupper(), is_lower=t.islower(), star=star, dash=dash, has_divider='***' in t, npar=npar, par_broken=broken,
        q_start=len(s)>1 and s[0]=='"', q_end=len(s)>1 and s[-1]=='"', q_firstline=len(first)>1 and first[0]=='"' and first[-1]=='"' and '\n' in s,
        n_commas=t.count(','), n_ph=len(re.findall(r"\[.*?\]",t)), has_ltlt='<<' in t,
        has_title=any(x.lstrip('<').rstrip('>').strip() for x in re.findall(r"<<[^\n]+>>",t)),
        n_words=len(re.findall(r"\w+",t)), n_numbered=len(re.findall(r"^\s*\d+[.)]\s",t,flags=re.M)), n_inline=len(re.findall(r"(?:^|\s)\*\s+\S",t)), n_otherbul=len(re.findall(r"^\s*[•+]\s",t,flags=re.M)))
def work(args):
    path,gen,train,pool=args
    g=pd.read_parquet(path,columns=['response_id','prompt_id','response_text','hit_max_tokens'])
    g=g[g.prompt_id.isin(train)]
    out_r=[];out_t=[]
    for rid,pid,t,hm in zip(g.response_id,g.prompt_id,g.response_text,g.hit_max_tokens):
        m=measure_text(t); m.update(response_id=rid,prompt_id=pid,hit_max=hm); out_t.append(m)
        for rule_id,typ,kw in pool[pid]:
            if typ in ('letter_frequency','frequency','existence','forbidden_words','capital_word_frequency'):
                a,b=measure_rule(t,typ,kw); out_r.append((rid,pid,rule_id,a,b))
    return pd.DataFrame(out_t), pd.DataFrame(out_r,columns=['response_id','prompt_id','rule_id','q','q2'])
if __name__=='__main__':
    gen=sys.argv[1]
    sp=json.load(open(f'{U}/results/split_s3/proposed_split.json'))
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','group_id'])
    train=set(P.prompt_id[P.group_id.isin(sp['train_groups'])]); assert not set(P.group_id[P.prompt_id.isin(train)])&set(sp['test_groups'])
    pools={}
    for l in open(f'{U}/data/manifest/rule_pools.jsonl') if False else []: pass
    PR=pd.read_parquet(f'{U}/data/manifest/prompt_rules.parquet',columns=['group_id','rule_id','type_id','kwargs_json']).drop_duplicates(['group_id','rule_id'])
    gp={g:[(r,t.split(':')[1],json.loads(k)) for r,t,k in zip(x.rule_id,x.type_id,x.kwargs_json)] for g,x in PR.groupby('group_id')}
    pool={p:gp[g] for p,g in zip(P.prompt_id,P.group_id) if p in train}
    files=sorted(glob.glob(f'{U}/data/generations/{gen}/main/shard_*.parquet'))
    with ProcessPoolExecutor(4) as ex: res=list(ex.map(work,[(f,gen,train,pool) for f in files]))
    T=pd.concat([r[0] for r in res]); R=pd.concat([r[1] for r in res])
    print(gen,len(T),len(R)); assert len(T)==36900*20
    T.to_parquet(f'/home/user/fva/meas_text_{gen}.parquet'); R.to_parquet(f'/home/user/fva/meas_rule_{gen}.parquet')
