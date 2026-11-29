import pandas as pd, numpy as np
from slice import wauc
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'
P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','ordered_type_ids'])
def boot(g,f,B=1000,seed=1):
    gs=g.group_id.unique(); idx={k:v.index.values for k,v in g.groupby('group_id')}
    rng=np.random.default_rng(seed); r=[]
    for _ in range(B):
        ii=np.concatenate([idx[x] for x in rng.choice(gs,len(gs))]); r.append(f(g.loc[ii]))
    return np.percentile(r,[2.5,97.5])
A=lambda m: (lambda x: wauc(x[m].values,x.v.values,x.n.values))
D=lambda a,b: (lambda x: wauc(x[a].values,x.v.values,x.n.values)-wauc(x[b].values,x.v.values,x.n.values))
rows=[]
for gen,t in [('llama','number_bullet_lists'),('qwen','quotation'),('qwen','number_placeholders'),('llama','number_paragraphs'),('qwen','letter_frequency'),('llama','existence')]:
    d=pd.read_parquet(f'd_{gen}.parquet'); g=d[d.type_id.str.endswith(':'+t)].reset_index(drop=True)
    r=dict(gen=gen,type=t,viol=g.v.sum()/g.n.sum(),violations=int(g.v.sum()))
    for m in ['REF_structure','B2','H2','RCAP','H1','XH1']: r['auc_'+m]=A(m)(g)
    r['H2-B2']=D('H2','B2')(g); r['H2-B2_ci']=boot(g,D('H2','B2'))
    r['H1-XH1']=D('H1','XH1')(g); r['H1-XH1_ci']=boot(g,D('H1','XH1'))
    rows.append(r); print(r,flush=True)
pd.DataFrame(rows).to_pickle('boot.pkl')
# Qwen quotation: companion check
d=pd.read_parquet('d_qwen.parquet').merge(P,on='prompt_id'); g=d[d.type_id.str.endswith(':quotation')].copy()
g['p']=g.v/g.n
for comp in ['number_paragraphs','number_bullet_lists','title','english_capital','number_placeholders']:
    has=g.ordered_type_ids.map(lambda L: any(x.endswith(comp) for x in L))
    print('qwen quotation with',comp,round(g.p[has].mean(),3),'without',round(g.p[~has].mean(),3))
print(g.groupby('task_family').p.mean().round(3))
t=g.groupby('task_key').p.mean(); print('task-mean p range',t.min(),t.max(),'sd',round(t.std(),3))
