import numpy as np, pandas as pd, sys
from multiprocessing import Pool
from metrics import *
PRED=['REF_structure','B2','H2','RCAP']
def job(a):
    gen,t=a
    d=pd.read_parquet(f'd_{gen}.parquet'); g=d[d.type_id==t].reset_index(drop=True)
    v=g.v.values.astype(float); n=g.n.values.astype(float)
    rows=[]
    base=dict(gen=gen,type=t.split(':')[1],viol_rate=v.sum()/n.sum(),violations=int(v.sum()),pools=g.group_id.nunique())
    for p in PRED:
        rows.append(dict(base,kind='metric',predictor=p,**allm(g[p].values,v,n)))
    for cand in ['H2','RCAP']:
        obs=gaps(g[cand].values,g['B2'].values,v,n); bs=boot_gaps(g,cand,'B2',2000,11)
        rows.append(dict(base,kind='gap',predictor=f'B2->{cand}',**summarize(obs,bs)))
    return rows
if __name__=='__main__':
    jobs=[(gen,t) for gen in ['llama','qwen'] for t in sorted(pd.read_parquet(f'd_{gen}.parquet',columns=['type_id']).type_id.unique())]
    with Pool(8) as P: res=P.map(job,jobs)
    pd.DataFrame([r for x in res for r in x]).to_csv('train_by_type.csv',index=False); print('done')
