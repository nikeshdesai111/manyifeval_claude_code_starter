import pandas as pd, numpy as np
from slice import wauc
rng=np.random.default_rng(7)
out=[]
for gen in ['llama','qwen']:
    d=pd.read_parquet(f'd_{gen}.parquet'); d['type']=d.type_id.str.split(':').str[1]
    G=np.array(sorted(d.group_id.unique()))
    # half-split type selection
    sel=[]
    for rep in range(20):
        A=set(rng.permutation(G)[:25]); 
        for h,dd in [('A',d[d.group_id.isin(A)]),('B',d[~d.group_id.isin(A)])]:
            for t,g in dd.groupby('type'):
                r={m:wauc(g[m].values,g.v.values,g.n.values) for m in ['B2','H1','XH1','H2','RCAP','REF_structure']}
                sel.append(dict(gen=gen,rep=rep,half=h,type=t,**r))
    s=pd.DataFrame(sel); s['gap']=s.H2-s.B2; s['self']=s.H1-s.XH1
    w=s.pivot_table(index=['rep','type'],columns='half',values=['gap','self'])
    top=w.groupby(level='rep',group_keys=False).apply(lambda z:z.nlargest(2,('gap','A'))).reset_index()
    top.columns=['rep','type','gapA','gapB','selfA','selfB']
    print(gen,'top-2 types chosen on half A, scored on half B:'); print(top.groupby('type').agg(times=('rep','size'),gapA=('gapA','mean'),gapB=('gapB','mean'),selfB=('selfB','mean')).round(3))
    topS=w.groupby(level='rep',group_keys=False).apply(lambda z:z.nlargest(2,('self','A'))).reset_index()
    topS.columns=['rep','type','gapA','gapB','selfA','selfB']
    print(gen,'top-2 own-minus-other types chosen on A, scored on B:'); print(topS.groupby('type').agg(times=('rep','size'),selfA=('selfA','mean'),selfB=('selfB','mean')).round(3))
