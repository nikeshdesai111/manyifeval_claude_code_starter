import pandas as pd, numpy as np, sys
sys.path.insert(0,'code'); from analyze import wauc
W='/home/user/fva'; rows=[]
for gen in ['llama','qwen']:
    C=pd.read_parquet(f'{W}/counts_{gen}.parquet')
    for o in ['forgotten','attempted']:
        for (t,k,p),c in C.groupby(['typ','k','position']):
            pos=c[o].values.astype(float); neg=c['pass'].values.astype(float)
            if pos.sum()<10 or neg.sum()<10: continue
            r=dict(model=gen,outcome=o,typ=t,k=k,position=p,npos=pos.sum())
            for m in ['REF_structure','B2','H2','RCAP']: r[m]=wauc(c[m].values,pos,neg)
            rows.append(r)
R=pd.DataFrame(rows); R.to_csv(f'{W}/tables_cells_type_k_pos.csv',index=False)
T=R.groupby(['typ','outcome','model']).agg(cells=('B2','size'),npos=('npos','sum'),B2=('B2','mean'),H2=('H2','mean'),RCAP=('RCAP','mean')).reset_index()
T['H2-B2']=T.H2-T.B2; T['RCAP-B2']=T.RCAP-T.B2
T.to_csv(f'{W}/tables_type_level.csv',index=False)
pd.set_option('display.width',250)
print(T.pivot_table(index='typ',columns=['outcome','model'],values=['B2','H2-B2','RCAP-B2','npos']).round(3).to_string())
