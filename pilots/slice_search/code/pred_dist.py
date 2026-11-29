# Descriptive: predicted violation probability distributions (B2, H2) vs actual rates, TEST and TRAIN OOF
import pandas as pd, numpy as np
R=[];T=[]
for gen in ['llama','qwen']:
    for split,f in [('TEST',f'test_{gen}.parquet'),('TRAIN_OOF',f'd_{gen}.parquet')]:
        d=pd.read_parquet(f,columns=['type_id','v','n','B2','H2'])
        d['type']=d.type_id.str.split(':').str[-1]
        for p in ['B2','H2']:
            b=np.minimum((d[p].values/0.05).astype(int),19)
            h=np.bincount(b,minlength=20)/len(d)
            for i,x in enumerate(h): R.append(dict(gen=gen,split=split,predictor=p,bin_lo=round(i*0.05,2),share=x))
        g=d.groupby('type').agg(actual=('v','sum'),n=('n','sum'),B2=('B2','mean'),H2=('H2','mean'),pairs=('v','size'))
        g['actual']=g.actual/g.n; g=g.drop(columns='n').reset_index(); g['gen']=gen; g['split']=split; T.append(g)
pd.DataFrame(R).to_csv('pred_hist.csv',index=False); t=pd.concat(T); t.to_csv('pred_by_type.csv',index=False)
r=pd.DataFrame(R); print((r[r.split=='TEST'].pivot_table(index='bin_lo',columns=['gen','predictor'],values='share')*100).round(2).to_string())
print((r[r.split=='TRAIN_OOF'].pivot_table(index='bin_lo',columns=['gen','predictor'],values='share')*100).round(2).to_string())
x=t[t.split=='TEST'].copy(); 
for c in ['actual','B2','H2']: x[c]=(x[c]*100).round(1)
print(x.sort_values(['gen','actual'],ascending=[True,False]).to_string(index=False))
