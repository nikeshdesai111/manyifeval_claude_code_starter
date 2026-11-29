# Per-type D1 band gaps (H2 - B2 AUROC within type), TRAIN. Descriptive, no bootstrap.
import warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
from common import *
R=[]
for gen in ['llama','qwen']:
    d=load_train(gen); d['b3']=np.select([d.D1<0.10,d.D1<0.90],['easy','medium'],'hard')
    for (ty,b),s in d.groupby(['type_id','b3']):
        V=s.v.sum(); N=s.n.sum()
        if V<50 or N-V<50 or s.group_id.nunique()<5: continue
        mb=metrics(s,'B2'); mh=metrics(s,'H2')
        R.append(dict(model=gen,type_id=ty,band=b,rows=len(s),groups=s.group_id.nunique(),viol=V/N,B2=mb['auroc'],H2=mh['auroc'],gap=mh['auroc']-mb['auroc'],rel_nll=(mb['nll']-mh['nll'])/mb['nll']))
T=pd.DataFrame(R); T.to_csv('../tables/train_pertype_D1.csv',index=False)
W=T.pivot_table(index=['model','type_id'],columns='band',values='gap')
print(W.round(3).to_string())
for gen in ['llama','qwen']:
    w=W.loc[gen].dropna(subset=['easy','medium'])
    print(gen,'types with medium>easy:',int((w.medium>w.easy).sum()),'of',len(w), ' median diff',round((w.medium-w.easy).median(),3))
    w=W.loc[gen].dropna(subset=['hard','medium'])
    print(gen,'types with medium>hard:',int((w.medium>w.hard).sum()),'of',len(w))
