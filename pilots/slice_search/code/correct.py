import pandas as pd, numpy as np
def holm(p):
    p=np.asarray(p,float); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for i,j in enumerate(o): run=max(run,(m-i)*p[j]); adj[j]=min(1,run)
    return adj
def bh(p):
    p=np.asarray(p,float); o=np.argsort(p)[::-1]; m=len(p); adj=np.empty(m); run=1
    for i,j in enumerate(o): r=m-i; run=min(run,p[j]*m/r); adj[j]=run
    return adj
t=pd.read_csv('test_by_type.csv'); tr=pd.read_csv('train_by_type.csv')
g=t[t.kind=='gap'].copy()
# exclude types with no outcome variance (AUROC undefined)
for (gen,pr),x in g.groupby(['gen','predictor']):
    for m in ['nll','auroc','brier','ece']:
        ok=x[m+'_p'].notna()&x['auroc'].notna()
        g.loc[x.index[ok],m+'_holm']=holm(x.loc[ok,m+'_p']); g.loc[x.index[ok],m+'_bh']=bh(x.loc[ok,m+'_p'])
trg=tr[tr.kind=='gap'][['gen','type','predictor','auroc','auroc_lo','auroc_p','nll','nll_lo']].rename(columns=lambda c:c if c in['gen','type','predictor'] else 'train_'+c)
g=g.merge(trg,on=['gen','type','predictor'],how='left')
g.to_csv('test_by_type_corrected.csv',index=False)
pd.set_option('display.width',250)
for pr in ['B2->H2','B2->RCAP']:
  print(pr); x=g[g.predictor==pr]
  print(x[['gen','type','viol_rate','pools','auroc','auroc_lo','auroc_hi','auroc_p','auroc_holm','auroc_bh','nll','nll_lo','nll_hi','nll_holm','brier','brier_lo','ece','train_auroc','train_auroc_lo']].sort_values(['gen','auroc'],ascending=[True,False]).round(4).to_string(index=False))
