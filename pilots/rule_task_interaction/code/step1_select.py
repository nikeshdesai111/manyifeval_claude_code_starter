# Step 1: labels only. No prediction file is read here.
import pandas as pd, numpy as np
from common import train_labels
rows=[]
for gen in ['llama','qwen']:
    d=train_labels(gen)
    t=d.groupby(['type_id','group_id','rule_id','task_key'])[['v','n']].sum().reset_index(); t['r']=t.v/t.n
    g=t.groupby(['type_id','group_id']).agg(sd=('r','std'),ntask=('r','size'),rmin=('r','min'),rmax=('r','max'),nresp=('n','mean')).reset_index()
    g['noise_var']=0  # binomial noise for reference
    for T,x in g.groupby('type_id'):
        y=t[t.type_id==T]; S=float(np.sqrt((x.sd**2).mean()))
        noise=float(np.sqrt(((y.r*(1-y.r)/y.n)).mean()))   # rough binomial SD of a single task rate
        rows.append(dict(model=gen,type_id=T,S_rms_within_group_task_sd=S,binomial_sd_ref=noise,groups=len(x),
            violations=int(d.v[d.type_id==T].sum()),viol_rate=d.v[d.type_id==T].sum()/d.n[d.type_id==T].sum(),
            task_rate_min=y.r.min(),task_rate_max=y.r.max(),task_rate_sd_all=y.r.std()))
r=pd.DataFrame(rows)
r['eligible_counts']=(r.violations>=1000)&(r.groups>=10)
r['selected']=r.eligible_counts&(r.S_rms_within_group_task_sd>=0.10)
for gen in ['llama','qwen']:
    m=r.model==gen
    if r.selected[m].sum()<2:
        top=r[m&r.eligible_counts].nlargest(2,'S_rms_within_group_task_sd').index; r.loc[top,'selected']=True; r.loc[top,'fallback']=True
r=r.sort_values(['model','S_rms_within_group_task_sd'],ascending=[True,False])
r.to_csv('../tables/step1_type_selection.csv',index=False)
pd.set_option('display.width',250); print(r.round(3).to_string(index=False))
