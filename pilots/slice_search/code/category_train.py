import pandas as pd, numpy as np
from metrics import *
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'
cat=pd.read_parquet(f'{U}/data/manifest/prompt_rules.parquet',columns=['type_id','category']).drop_duplicates().set_index('type_id').category
FMT={'formatting','beginning_ending'}
rows=[]
for gen in ['llama','qwen']:
    d=pd.read_parquet(f'd_{gen}.parquet'); d['fam']=np.where(d.type_id.map(cat).isin(FMT),'format (formatting + beginning/ending)','other (keywords, counts, case, punctuation)')
    for fam,g in d.groupby('fam'):
        g=g.reset_index(drop=True); v=g.v.values.astype(float); n=g.n.values.astype(float)
        for cand in ['H2','RCAP']:
            obs=gaps(g[cand].values,g.B2.values,v,n); bs=boot_gaps(g,cand,'B2',1000,5)
            rows.append(dict(gen=gen,family=fam,cand=cand,viol=v.sum()/n.sum(),auc_B2=wauc(g.B2.values,v,n),auc_cand=wauc(g[cand].values,v,n),**summarize(obs,bs)))
            r=rows[-1]; print(gen,fam,cand,f"AUC {r['auc_B2']:.3f}->{r['auc_cand']:.3f} gap {r['auroc']:+.3f} [{r['auroc_lo']:+.3f},{r['auroc_hi']:+.3f}] NLL {r['nll']:+.4f} [{r['nll_lo']:+.4f},{r['nll_hi']:+.4f}]",flush=True)
pd.DataFrame(rows).to_csv('/mnt/project-files/pilots/slice_search/tables/category_train.csv',index=False)
