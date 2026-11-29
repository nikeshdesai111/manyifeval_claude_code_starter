# Pre-specified: prespec_test_format_family.md
import numpy as np, pandas as pd
from metrics import *
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'
cat=pd.read_parquet(f'{U}/data/manifest/prompt_rules.parquet',columns=['type_id','category']).drop_duplicates().set_index('type_id').category
B=10000; SEED=20261125
def gapdiff_boot(g1,g2,cand,B,seed):
    # bootstrap the format-minus-other AUROC gap difference, resampling pools jointly
    pools=sorted(set(g1.group_id)|set(g2.group_id)); rng=np.random.default_rng(seed)
    i1={p:np.where(g1.group_id.values==p)[0] for p in pools}; i2={p:np.where(g2.group_id.values==p)[0] for p in pools}
    a=lambda g,ii,m: wauc(g[m].values[ii],g.v.values[ii],g.n.values[ii])
    out=np.empty(B)
    for b in range(B):
        s=rng.choice(pools,len(pools)); j1=np.concatenate([i1[p] for p in s]); j2=np.concatenate([i2[p] for p in s])
        out[b]=(a(g1,j1,cand)-a(g1,j1,'B2'))-(a(g2,j2,cand)-a(g2,j2,'B2'))
    return out
rows=[]
for gen in ['llama','qwen']:
    d=pd.read_parquet(f'test_{gen}.parquet'); c=d.type_id.map(cat)
    for version,fmt in [('primary',c.isin(['formatting','beginning_ending'])),('sensitivity_with_paragraphs',c.isin(['formatting','beginning_ending'])|d.type_id.str.endswith('number_paragraphs'))]:
        G={'format':d[fmt].reset_index(drop=True),'other':d[~fmt].reset_index(drop=True)}
        for fam,g in G.items():
            v=g.v.values.astype(float); n=g.n.values.astype(float)
            base=dict(gen=gen,version=version,family=fam,rows=len(g),viol_rate=v.sum()/n.sum(),pools=g.group_id.nunique(),types=g.type_id.nunique())
            for p in ['REF_structure','B2','H2','RCAP']: rows.append(dict(base,kind='metric',predictor=p,**allm(g[p].values,v,n)))
            for cand in ['H2','RCAP']:
                obs=gaps(g[cand].values,g.B2.values,v,n); bs=boot_gaps(g,cand,'B2',B if version=='primary' else 2000,SEED)
                r=dict(base,kind='gap',predictor=f'B2->{cand}',**summarize(obs,bs))
                if version=='primary' and fam=='format' and cand=='H2': r['auroc_perm_p']=perm_p(g,'H2','B2',B,SEED)
                rows.append(r); print(gen,version,fam,cand,f"AUROC gap {r['auroc']:+.4f} [{r['auroc_lo']:+.4f},{r['auroc_hi']:+.4f}] p={r['auroc_p']:.4f} | NLL {r['nll']:+.4f} [{r['nll_lo']:+.4f},{r['nll_hi']:+.4f}] | Brier {r['brier']:+.4f} [{r['brier_lo']:+.4f},{r['brier_hi']:+.4f}] | ECE {r['ece']:+.4f} [{r['ece_lo']:+.4f},{r['ece_hi']:+.4f}]",flush=True)
        if version=='primary':
            for cand in ['H2','RCAP']:
                bd=gapdiff_boot(G['format'],G['other'],cand,2000,SEED)
                fo=[x for x in rows if x['gen']==gen and x['version']==version and x['kind']=='gap' and x['predictor']==f'B2->{cand}']
                obs=fo[0]['auroc']-fo[1]['auroc'] if fo[0]['family']=='format' else fo[1]['auroc']-fo[0]['auroc']
                lo,hi=np.percentile(bd,[2.5,97.5]); p=max(2*min((bd<=0).mean(),(bd>=0).mean()),1/len(bd))
                rows.append(dict(gen=gen,version=version,family='format minus other',kind='diff',predictor=f'B2->{cand}',auroc=obs,auroc_lo=lo,auroc_hi=hi,auroc_p=p))
                print(gen,'format-other',cand,f'{obs:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f}',flush=True)
pd.DataFrame(rows).to_csv('test_family.csv',index=False); print('done')
