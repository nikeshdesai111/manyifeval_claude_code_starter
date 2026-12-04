"""Group-bootstrap CIs (1000 draws) for named type-level slices, cell-averaged over k x position (>=10 cases/cell)."""
import pandas as pd, numpy as np, sys
sys.path.insert(0,'code'); from analyze import wauc
W='/home/user/fva'; rng=np.random.default_rng(11); rows=[]
SL=[('existence','forgotten'),('english_capital','forgotten'),('number_placeholders','forgotten'),('number_bullet_lists','attempted'),('quotation','attempted')]
for gen in ['llama','qwen']:
    C=pd.read_parquet(f'{W}/counts_{gen}.parquet')
    for t,o in SL:
        c0=C[C.typ==t].copy(); gs=np.array(sorted(c0.group_id.unique())); c0['gi']=np.searchsorted(gs,c0.group_id)
        cells=[c for _,c in c0.groupby(['k','position']) if c[o].sum()>=10 and c['pass'].sum()>=10]
        if not cells: continue
        def st(w):
            r={m:np.nanmean([wauc(c[m].values,c[o].values*w[c.gi.values],c['pass'].values*w[c.gi.values]) for c in cells]) for m in ['REF_structure','B2','H2','RCAP']}
            return r
        pt=st(np.ones(len(gs))); bs=[st(np.bincount(rng.integers(0,len(gs),len(gs)),minlength=len(gs)).astype(float)) for _ in range(1000)]
        r=dict(model=gen,typ=t,outcome=o,cells=len(cells),n_cases=int(sum(c[o].sum() for c in cells)),groups=len(gs))
        for m in ['REF_structure','B2','H2','RCAP']: r[m]=pt[m]
        for m in ['H2','RCAP']:
            v=np.array([b[m]-b['B2'] for b in bs]); r[m+'-B2']=pt[m]-pt['B2']; r[m+'-B2 CI']=f'[{np.nanpercentile(v,2.5):+.3f}, {np.nanpercentile(v,97.5):+.3f}]'
        v=np.array([b['B2'] for b in bs]); r['B2 CI']=f'[{np.nanpercentile(v,2.5):.3f}, {np.nanpercentile(v,97.5):.3f}]'
        rows.append(r)
R=pd.DataFrame(rows); R.to_csv(f'{W}/tables_named_slices_bootstrap.csv',index=False); pd.set_option('display.width',300)
print(R.round(3).to_string())
