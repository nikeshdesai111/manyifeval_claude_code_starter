"""Score the targeted heads (held-out fold predictions) with the same balanced cell protocol as boot.py.
Gap = HID - TEXT AUROC. Cells need >=10 forgotten, >=10 attempted, >=10 pass. 300 group-bootstrap draws."""
import pandas as pd, numpy as np, sys
sys.path.insert(0,'code'); from analyze import wauc
W='/home/user/fva'; rng=np.random.default_rng(3); NB=300; rows=[]
def st(cells,w):
    r={}
    for o,s in [('forgotten','f'),('attempted','a')]:
        for fs in ['STRUCT','TEXT','HID']:
            r[(o,fs)]=np.nanmean([wauc(c[f'{fs}_{s}'].values,c[o].values*w[c.gi.values],c['pass'].values*w[c.gi.values]) for c in cells])
    return r
for gen in ['llama','qwen']:
    C=pd.read_parquet(f'{W}/refit_{gen}.parquet'); X=C[C.typ!='letter_frequency']
    for lab,sub in [('all (no letter_freq)',X),('k=4-5',X[X.k>=4]),('position 4-5',X[X.position>=4]),('letter_frequency',C[C.typ=='letter_frequency'])]:
        sub=sub.copy(); gs=np.array(sorted(sub.group_id.unique())); sub['gi']=np.searchsorted(gs,sub.group_id)
        cells=[c for _,c in sub.groupby(['typ','k','position']) if (c[['forgotten','attempted','pass']].sum()>=10).all()]
        pt=st(cells,np.ones(len(gs))); bs=[st(cells,np.bincount(rng.integers(0,len(gs),len(gs)),minlength=len(gs)).astype(float)) for _ in range(NB)]
        r=dict(model=gen,slice=lab,cells=len(cells))
        for o in ['forgotten','attempted']:
            for fs in ['STRUCT','TEXT','HID']: r[f'{o}:{fs}']=pt[(o,fs)]
        for name,fn in [('gap_forgotten',lambda d:d[('forgotten','HID')]-d[('forgotten','TEXT')]),('gap_attempted',lambda d:d[('attempted','HID')]-d[('attempted','TEXT')])]:
            v=np.array([fn(b) for b in bs]); r[name]=fn(pt); r[name+' CI']=f'[{np.nanpercentile(v,2.5):+.3f}, {np.nanpercentile(v,97.5):+.3f}]'
        v=np.array([b[('forgotten','HID')]-b[('forgotten','TEXT')]-b[('attempted','HID')]+b[('attempted','TEXT')] for b in bs])
        r['f_minus_a']=r['gap_forgotten']-r['gap_attempted']; r['f_minus_a CI']=f'[{np.nanpercentile(v,2.5):+.3f}, {np.nanpercentile(v,97.5):+.3f}]'
        rows.append(r); print(gen,lab,flush=True)
R=pd.DataFrame(rows); R.to_csv(f'{W}/tables_refit_gap.csv',index=False); pd.set_option('display.width',300)
print(R.round(3).to_string())
