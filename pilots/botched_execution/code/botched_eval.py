"""'Probes catch botched execution' as a pooled claim. Target: attempted or near-miss (botched) vs pass, per response.
Forgotten, verifier quirks and unclear responses are dropped. Held-out predictions from code/refit.py <gen> botched
(per-type ridge-logistic heads, outer folds = results/cv_s3/folds.json). Within each model only.
Metrics per response: NLL, Brier, pooled AUROC, within-type AUROC (mean over types), ECE (15 equal-mass bins),
calibration slope/intercept (logistic recalibration). 300 group-bootstrap draws (calibration slope/intercept: point estimates only) over the 50 TRAIN groups.
Secondary: AUROC of the saved V2 heads (trained on any violation) on the same botched-vs-pass target."""
import pandas as pd, numpy as np, sys
sys.path.insert(0,'code'); from analyze import wauc
W='/home/user/fva'; NB=300; POINT=[True]; rng=np.random.default_rng(20261125)
FS=['STRUCT','TEXT','HID','BOTH']; SAVED=['B2','H2','RCAP']
from sklearn.linear_model import LogisticRegression
def calib(p,pos,neg):
    z=np.log(p/(1-p)); X=np.r_[z,z][:,None]; y=np.r_[np.ones(len(z)),np.zeros(len(z))]; w=np.r_[pos,neg]; m=w>0
    lr=LogisticRegression(C=1e6,max_iter=200).fit(X[m],y[m],sample_weight=w[m]); return float(lr.intercept_[0]),float(lr.coef_[0,0])
def ece(p,pos,neg,nb=15):
    o=np.argsort(p); p=p[o]; pos=pos[o]; n=(pos+neg[o]); cw=np.cumsum(n); edges=np.searchsorted(cw,np.linspace(0,cw[-1],nb+1)[1:-1])
    e=0
    for idx in np.split(np.arange(len(p)),edges):
        if len(idx)==0 or n[idx].sum()==0: continue
        e+=abs((p[idx]*n[idx]).sum()-pos[idx].sum())
    return e/n.sum()
def metrics(C,w):
    ww=w[C.gi.values]; pos=C.botched.values*ww; neg=C['pass'].values*ww; n=pos+neg; out={}
    for f in FS:
        p=np.clip(C[f+'_b'].values,1e-6,1-1e-6)
        out[('NLL',f)]=-(pos*np.log(p)+neg*np.log(1-p)).sum()/n.sum()
        out[('Brier',f)]=(pos*(1-p)**2+neg*p**2).sum()/n.sum()
        out[('AUROC pooled',f)]=wauc(p,pos,neg)
        out[('ECE',f)]=ece(p,pos,neg)
        if POINT[0]: a,b=calib(p,pos,neg); out[('calib intercept',f)]=a; out[('calib slope',f)]=b
    for f in FS+SAVED:
        col=f+'_b' if f in FS else f
        out[('AUROC within-type',f)]=np.nanmean([wauc(c[col].values,c.botched.values*w[c.gi.values],c['pass'].values*w[c.gi.values]) for _,c in C.groupby('typ')])
    return out
def pertype(C,w):
    out={}
    for t,c in C.groupby('typ'):
        ww=w[c.gi.values]; pos=c.botched.values*ww; neg=c['pass'].values*ww; n=(pos+neg).sum()
        if n==0: continue
        for f in ['TEXT','HID','BOTH']:
            p=np.clip(c[f+'_b'].values,1e-6,1-1e-6); out[(t,'NLL',f)]=-(pos*np.log(p)+neg*np.log(1-p)).sum()/n; out[(t,'AUROC',f)]=wauc(p,pos,neg)
    return out
rows=[]; trows=[]
for gen in ['llama','qwen']:
    B=pd.read_parquet(f'{W}/botched_{gen}.parquet'); S=pd.read_parquet(f'{W}/counts_{gen}.parquet',columns=['prompt_id','position','rule_id']+SAVED)
    B=B.drop(columns=[c for c in SAVED if c in B]).merge(S,on=['prompt_id','position','rule_id'],validate='one_to_one')
    gs=np.array(sorted(B.group_id.unique())); B['gi']=np.searchsorted(gs,B.group_id)
    draws=[np.bincount(rng.integers(0,len(gs),len(gs)),minlength=len(gs)).astype(float) for _ in range(NB)]
    for lab,sub in [('all 15 types',B),('without letter_frequency',B[B.typ!='letter_frequency'])]:
        POINT[0]=True; pt=metrics(sub,np.ones(len(gs))); POINT[0]=False; bs=[metrics(sub,w) for w in draws]
        for (m,f),v in pt.items():
            r=dict(model=gen,subset=lab,metric=m,predictor=f,value=v,n_botched=int(sub.botched.sum()),n_pass=int(sub['pass'].sum()))
            if f in ('HID','BOTH','H2','RCAP'):
                base='TEXT' if f in ('HID','BOTH') else 'B2'
                d=np.array([b[(m,f)]-b[(m,base)] for b in bs if (m,f) in b]); r['vs']=base; r['diff']=v-pt[(m,base)]; r['lo']=np.nanpercentile(d,2.5) if len(d) else np.nan; r['hi']=np.nanpercentile(d,97.5) if len(d) else np.nan
            rows.append(r)
        print(gen,lab,flush=True)
    pt=pertype(B,np.ones(len(gs))); bs=[pertype(B,w) for w in draws]
    for t in sorted(B.typ.unique()):
        for m in ['NLL','AUROC']:
            for f in ['HID','BOTH']:
                if (t,m,f) not in pt: continue
                d=np.array([b[(t,m,f)]-b[(t,m,'TEXT')] for b in bs if (t,m,f) in b])
                trows.append(dict(model=gen,typ=t,metric=m,predictor=f,text=pt[(t,m,'TEXT')],value=pt[(t,m,f)],diff=pt[(t,m,f)]-pt[(t,m,'TEXT')],lo=np.nanpercentile(d,2.5),hi=np.nanpercentile(d,97.5),
                                  n_botched=int(B[B.typ==t].botched.sum()),viol_rate=B[B.typ==t].botched.sum()/(B[B.typ==t].botched.sum()+B[B.typ==t]['pass'].sum()),groups=B[B.typ==t].group_id.nunique()))
R=pd.DataFrame(rows); T=pd.DataFrame(trows)
R.to_csv(f'{W}/tables_botched_pooled.csv',index=False); T.to_csv(f'{W}/tables_botched_by_type.csv',index=False)
pd.set_option('display.width',300)
R['s']=R.apply(lambda r:f"{r.value:.4f}"+(f" ({r['diff']:+.4f} [{r.lo:+.4f},{r.hi:+.4f}])" if pd.notna(r.get('diff')) else ''),axis=1)
print(R.pivot_table(index=['model','subset','metric'],columns='predictor',values='s',aggfunc='first')[['STRUCT','TEXT','HID','BOTH','B2','H2','RCAP']].to_string())
T['s']=T.apply(lambda r:f"{r.text:.3f}->{r.value:.3f} ({r['diff']:+.3f} [{r.lo:+.3f},{r.hi:+.3f}])",axis=1)
print(T[T.predictor=='HID'].pivot_table(index='typ',columns=['model','metric'],values='s',aggfunc='first').to_string())
