"""Per affected type, within each model: probe vs text baseline under original and cleaned labels.
Refit heads (TEXT, HID, BOTH; STRUCT reference) were trained on each label separately. Also: saved V2 heads
(B2, H2, RCAP; trained on original labels) re-scored on cleaned labels (AUROC only). 300 group-bootstrap draws."""
import pandas as pd, numpy as np, sys, warnings
sys.path.insert(0,'code'); warnings.filterwarnings('ignore')
from analyze import wauc
from botched_eval import ece, calib
W='/home/user/fva'; NB=300; rng=np.random.default_rng(5)
def met(c,w,label,point):
    ww=w[c.gi.values]; pos=c[label].values*ww; neg=(c.n_all-c[label]).values*ww; n=(pos+neg).sum(); out={}
    for f in ['STRUCT','TEXT','HID','BOTH']:
        p=np.clip(c[f'{f}_{label}'].values,1e-6,1-1e-6)
        out[('NLL',f)]=-(pos*np.log(p)+neg*np.log(1-p)).sum()/n; out[('Brier',f)]=(pos*(1-p)**2+neg*p**2).sum()/n
        out[('AUROC',f)]=wauc(p,pos,neg); out[('ECE',f)]=ece(p,pos,neg)
        if point: out[('calib slope',f)]=calib(p,pos,neg)[1]
    for f in ['B2','H2','RCAP']: out[('AUROC saved',f)]=wauc(c[f].values,pos,neg)
    return out
rows=[]
for gen in ['llama','qwen']:
    D=pd.read_parquet(f'{W}/cleanup_{gen}.parquet'); S=pd.read_parquet(f'{W}/counts_{gen}.parquet',columns=['prompt_id','position','rule_id','B2','H2','RCAP'])
    D=D.drop(columns=[c for c in ['B2','H2','RCAP','H1','XH1','REF_structure'] if c in D]).merge(S,on=['prompt_id','position','rule_id'])
    gs=np.array(sorted(D.group_id.unique())); D['gi']=np.searchsorted(gs,D.group_id)
    draws=[np.bincount(rng.integers(0,len(gs),len(gs)),minlength=len(gs)).astype(float) for _ in range(NB)]
    for t,c in D.groupby('typ'):
        P={lab:met(c,np.ones(len(gs)),lab,True) for lab in ['v_orig','v_clean']}
        Bs=[{lab:met(c,w,lab,False) for lab in ['v_orig','v_clean']} for w in draws]
        for lab in ['v_orig','v_clean']:
            for (m,f),v in P[lab].items():
                r=dict(model=gen,typ=t,label=lab,metric=m,predictor=f,value=v,viol_rate=c[lab].sum()/c.n_all.sum(),groups=c.group_id.nunique())
                base={'HID':'TEXT','BOTH':'TEXT','H2':'B2','RCAP':'B2'}.get(f)
                if base and m!='calib slope':
                    d=np.array([b[lab][(m,f)]-b[lab][(m,base)] for b in Bs]); r.update(vs=base,diff=v-P[lab][(m,base)],lo=np.nanpercentile(d,2.5),hi=np.nanpercentile(d,97.5))
                    if lab=='v_clean':
                        dd=np.array([(b['v_clean'][(m,f)]-b['v_clean'][(m,base)])-(b['v_orig'][(m,f)]-b['v_orig'][(m,base)]) for b in Bs])
                        r.update(change_vs_orig=r['diff']-(P['v_orig'][(m,f)]-P['v_orig'][(m,base)]),change_lo=np.nanpercentile(dd,2.5),change_hi=np.nanpercentile(dd,97.5))
                rows.append(r)
        print(gen,t,flush=True)
R=pd.DataFrame(rows); R.to_csv(f'{W}/tables_cleanup.csv',index=False)
pd.set_option('display.width',320); pd.set_option('display.max_colwidth',60)
x=R[R.predictor.isin(['HID','H2','RCAP','BOTH'])&R.metric.isin(['NLL','AUROC','AUROC saved','Brier','ECE'])].copy()
x['s']=x.apply(lambda r:f"{r['diff']:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]"+(f" Δ{r.change_vs_orig:+.3f} [{r.change_lo:+.3f},{r.change_hi:+.3f}]" if r.label=='v_clean' else ''),axis=1)
print(x.pivot_table(index=['model','typ','metric','predictor'],columns='label',values='s',aggfunc='first').to_string())
y=R[(R.predictor.isin(['TEXT','HID','B2','H2']))].pivot_table(index=['model','typ','metric'],columns=['label','predictor'],values='value').round(3)
print(y.to_string())
