# python3 run.py train B   -> tables/train_bands.csv, tables/train_contrasts.csv
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from common import *
SPLIT=sys.argv[1]; B=int(sys.argv[2]); SEED=20261126
DS=['D1','D2','D3','D4']; PROBES=['H2','RCAP']; MET=['auroc_wt','auroc','rel_nll','rel_brier','nll','brier']

def slices(d,D):
    x=d[D]; s={b:(band6(x)==b).values for b in BAND6}
    s['medium']=is_mid(x).values; s['outside']=~s['medium']; s['easy']=(x<0.10).values; s['hard']=(x>=0.90).values
    return s

def one(args):
    gen,i=args
    d=DATA[gen]; gid=d.gidx.values; G=gid.max()+1
    w=np.bincount(np.random.default_rng(SEED+i).integers(0,G,G),minlength=G)[gid].astype(float)
    out=[]
    for D in DS:
        S=SL[gen][D]
        for sl in ['medium','outside','easy','hard']:
            m=S[sl]; sub=d[m]
            if m.sum()==0: continue
            for p in PROBES:
                r=gap(sub,p,'B2',w[m]); out.append((D,sl,p,*[r[k] for k in MET]))
    return out

DATA={}; SL={}
for gen in ['llama','qwen']:
    d=load_train(gen); d['gidx']=pd.factorize(d.group_id)[0]; DATA[gen]=d; SL[gen]={D:slices(d,D) for D in DS}

if __name__=='__main__':
    rows=[]
    for gen,d in DATA.items():
        for D in DS:
            for sl,m in SL[gen][D].items():
                sub=d[m]
                if len(sub)==0: continue
                mb=metrics(sub,'B2'); mr=metrics(sub,'REF_structure')
                for p in PROBES:
                    r=gap(sub,p); mc=metrics(sub,p)
                    rows.append(dict(model=gen,D=D,slice=sl,probe=p,rows=int(m.sum()),groups=sub.group_id.nunique(),viol=mb['viol'],
                        B2_auroc_wt=mb['auroc_wt'],probe_auroc_wt=mc['auroc_wt'],ref_auroc_wt=mr['auroc_wt'],
                        B2_nll=mb['nll'],probe_nll=mc['nll'],**{'gap_'+k:r[k] for k in MET}))
    T=pd.DataFrame(rows); T.to_csv(f'../tables/{SPLIT}_bands.csv',index=False)
    with Pool(4) as pool:
        res={gen:pool.map(one,[(gen,i) for i in range(B)]) for gen in DATA}
    C=[]
    for gen in DATA:
        A=np.array([[r[3:] for r in draw] for draw in res[gen]])   # B x cells x MET
        keys=[r[:3] for r in res[gen][0]]; ix={k:j for j,k in enumerate(keys)}
        for D in DS:
            for p in PROBES:
                for other in ['outside','easy','hard']:
                    if (D,other,p) not in ix: continue
                    obs_m=T[(T.model==gen)&(T.D==D)&(T.probe==p)&(T.slice=='medium')].iloc[0]
                    obs_o=T[(T.model==gen)&(T.D==D)&(T.probe==p)&(T.slice==other)].iloc[0]
                    for mi,k in enumerate(MET):
                        bs=A[:,ix[(D,'medium',p)],mi]-A[:,ix[(D,other,p)],mi]; bs=bs[~np.isnan(bs)]
                        obs=obs_m['gap_'+k]-obs_o['gap_'+k]; lo,hi=np.percentile(bs,[2.5,97.5])
                        pv=min(1,2*min((bs<=0).mean(),(bs>=0).mean()))
                        C.append(dict(model=gen,D=D,probe=p,contrast='medium-'+other,metric=k,gap_medium=obs_m['gap_'+k],gap_other=obs_o['gap_'+k],
                                      contrast_value=obs,lo=lo,hi=hi,p=max(pv,1/len(bs)),nboot=len(bs)))
    pd.DataFrame(C).to_csv(f'../tables/{SPLIT}_contrasts.csv',index=False); print('done')
