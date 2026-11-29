import pandas as pd, numpy as np, sys
sys.path.insert(0,'code'); from analyze import wauc, PRED
W='/home/user/fva'
LET='letter_frequency'
def cell_table(C,outcome,by=('typ','k','position')):
    rows=[]
    for key,c in C.groupby(list(by)):
        pos=c[outcome].values.astype(float); neg=c['pass'].values.astype(float)
        if pos.sum()<10 or neg.sum()<10: continue
        r=dict(zip(by,key)); r.update(npos=pos.sum(),nneg=neg.sum(),ngroups=c.group_id.nunique())
        for p in PRED: r[p]=wauc(c[p].values,pos,neg)
        rows.append(r)
    return pd.DataFrame(rows)
def summarize(C,label):
    out=[]
    for o in ['forgotten','attempted','near_miss']:
        T=cell_table(C,o)
        r=dict(subset=label,outcome=o,cells=len(T),npos=int(T.npos.sum()))
        for p in PRED: r[p]=T[p].mean()
        out.append(r)
    return out
res=[]
for gen in ['llama','qwen']:
    C=pd.read_parquet(f'{W}/counts_{gen}.parquet')
    for lab,sub in [('all types except letter_frequency',C[C.typ!=LET]),('letter_frequency only',C[C.typ==LET])]:
        for r in summarize(sub,lab): r['model']=gen; res.append(r)
R=pd.DataFrame(res)
for p in ['H2','RCAP','H1','XH1']: R[p+'-B2']=R[p]-R.B2
pd.set_option('display.width',250)
print(R[['model','subset','outcome','cells','npos','REF_structure','B2','H2','RCAP','H1','H2-B2','RCAP-B2','H1-B2']].round(3).to_string())
R.to_csv(f'{W}/tables_overall.csv',index=False)
