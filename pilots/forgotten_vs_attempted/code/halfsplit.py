"""Selection-honest check. 20 random halvings of the 50 TRAIN groups. On half A, for each outcome, pick the rule type with the
largest probe-minus-B2 gap (cell-averaged AUROC over k x position, mean over the two models, requiring >=10 cases per cell);
then score that type on half B for each model. Also record the B2 AUROC on B (does the baseline 'fail' there?)."""
import pandas as pd, numpy as np, sys
sys.path.insert(0,'code'); from analyze import wauc
W='/home/user/fva'
D={g:pd.read_parquet(f'{W}/counts_{g}.parquet') for g in ['llama','qwen']}
def typestats(C,o,probe):
    out={}
    for t,ct in C.groupby('typ'):
        g=[];b=[]
        for _,c in ct.groupby(['k','position']):
            pos=c[o].values.astype(float); neg=c['pass'].values.astype(float)
            if pos.sum()<10 or neg.sum()<10: continue
            g.append(wauc(c[probe].values,pos,neg)-wauc(c.B2.values,pos,neg)); b.append(wauc(c.B2.values,pos,neg))
        if g: out[t]=(np.mean(g),np.mean(b),len(g))
    return out
groups=np.array(sorted(D['llama'].group_id.unique())); rng=np.random.default_rng(7); rows=[]
for rep in range(20):
    A=set(rng.permutation(groups)[:25])
    for o in ['forgotten','attempted']:
        for probe in ['H2','RCAP']:
            sa={g:typestats(D[g][D[g].group_id.isin(A)],o,probe) for g in D}
            common=set(sa['llama'])&set(sa['qwen'])
            best=max(common,key=lambda t:np.mean([sa[g][t][0] for g in D]))
            for g in D:
                sb=typestats(D[g][(~D[g].group_id.isin(A))&(D[g].typ==best)],o,probe)
                if best in sb: rows.append(dict(rep=rep,outcome=o,probe=probe,model=g,chosen=best,gap_A=sa[g][best][0],gap_B=sb[best][0],B2_auc_B=sb[best][1],cells_B=sb[best][2]))
R=pd.DataFrame(rows); R.to_csv(f'{W}/tables_halfsplit.csv',index=False)
pd.set_option('display.width',250)
print(R.groupby(['outcome','probe','chosen','model']).agg(times=('rep','size'),gap_A=('gap_A','mean'),gap_B=('gap_B','mean'),B_pos=('gap_B',lambda x:(x>0).mean()),B2_auc_B=('B2_auc_B','mean')).round(3).to_string())
print(R.groupby(['outcome','probe','model']).agg(gap_A=('gap_A','mean'),gap_B=('gap_B','mean'),B_pos=('gap_B',lambda x:(x>0).mean())).round(3).to_string())
