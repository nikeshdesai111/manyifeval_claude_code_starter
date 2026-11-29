import pandas as pd, numpy as np
c=pd.read_parquet('cells.parquet')
c['nonviol']=c.rows*20-c.viols
ok=(c.viols>=40)&(c.nonviol>=40)&(c.groups>=5)
c=c[ok]
for probe in ['H2','RCAP']:
  c['gap_'+probe]=c['auc_'+probe]-c.auc_B2
w=c.pivot_table(index=['gen','type','k','pos','rep'],columns='half',values=['gap_H2','gap_RCAP','auc_B2','auc_H2','auc_RCAP','viol','rows']).dropna()
for gen in ['llama','qwen']:
  for probe in ['H2','RCAP']:
    x=w.xs(gen,level='gen')
    r=[x.xs(rep,level='rep')[('gap_'+probe,'A')].corr(x.xs(rep,level='rep')[('gap_'+probe,'B')],method='spearman') for rep in range(20)]
    # discovery criterion
    crit=(x[('auc_B2','A')]<=0.6)&(x[('auc_'+probe,'A')]>=0.7)
    rep_ok=(x[('auc_B2','B')]<=0.6)&(x[('auc_'+probe,'B')]>=0.7)
    # top5 per rep on A, their B gap
    top=x.groupby(level='rep',group_keys=False).apply(lambda z:z.nlargest(5,('gap_'+probe,'A')))
    print(f'{gen} {probe}: cells/rep={len(x)/20:.0f} spearman(A,B)={np.mean(r):.2f} | crit hits/rep {crit.sum()/20:.1f}, replicate {(crit&rep_ok).sum()/20:.1f} | top5 gap A={top[("gap_"+probe,"A")].mean():.3f} B={top[("gap_"+probe,"B")].mean():.3f}, B>0 {np.mean(top[("gap_"+probe,"B")]>0):.2f}')
# stable cells: mean over reps of B gap when selected? simpler: full-data cell stats + frequency in top10 on A
c.to_parquet('cells_ok.parquet')
