# Descriptive: distribution of violations out of 20 completions per prompt x rule, each model, TRAIN and TEST.
import pandas as pd, numpy as np
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'
cat=pd.read_parquet(f'{U}/data/manifest/prompt_rules.parquet',columns=['type_id','category']).drop_duplicates().set_index('type_id').category
H=[];S=[]
for gen in ['llama','qwen']:
    for split,f in [('TRAIN',f'd_{gen}.parquet'),('TEST',f'test_{gen}.parquet')]:
        d=pd.read_parquet(f,columns=['type_id','v','n']); assert (d.n==20).all()
        d['family']=np.where(d.type_id.map(cat).isin(['formatting','beginning_ending']),'format','other')
        d['type']=d.type_id.str.split(':').str[-1]
        h=d.v.value_counts().reindex(range(21),fill_value=0)
        for c,x in h.items(): H.append(dict(gen=gen,split=split,violations=c,count=int(x),share=x/len(d)))
        def summ(g,level,name):
            r=g.v/20
            return dict(gen=gen,split=split,level=level,name=name,rows=len(g),mean_rate=r.mean(),
                share_0=(g.v==0).mean(),share_20=(g.v==20).mean(),share_mixed=((g.v>0)&(g.v<20)).mean(),
                share_02_08=((r>=0.2)&(r<=0.8)).mean(),share_035_065=((r>=0.35)&(r<=0.65)).mean(),
                bern_var=(r*(1-r)).mean()/0.25)
        S.append(summ(d,'all','all'))
        for k,g in d.groupby('family'): S.append(summ(g,'family',k))
        for k,g in d.groupby('type'): S.append(summ(g,'type',k)|{'family':g.family.iloc[0]})
pd.DataFrame(H).to_csv('viol_hist.csv',index=False); s=pd.DataFrame(S); s.to_csv('viol_summary.csv',index=False)
pd.set_option('display.width',250)
print(s[s.level!='type'].round(3).to_string())
print(s[(s.level=='type')&(s.split=='TRAIN')].sort_values(['gen','share_02_08'],ascending=[True,False]).round(3)[['gen','name','family','mean_rate','share_0','share_20','share_02_08','share_035_065']].to_string())
