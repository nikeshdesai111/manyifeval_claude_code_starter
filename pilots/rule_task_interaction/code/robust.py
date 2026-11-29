# Items 3-5 with the saved tuned heads (TRAIN only): per-type effects, LOTO/LOGO, cleaned labels / no caps rules.
import numpy as np, pandas as pd, sys
from common import U, KEYS, train_labels
from xeval import Eval
PRED=['B2','H2','RCAP','H1','XH1','REF_structure']
sel=pd.read_csv('../tables/step1_type_selection.csv')
CAPS={'change_case:capital_word_frequency','change_case:english_capital'}
def load(gen):
    d=train_labels(gen)
    for p in PRED:
        x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=KEYS+['selected']).rename(columns={'selected':p})
        d=d.merge(x,on=KEYS,validate='one_to_one',how='left'); assert d[p].notna().all()
    c=pd.read_parquet(f'/mnt/project-files/pilots/label_cleanup/data/cleanup_{gen}.parquet',columns=KEYS+['v_orig','v_clean'])
    d=d.merge(c,on=KEYS,how='left',validate='one_to_one')
    m=d.v_orig.notna(); assert (d.v[m]==d.v_orig[m]).all()
    d['v_clean']=np.where(m,d.v_clean,d.v).astype(int); return d.drop(columns='v_orig')
out={k:[] for k in ['pertype','loto','logo','clean','pooled']}
for gen in ['llama','qwen']:
    d=load(gen); T=sorted(sel.type_id[(sel.model==gen)&sel.selected]); print(gen,'cleanup types changed:',sorted(d.type_id[d.v!=d.v_clean].unique()),flush=True)
    # (3) per type, every type
    for t in sorted(d.type_id.unique()):
        e=Eval(d[d.type_id==t],['B2','H2','RCAP'])
        if e.cnt.sum()<100: continue
        for c in ['H2','RCAP']: out['pertype'].append(dict(model=gen,type_id=t,selected=t in T,**e.gap('B2',c),nll_null=e.gnll['null'].sum()/e.cnt.sum(),
                                                       auc_B2=e.level('B2')['auc'],auc_cand=e.level(c)['auc']))
        print(gen,t,flush=True)
    # pooled over all types (exploratory power check)
    e=Eval(d,['B2','H2','RCAP']); 
    for c in ['H2','RCAP']: out['pooled'].append(dict(model=gen,set='all 15 types',**e.gap('B2',c)))
    # (4) LOTO and LOGO on the selected set
    ds=d[d.type_id.isin(T)]; e=Eval(ds,PRED)
    lg=e.gap_dropgroup('B2','H2'); lg['model']=gen; out['logo'].append(lg)
    for t in T:
        e2=Eval(ds[ds.type_id!=t],['B2','H2','RCAP'])
        for c in ['H2','RCAP']: out['loto'].append(dict(model=gen,dropped=t,**e2.gap('B2',c)))
    # (5) cleaned labels (same types), and without the two caps rules (original labels)
    dc=ds.assign(v=ds.v_clean); e3=Eval(dc,['B2','H2','RCAP'])
    for c in ['H2','RCAP']: out['clean'].append(dict(model=gen,variant='cleaned labels, same types',**e3.gap('B2',c)))
    e4=Eval(ds[~ds.type_id.isin(CAPS)],['B2','H2','RCAP'])
    for c in ['H2','RCAP']: out['clean'].append(dict(model=gen,variant='original labels, caps rules dropped',**e4.gap('B2',c)))
    e5=Eval(dc[~dc.type_id.isin(CAPS)],['B2','H2','RCAP'])
    for c in ['H2','RCAP']: out['clean'].append(dict(model=gen,variant='cleaned labels, caps rules dropped',**e5.gap('B2',c)))
    # Step-1 statistic on cleaned labels for the affected types
    t_=dc.groupby(['type_id','group_id','task_key'])[['v','n']].sum().reset_index(); t_['r']=t_.v/t_.n
    s=t_.groupby(['type_id','group_id']).r.std().groupby('type_id').apply(lambda x: np.sqrt((x**2).mean()))
    print(gen,'S on cleaned labels:',s.round(3).to_dict(),flush=True)
    # cross-model control with the tuned V2 heads (H1 = own states, XH1 = other model's states, same recipe)
    for b,c in [('B2','H1'),('B2','XH1'),('XH1','H1')]: out['pooled'].append(dict(model=gen,set='selected types (cross-model, tuned heads)',**e.gap(b,c)))
for k,v in out.items():
    pd.concat(v) .to_csv(f'../tables/robust_{k}.csv',index=False) if k=='logo' else pd.DataFrame(v).to_csv(f'../tables/robust_{k}.csv',index=False)
print('done')
