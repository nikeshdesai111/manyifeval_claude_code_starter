"""Verifier-quirk cleanup (TRAIN only). For the four affected rule types, compare probe vs text baseline under
the ORIGINAL labels (violated = official verifier) and CLEANED labels (verifier quirks counted as passes):
  capital_word_frequency 'less than': fails only because 'I' counts as an all-caps word
  english_capital / english_lowercase: text is correctly all upper / lower case but langdetect says not English
  number_bullet_lists: exactly N '*' bullets, but extra '-' lines push the official count off
Heads: per-type ridge logistic (same as ../botched_execution refit, 14-value penalty grid chosen on an inner group
holdout); outer folds results/cv_s3/folds.json. Frozen labels are not modified; cleaned labels live only here."""
import numpy as np, pandas as pd, json, sys, warnings
sys.path.insert(0,'code'); warnings.filterwarnings('ignore')
import refit as R
from joblib import Parallel, delayed
GRID=[1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,0.1,1.0]  # passed explicitly (joblib workers re-import refit)
W='/home/user/fva'; U=R.U
TYPES=['capital_word_frequency','english_capital','english_lowercase','number_bullet_lists']
FS=['STRUCT','TEXT','HID','BOTH']
def one(typ,fs,o,fo,C,X,folds,GRID=GRID):
    m=(C.typ==typ).values; c=C[m]; x=X[fs][m]; g=c.group_id.values; pos=c[o].values.astype(float); neg=(c.n_all-c[o]).values.astype(float)
    te=np.isin(g,folds[fo]); tr=~te
    if te.sum()==0: return typ,fs,o,np.array([],int),np.array([]),np.nan
    inner=np.isin(g,folds[(fo+1)%5])&tr; itr=tr&~inner; best=None
    for Cv in GRID:
        if inner.sum()==0 or pos[itr].sum()<5 or pos[inner].sum()<1: break
        l=R.wnll(R.fit_pred(x[itr],pos[itr],neg[itr],x[inner],Cv),pos[inner],neg[inner])
        if best is None or l<best[0]: best=(l,Cv)
    Cv=best[1] if best else 0.01
    p=R.fit_pred(x[tr],pos[tr],neg[tr],x[te],Cv)
    return typ,fs,o,np.where(m)[0][te],p,Cv
if __name__=='__main__':
    gen=sys.argv[1]; folds=json.load(open(f'{U}/results/cv_s3/folds.json'))['folds']
    # hook the botched/feature builder: R.feats reads counts_<gen>.parquet
    C,X=R.feats(gen)
    C['n_all']=C[['pass','forgotten','attempted','near_miss','quirk','unclear']].sum(1)
    assert (C.n_all==20).all()
    C['v_orig']=C.n_all-C['pass']; C['v_clean']=C.v_orig-C.quirk
    # cross-check against the frozen soft labels
    L=pd.read_parquet(f'{U}/data/verification/{gen}/main/labels_prompt_rule.parquet',columns=['prompt_id','position','rule_id','v'])
    chk=C.merge(L,on=['prompt_id','position','rule_id']); assert (chk.v==chk.v_orig).all()
    jobs=[(t,fs,o,fo) for t in TYPES for fs in FS for o in ['v_orig','v_clean'] for fo in range(5)]
    out=Parallel(n_jobs=4)(delayed(one)(*j,C,X,folds) for j in jobs)
    keep=C.typ.isin(TYPES).values
    for fs in FS:
        for o in ['v_orig','v_clean']: C[f'{fs}_{o}']=np.nan
    cs=[]
    for t,fs,o,idx,p,Cv in out: C.iloc[idx,C.columns.get_loc(f'{fs}_{o}')]=p; cs.append((t,fs,o,Cv))
    D=C[keep].drop(columns=['i1','ip','ir'])
    assert D.filter(regex='_v_(orig|clean)$').notna().all().all()
    D.to_parquet(f'{W}/cleanup_{gen}.parquet'); pd.DataFrame(cs,columns=['typ','features','label','C']).to_csv(f'{W}/cleanup_C_{gen}.csv',index=False)
    print(gen,'done',D.groupby('typ')[['v_orig','v_clean','quirk']].sum().to_string(),flush=True)
