"""Targeted heads: predict 'forgotten' (vs pass) and 'attempted' (vs pass) directly, per rule type, ridge logistic.
Feature sets (all frozen, S3 TRAIN only):
  TEXT = structure (S1) + BGE-M3 prompt embedding (EP, PCA-256) + BGE-M3 exact-rule embedding (ER, PCA-32)   [~ V2 B2 recipe]
  HID  = structure (S1) + generator hidden state (Llama row 12 / Qwen row 18, the V2-selected rows; PCA-256) + ER PCA-32
PCA is fitted on all 36,900 TRAIN prompts without labels. Outer folds = results/cv_s3/folds.json (5 x 10 groups);
the penalty is chosen inside each outer training set on a 1-fold group holdout (grid C in {0.01, 0.1, 1}).
Each row (prompt x rule) contributes O positive and pass negative responses as sample weights."""
import numpy as np, pandas as pd, json, sys, warnings
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'; W='/home/user/fva'; F=U+'/data/probing_features_v2/split_s3'
LAYER={'llama':'llama_H12_f16','qwen':'qwen_H18_f16'}
def feats(gen):
    C=pd.read_parquet(f'{W}/counts_{gen}.parquet'); C['botched']=C.attempted+C.near_miss
    s1=np.load(f'{F}/{gen}/S1_train.npy'); k1=pd.read_parquet(f'{F}/{gen}/S1_train_keys.parquet'); k1['i1']=np.arange(len(k1))
    C=C.merge(k1,on=['prompt_id','position','rule_id'],validate='one_to_one')
    kp=pd.read_parquet(f'{F}/shared/EP_train_keys.parquet'); kp['ip']=np.arange(len(kp)); C=C.merge(kp,on='prompt_id')
    kr=pd.read_parquet(f'{F}/shared/ER_rules_train_keys.parquet'); kr['ir']=np.arange(len(kr)); C=C.merge(kr[['rule_id','ir']],on='rule_id')
    ep=PCA(256,random_state=0).fit_transform(np.load(f'{F}/shared/EP_train.npy'))
    H=np.load(f'{U}/pilots/forgotten_vs_attempted/_cache/{LAYER[gen]}.npy').astype(np.float32)
    hp=PCA(256,random_state=0).fit_transform(H); del H
    er=PCA(32,random_state=0).fit_transform(np.load(f'{F}/shared/ER_rules_train.npy'))
    S=s1[C.i1.values]; R=er[C.ir.values]
    X={k:v.astype(np.float32) for k,v in {"TEXT":np.hstack([S,ep[C.ip.values],R]),"HID":np.hstack([S,hp[C.ip.values],R]),"STRUCT":np.hstack([S,R]),"BOTH":np.hstack([S,ep[C.ip.values],hp[C.ip.values],R])}.items()}
    return C,X
def fit_pred(Xtr,ytr_pos,ytr_neg,Xte,Cval):
    sc=StandardScaler().fit(Xtr); A=sc.transform(Xtr)
    Xd=np.vstack([A,A]); y=np.r_[np.ones(len(A)),np.zeros(len(A))]; w=np.r_[ytr_pos,ytr_neg]; m=w>0
    lr=LogisticRegression(C=Cval,max_iter=500).fit(Xd[m],y[m],sample_weight=w[m])
    return lr.predict_proba(sc.transform(Xte))[:,1]
def wnll(p,pos,neg):
    p=np.clip(p,1e-6,1-1e-6); return -(pos*np.log(p)+neg*np.log(1-p)).sum()/max((pos+neg).sum(),1)
GRID=[1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,0.1,1.0] if 'botched' in sys.argv else [0.01,0.1,1.0]
def one(typ,fs,o,fo,C,X,folds):
    m=(C.typ==typ).values; c=C[m]; x=X[fs][m]; g=c.group_id.values; pos=c[o].values.astype(float); neg=c['pass'].values.astype(float)
    te=np.isin(g,folds[fo]); tr=~te
    if te.sum()==0: return typ,fs,o,np.array([],int),np.array([]),np.nan
    # inner holdout: next fold's groups (within the training part)
    inner=np.isin(g,folds[(fo+1)%5])&tr; itr=tr&~inner
    best=None
    for Cv in GRID:
        if inner.sum()==0 or pos[itr].sum()<5 or pos[inner].sum()<1: break
        l=wnll(fit_pred(x[itr],pos[itr],neg[itr],x[inner],Cv),pos[inner],neg[inner])
        if best is None or l<best[0]: best=(l,Cv)
    Cv=best[1] if best else 0.01
    p=fit_pred(x[tr],pos[tr],neg[tr],x[te],Cv) if pos[tr].sum()>=5 else np.full(te.sum(),pos[tr].sum()/max(pos[tr].sum()+neg[tr].sum(),1))
    return typ,fs,o,np.where(m)[0][te],p,Cv
if __name__=='__main__':
    gen=sys.argv[1]
    TAG=sys.argv[2] if len(sys.argv)>2 else 'refit'
    FS=['TEXT','HID','STRUCT'] if TAG=='refit' else ['STRUCT','TEXT','HID','BOTH']
    OUT=['forgotten','attempted'] if TAG=='refit' else ['botched']
    folds=json.load(open(f'{U}/results/cv_s3/folds.json'))['folds']
    C,X=feats(gen); print(gen,'features',{k:v.shape for k,v in X.items()},flush=True)
    jobs=[(t,fs,o,fo) for t in sorted(C.typ.unique()) for fs in FS for o in OUT for fo in range(5)]
    out=Parallel(n_jobs=4,verbose=0)(delayed(one)(t,fs,o,fo,C,X,folds) for t,fs,o,fo in jobs)
    for fs in FS:
        for o in OUT: C[f'{fs}_{o[0]}']=np.nan
    cs=[]
    for t,fs,o,idx,p,Cv in out: C.iloc[idx,C.columns.get_loc(f'{fs}_{o[0]}')]=p; cs.append((t,fs,o,Cv))
    assert C[[f'{fs}_{o[0]}' for fs in FS for o in OUT]].notna().all().all()
    C.drop(columns=['i1','ip','ir']).to_parquet(f'{W}/{TAG}_{gen}.parquet')
    pd.DataFrame(cs,columns=['typ','features','outcome','C']).to_csv(f'{W}/{TAG}_C_{gen}.csv',index=False)
    print(gen,'done',flush=True)
