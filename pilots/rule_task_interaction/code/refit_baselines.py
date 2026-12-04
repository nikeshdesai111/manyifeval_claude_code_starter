"""Item (1) and (2): refit every head with ONE recipe (per rule type, 5-fold group CV = results/cv_s3/folds.json,
penalty / size chosen on an inner group holdout inside each training set), on the Step-1 rule types, TRAIN only.
Feature sets (all frozen; PCA is unsupervised, fitted on all TRAIN prompts):
  STRUCT = S1 structure + exact-rule BGE-M3 embedding (ER, PCA-32)
  TEXT   = STRUCT + BGE-M3 full-prompt embedding (EP, PCA-256)                       [B2-like]
  TEXTX  = TEXT + task embedding (TE, PCA-32) + TE(16) x ER(16) outer product (256)    [explicit task x rule interaction]
  GBM    = gradient-boosted trees on S1 + EP PCA-64 + TE PCA-32 + ER PCA-16             [nonlinear, learns interactions]
  HID    = STRUCT + the generator's own hidden state (Llama layer 12 / Qwen layer 18, PCA-256)
  XHID   = STRUCT + the OTHER model's hidden state on the identical prompt (PCA-256)    [cross-model control]
  TEXTX+HID = TEXTX + own hidden state (does the state add to the strongest linear text model?)
TE(task) = mean EP over all TRAIN prompts of that task (same 246 configurations for every task of a group, so the
rule mix is identical within a group and the difference between a group's tasks is the task text)."""
import numpy as np, pandas as pd, json, sys, warnings, time
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from common import U, KEYS, train_labels
warnings.filterwarnings('ignore')
F=U+'/data/probing_features_v2/split_s3'; CACHE=U+'/pilots/forgotten_vs_attempted/_cache'
HFILE={'llama':'llama_H12_f16','qwen':'qwen_H18_f16'}; OTHER={'llama':'qwen','qwen':'llama'}
GRID=[1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,0.1,1.0]; GBM_GRID=[50,150,400]
def pca(X,k): return PCA(k,random_state=0).fit_transform(X).astype(np.float32)
def feats(gen):
    sel=pd.read_csv('../tables/step1_type_selection.csv'); T=set(sel.type_id[(sel.model==gen)&sel.selected])
    C=train_labels(gen); C=C[C.type_id.isin(T)].reset_index(drop=True)
    s1=np.load(f'{F}/{gen}/S1_train.npy'); k1=pd.read_parquet(f'{F}/{gen}/S1_train_keys.parquet'); k1['i1']=np.arange(len(k1))
    C=C.merge(k1,on=KEYS,validate='one_to_one')
    kp=pd.read_parquet(f'{F}/shared/EP_train_keys.parquet'); kp['ip']=np.arange(len(kp)); C=C.merge(kp,on='prompt_id')
    kr=pd.read_parquet(f'{F}/shared/ER_rules_train_keys.parquet'); kr['ir']=np.arange(len(kr)); C=C.merge(kr[['rule_id','ir']],on='rule_id')
    EP=np.load(f'{F}/shared/EP_train.npy')
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','task_key']).set_index('prompt_id').task_key
    tk=P.loc[kp.prompt_id].values; ut,ti=np.unique(tk,return_inverse=True)
    TEt=np.stack([EP[ti==j].mean(0) for j in range(len(ut))]); te=PCA(32,random_state=0).fit(TEt).transform(TEt)[ti].astype(np.float32)
    ep256=pca(EP,256); ep64=ep256[:,:64]; del EP
    ER=np.load(f'{F}/shared/ER_rules_train.npy'); er32=pca(ER,32)
    H=np.load(f'{CACHE}/{HFILE[gen]}.npy').astype(np.float32); h=pca(H,256); del H
    XH=np.load(f'{CACHE}/{HFILE[OTHER[gen]]}.npy').astype(np.float32); xh=pca(XH,256); del XH
    S=s1[C.i1.values]; R=er32[C.ir.values]; Tm=te[C.ip.values]
    zs=lambda a:(a-a.mean(0))/(a.std(0)+1e-6)
    inter=(zs(Tm[:,:16])[:,:,None]*zs(R[:,:16])[:,None,:]).reshape(len(C),-1)
    base=np.hstack([S,R]); text=np.hstack([base,ep256[C.ip.values]]); textx=np.hstack([text,Tm,inter])
    X={'STRUCT':base,'TEXT':text,'TEXTX':textx,'GBM':np.hstack([S,ep64[C.ip.values],Tm,R[:,:16]]),
       'HID':np.hstack([base,h[C.ip.values]]),'XHID':np.hstack([base,xh[C.ip.values]]),'TEXTX+HID':np.hstack([textx,h[C.ip.values]])}
    return C,{k:v.astype(np.float32) for k,v in X.items()}
def fit_pred(fs,Xtr,pos,neg,Xte,hp):
    Xd=np.vstack([Xtr,Xtr]); y=np.r_[np.ones(len(Xtr)),np.zeros(len(Xtr))]; w=np.r_[pos,neg]; m=w>0
    if fs=='GBM':
        g=HistGradientBoostingClassifier(learning_rate=0.05,max_iter=hp,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1.0,early_stopping=False,random_state=0)
        return g.fit(Xd[m],y[m],sample_weight=w[m]).predict_proba(Xte)[:,1]
    sc=StandardScaler().fit(Xtr)
    lr=LogisticRegression(C=hp,max_iter=500).fit(sc.transform(Xd[m]),y[m],sample_weight=w[m])
    return lr.predict_proba(sc.transform(Xte))[:,1]
def wnll(p,pos,neg): p=np.clip(p,1e-6,1-1e-6); return -(pos*np.log(p)+neg*np.log(1-p)).sum()/max((pos+neg).sum(),1)
def one(typ,fs,fo,C,X,folds):
    m=(C.type_id==typ).values; c=C[m]; x=X[fs][m]; g=c.group_id.values; pos=c.v.values.astype(float); neg=(c.n-c.v).values.astype(float)
    te=np.isin(g,folds[fo]); tr=~te
    if te.sum()==0: return typ,fs,np.array([],int),np.array([]),np.nan
    inner=np.isin(g,folds[(fo+1)%5])&tr; itr=tr&~inner; best=None
    for hp in (GBM_GRID if fs=='GBM' else GRID):
        if inner.sum()==0 or pos[itr].sum()<5 or pos[inner].sum()<1: break
        l=wnll(fit_pred(fs,x[itr],pos[itr],neg[itr],x[inner],hp),pos[inner],neg[inner])
        if best is None or l<best[0]: best=(l,hp)
    hp=best[1] if best else (150 if fs=='GBM' else 1e-3)
    return typ,fs,np.where(m)[0][te],fit_pred(fs,x[tr],pos[tr],neg[tr],x[te],hp),hp
if __name__=='__main__':
    gen=sys.argv[1]; t0=time.time()
    folds=json.load(open(f'{U}/results/cv_s3/folds.json'))['folds']
    C,X=feats(gen); print(gen,'features',{k:v.shape for k,v in X.items()},round(time.time()-t0),flush=True)
    FS=list(X); jobs=[(t,fs,fo) for t in sorted(C.type_id.unique()) for fs in FS for fo in range(5)]
    out=Parallel(n_jobs=4,verbose=5)(delayed(one)(t,fs,fo,C,X,folds) for t,fs,fo in jobs)
    for fs in FS: C['R_'+fs]=np.nan
    hps=[]
    for t,fs,idx,p,hp in out: C.iloc[idx,C.columns.get_loc('R_'+fs)]=p; hps.append((t,fs,hp))
    assert C[['R_'+f for f in FS]].notna().all().all()
    C.drop(columns=['i1','ip','ir']).to_parquet(f'/home/user/refit_{gen}.parquet')
    pd.DataFrame(hps,columns=['type_id','features','hp']).to_csv(f'../tables/refit_hp_{gen}.csv',index=False)
    print(gen,'done',round(time.time()-t0),flush=True)
