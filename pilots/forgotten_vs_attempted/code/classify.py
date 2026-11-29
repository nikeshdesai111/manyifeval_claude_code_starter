"""Bucket every S3-TRAIN violation as forgotten / attempted / near_miss / quirk / unclear, following the rules
in Failures_Missing.md, and check that recomputed pass/fail matches the official verifier label."""
import pandas as pd, numpy as np, json, sys
U='/mnt/user-data/uploads/Documents--manyifeval_claude_code_starter'; W='/home/user/fva'
def run(gen):
    T=pd.read_parquet(f'{W}/meas_text_{gen}.parquet'); R=pd.read_parquet(f'{W}/meas_rule_{gen}.parquet')
    VR=pd.read_parquet(f'{U}/data/verification/{gen}/main/verification_responses.parquet',columns=['response_id','diag_n_sentences','diag_langdetect'])
    T=T.merge(VR,on='response_id',how='left',validate='one_to_one')
    P=pd.read_parquet(f'{U}/data/manifest/prompts.parquet',columns=['prompt_id','group_id','task_key','k'])
    T=T.merge(P,on='prompt_id',validate='many_to_one')
    PR=pd.read_parquet(f'{U}/data/manifest/prompt_rules.parquet',columns=['prompt_id','position','rule_id','type_id','kwargs_json'])
    VL=pd.read_parquet(f'{U}/data/verification/{gen}/main/verification_long.parquet',columns=['response_id','prompt_id','rule_id','position','violated'])
    VL=VL[VL.prompt_id.isin(set(T.prompt_id))]
    # every response x pool-rule row: does the prompt contain the rule?
    rules_by_group=PR.merge(P[['prompt_id','group_id']],on='prompt_id').drop_duplicates(['group_id','rule_id'])[['group_id','rule_id','type_id','kwargs_json']]
    present=set(zip(PR.prompt_id,PR.rule_id))
    X=T.merge(rules_by_group,on='group_id')   # response x 6 pool rules
    X['present']=[(p,r) in present for p,r in zip(X.prompt_id,X.rule_id)]
    X=X.merge(R[['response_id','rule_id','q','q2']],on=['response_id','rule_id'],how='left')
    X['typ']=X.type_id.str.split(':').str[1]
    kw=X.kwargs_json.map(json.loads)
    X['N']=[d.get('num_paragraphs',d.get('num_bullets',d.get('num_placeholders',d.get('num_words',d.get('num_sentences',d.get('let_frequency',d.get('frequency',d.get('capital_frequency',np.nan)))))))) for d in kw]
    X['rel']=[d.get('relation',d.get('let_relation',d.get('capital_relation'))) for d in kw]
    # value v the checker compares
    v=np.full(len(X),np.nan); t=X.typ.values
    for ty,col in [('number_words','n_words'),('number_sentences','diag_n_sentences'),('no_comma','n_commas'),('number_placeholders','n_ph')]:
        m=t==ty; v[m]=X[col].values[m]
    for ty in ['letter_frequency','frequency','capital_word_frequency','existence']:
        m=t==ty; v[m]=X.q.values[m]
    m=t=='forbidden_words'; v[m]=X.q2.values[m]
    X['val']=v
    base=X[~X.present].groupby(['task_key','rule_id']).val.median().rename('base')
    X=X[X.present].merge(base,on=['task_key','rule_id'],how='left')
    X=X.merge(VL[['response_id','rule_id','position','violated']],on=['response_id','rule_id'],validate='one_to_one')
    # recompute pass/fail
    N=X.N.values; val=X.val.values; rel=X.rel.values
    lt=rel=='less than'
    ok=np.full(len(X),np.nan)
    cnt=np.isin(t:=X.typ.values,['number_words','number_sentences','letter_frequency','frequency','capital_word_frequency'])
    ok[cnt]=np.where(lt[cnt],val[cnt]<N[cnt],val[cnt]>=N[cnt])
    tot=X.star.values+X.dash.values
    for ty,cond in [('number_placeholders',val>=N),('number_bullet_lists',tot==N),('number_paragraphs',(X.npar.values==N)&~X.par_broken.values),
                    ('quotation',X.q_start.values&X.q_end.values),('title',X.has_title.values),('no_comma',val==0),
                    ('existence',val==X.q2.values),('forbidden_words',val==0),
                    ('english_capital',X.is_upper.values&(X.diag_langdetect.values=='en')),('english_lowercase',X.is_lower.values&(X.diag_langdetect.values=='en'))]:
        m=t==ty; ok[m]=cond[m]
    X['ok_re']=ok
    agree=X.groupby('typ').apply(lambda d:(d.ok_re==(1-d.violated)).mean())
    print(gen,'agreement with official label by type:\n',agree.round(4).to_string())
    # bucket violations
    tol=np.maximum(1,0.1*np.nan_to_num(N))
    B=np.array(['pass']*len(X),dtype=object); viol=X.violated.values==1
    def setb(mask,lab):
        mm=viol&mask&(B=='pass')|(viol&mask&(B=='TBD'))
        B[viol&mask&np.isin(B,['pass'])]=lab
    B[viol]='TBD'
    def put(mask,lab):
        sel=viol&mask&(B=='TBD'); B[sel]=lab
    base=X.base.values
    # format rules
    put((t=='title')&~X.has_ltlt.values,'forgotten'); put(t=='title','attempted')
    put((t=='number_paragraphs')&(N>1)&~X.has_divider.values,'forgotten'); put((t=='number_paragraphs')&X.par_broken.values,'attempted')
    put((t=='number_paragraphs')&(np.abs(X.npar.values-N)<=tol),'near_miss'); put(t=='number_paragraphs','attempted')
    put((t=='number_bullet_lists')&(X.star.values==N),'quirk'); put((t=='number_bullet_lists')&(tot==0)&(X.n_numbered.values==0)&(X.n_otherbul.values==0)&(X.n_inline.values==0),'forgotten')
    put((t=='number_bullet_lists')&(np.abs(tot-N)<=tol),'near_miss'); put(t=='number_bullet_lists','attempted')
    put((t=='number_placeholders')&(N-val<=tol),'near_miss'); put((t=='number_placeholders')&(val==0),'forgotten'); put(t=='number_placeholders','attempted')
    put((t=='quotation')&X.q_firstline.values&~X.q_end.values,'unclear'); put((t=='quotation')&~X.q_start.values&~X.q_end.values,'forgotten'); put(t=='quotation','attempted')
    for ty,isx,fr in [('english_capital',X.is_upper.values,X.frac_upper.values),('english_lowercase',X.is_lower.values,X.frac_lower.values)]:
        put((t==ty)&isx,'quirk'); put((t==ty)&(fr<0.5),'forgotten'); put((t==ty)&(fr>=0.95),'near_miss'); put(t==ty,'attempted')
    put((t=='existence')&(val==0),'forgotten'); put(t=='existence','near_miss')
    put((t=='no_comma')&(val<=2),'near_miss'); put((t=='no_comma')&(base>0)&(val>=0.8*base),'forgotten'); put(t=='no_comma','attempted')
    put((t=='forbidden_words')&(val==1),'near_miss'); put((t=='forbidden_words')&(base==0),'unclear'); put((t=='forbidden_words')&(val>=0.8*base),'forgotten'); put(t=='forbidden_words','attempted')
    # count rules
    nI=X.q2.values
    put((t=='capital_word_frequency')&lt&(val-np.nan_to_num(nI)<N),'quirk')
    miss=np.where(lt,val-N+1,N-val)
    put(cnt&(miss<=tol),'near_miss')
    put(cnt&np.where(lt,base<N,base>=N),'unclear')
    put((t=='number_words')&lt&X.hit_max.values,'unclear')
    put(cnt&np.where(lt,val>=0.8*base,val<=1.25*base),'forgotten'); put(cnt,'attempted')
    assert not (B=='TBD').any(), pd.Series(t[B=='TBD']).value_counts()
    X['bucket']=B
    X['model']=gen
    keep=['model','response_id','prompt_id','group_id','task_key','k','position','rule_id','typ','N','rel','val','base','violated','ok_re','bucket','hit_max']
    X[keep].to_parquet(f'{W}/buckets_{gen}.parquet')
    vv=X[X.violated==1]
    print((pd.crosstab(vv.typ,vv.bucket,normalize='index')*100).round(1).assign(n=vv.typ.value_counts()).to_string())
    print((vv.bucket.value_counts(normalize=True)*100).round(1).to_string(), len(vv))
if __name__=='__main__': run(sys.argv[1])
