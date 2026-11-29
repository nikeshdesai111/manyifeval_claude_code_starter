"""Per response: lower-cased count of each letter a-z (the official letter_frequency checker counts lowercase chars)."""
import pandas as pd, numpy as np, glob, sys
from concurrent.futures import ProcessPoolExecutor
U='/mnt/user-data/uploads/manyifeval_claude_code_starter'
L=[chr(i) for i in range(97,123)]
def work(f):
    g=pd.read_parquet(f,columns=['response_id','prompt_id','response_text'])
    M=np.zeros((len(g),26),np.int32)
    for i,t in enumerate(g.response_text.values):
        b=np.frombuffer(t.lower().encode('ascii','ignore'),np.uint8)
        b=b[(b>=97)&(b<=122)]-97; M[i]=np.bincount(b,minlength=26)
    d=pd.DataFrame(M,columns=L); d.insert(0,'prompt_id',g.prompt_id.values); d.insert(0,'response_id',g.response_id.values); d['src']=f.split('/')[-2]
    return d
if __name__=='__main__':
    for gen in ['llama','qwen']:
        fs=sorted(glob.glob(f'{U}/data/generations/{gen}/main/*.parquet'))+sorted(glob.glob(f'{U}/data/generations/{gen}/expansion_s3_20261123/*.parquet'))
        with ProcessPoolExecutor(8) as ex: D=pd.concat(list(ex.map(work,fs)),ignore_index=True)
        print(gen,len(D),D.src.value_counts().to_dict(),D.prompt_id.nunique(),flush=True)
        D.to_parquet(f'/home/user/lfc/work/letters_{gen}.parquet')
