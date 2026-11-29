import pandas as pd, numpy as np, sys
from xeval import Eval
from common import U, KEYS
gen=sys.argv[1]
C=pd.read_parquet(f'/home/user/refit_{gen}.parquet')
for p in ['B2','H2']:
    x=pd.read_parquet(f'{U}/results/v2_s3/predictions/{gen}/obj1/{p}.parquet',columns=KEYS+['selected']).rename(columns={'selected':'tuned_'+p})
    C=C.merge(x,on=KEYS,validate='one_to_one')
R=[c for c in C.columns if c.startswith('R_')]+['tuned_B2','tuned_H2']
e=Eval(C,R)
lev=pd.DataFrame([e.level(p) for p in R+['null']]); lev['model']=gen
pairs=[('R_TEXT','R_HID'),('R_TEXTX','R_HID'),('R_GBM','R_HID'),('R_STRUCT','R_TEXT'),('R_TEXT','R_TEXTX'),('R_TEXT','R_GBM'),
       ('R_TEXTX','R_TEXTX+HID'),('R_XHID','R_HID'),('R_TEXT','R_XHID'),('tuned_B2','R_TEXTX'),('tuned_B2','R_GBM'),('tuned_B2','tuned_H2'),('R_HID','tuned_H2'),('tuned_B2','R_HID'),('R_TEXTX','tuned_H2'),('R_GBM','tuned_H2')]
gp=pd.DataFrame([e.gap(a,b) for a,b in pairs]); gp['model']=gen
lev.to_csv(f'../tables/refit_levels_{gen}.csv',index=False); gp.to_csv(f'../tables/refit_gaps_{gen}.csv',index=False)
pd.set_option('display.width',250); print(lev.round(4).to_string(index=False)); print(gp.drop(columns=['dnll_p']).round(3).to_string(index=False))
