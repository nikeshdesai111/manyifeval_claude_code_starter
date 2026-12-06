import sys, pandas as pd, warnings; warnings.simplefilter("ignore")
pd.set_option("display.width",250); pd.set_option("display.max_rows",400); pd.set_option("display.max_colwidth",70)
G=["llama","gemma2b","gemma9b"]
r=pd.read_csv(sys.argv[1]); QS=sys.argv[2:] or ["share_of_general_signal","missed_share|B2","missed_share|H2","adv_on_property_x1e3|orig","share_of_general_adv|orig","adv_on_property_x1e3|tbl"]
for tg in r.target.unique():
    x=r[r.target==tg]; x["v"]=x.est.round(3).astype(str)+" ["+x.lo.round(3).astype(str)+","+x.hi.round(3).astype(str)+"]"
    top=x[~x.quantity.str.contains(r"\|\|")]
    print("=====",tg); print(top.pivot(index="quantity",columns="generator",values="v")[G].to_string())
    c=x[x.quantity.str.contains(r"\|\|")].copy(); c[["desc","q"]]=c.quantity.str.split("||",n=1,expand=True,regex=False)
    o=pd.DataFrame({(q.replace("share_of_","sh_").replace("adv_on_property","advprop").replace("general","gen"),g):c[(c.q==q)&(c.generator==g)].set_index("desc").est.round(3) for q in QS for g in G})
    print(o.to_string())
