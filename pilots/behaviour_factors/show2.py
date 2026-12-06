import sys, pandas as pd, warnings; warnings.simplefilter("ignore")
pd.set_option("display.width",260); pd.set_option("display.max_rows",500); pd.set_option("display.max_colwidth",60)
G=["llama","gemma2b","gemma9b"]
r=pd.read_csv("tables/closure_train.csv"); pat=sys.argv[1]; ci=len(sys.argv)>2
r=r[r.quantity.str.contains(pat,regex=True)]
r["v"]=(r.est.round(2).astype(str)+" ["+r.lo.round(2).astype(str)+","+r.hi.round(2).astype(str)+"]") if ci else r.est.round(3)
for f in ["position","append","companion"]:
    print("=====",f); print(r[r.factor==f].pivot(index="quantity",columns="generator",values="v").reindex(columns=G).to_string())
