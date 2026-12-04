import pandas as pd, numpy as np, json, html
T=pd.read_csv('train_by_type.csv'); X=pd.read_csv('test_bullets.csv'); R=json.load(open('rel.json'))
NAME={'REF_structure':'Structure only','B2':'Text baseline (B2)','H2':'Hidden-state probe (H2)','RCAP':'Attention probe (A2)'}
GEN={'llama':'Llama-3.1-8B','qwen':'Qwen3-8B'}
def f(x,d=3): return '—' if pd.isna(x) else f'{x:.{d}f}'
def sg(x,d=3): return '—' if pd.isna(x) else (f'+{x:.{d}f}' if x>=0 else f'−{abs(x):.{d}f}')
def pv(p): return '—' if pd.isna(p) else ('<0.001' if p<0.001 else f'{p:.3f}')
def gapcell(r,m,d=3):
    lo,hi,p=r[m+'_lo'],r[m+'_hi'],r[m+'_p']
    cls='pos' if lo>0 else ('neg' if hi<0 else 'ns')
    return f'<td class="{cls}"><span class="g">{sg(r[m],d)}</span><span class="ci">[{sg(lo,d)}, {sg(hi,d)}]</span><span class="p">p {pv(p)}</span></td>'
def metric_table(df,caption):
    rows=''.join(f'<tr><th scope="row">{NAME[r.predictor]}</th><td>{f(r.nll)}</td><td>{f(r.auroc)}</td><td>{f(r.brier)}</td><td>{f(r.ece)}</td></tr>' for r in df[df.kind=="metric"].itertuples())
    g=df[df.kind=='gap']
    grows=''.join(f'<tr class="gaprow"><th scope="row">{ "Hidden-state probe" if r.predictor.endswith("H2") else "Attention probe"} − baseline</th>{gapcell(r._asdict() if False else g.loc[i],"nll",4)}{gapcell(g.loc[i],"auroc")}{gapcell(g.loc[i],"brier",4)}{gapcell(g.loc[i],"ece",4)}</tr>' for i,r in zip(g.index,g.itertuples()))
    return f'<div class="tw"><table class="m"><caption>{caption}</caption><thead><tr><th></th><th>NLL ↓</th><th>AUROC ↑</th><th>Brier ↓</th><th>ECE ↓</th></tr></thead><tbody>{rows}{grows}</tbody></table></div>'
def rel_svg(key,mx,title):
    W,H,P=300,260,36; s=lambda v:(v/mx)
    def xy(a,b): return P+s(a)*(W-P-10), H-P-s(b)*(H-P-10)
    out=[f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}"><title>{title}</title>']
    for t in np.linspace(0,mx,5):
        x,_=xy(t,0); _,y=xy(0,t)
        out.append(f'<line x1="{x:.1f}" y1="{P-26}" x2="{x:.1f}" y2="{H-P}" class="grid"/><line x1="{P}" y1="{y:.1f}" x2="{W-10}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{H-P+14}" class="tick" text-anchor="middle">{t:.2f}</text><text x="{P-5}" y="{y+3:.1f}" class="tick" text-anchor="end">{t:.2f}</text>')
    x0,y0=xy(0,0); x1,y1=xy(mx,mx); out.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" class="diag"/>')
    for p,c in [('REF_structure','c0'),('B2','c1'),('H2','c2'),('RCAP','c3')]:
        pts=[xy(min(a,mx),min(b,mx)) for a,b in R[key][p]]
        out.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in pts)}" class="ln {c}"/>')
        out+= [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" class="pt {c}"/>' for x,y in pts]
    out.append(f'<text x="{(W+P)/2}" y="{H-4}" class="ax" text-anchor="middle">Predicted violation rate</text><text x="10" y="{(H-P)/2}" class="ax" text-anchor="middle" transform="rotate(-90 10 {(H-P)/2})">Observed rate</text></svg>')
    return ''.join(out)
def full_table(gen):
    g=T[(T.gen==gen)&(T.kind=='gap')]
    m=T[(T.gen==gen)&(T.kind=='metric')]
    body=''
    for t in g.sort_values('viol_rate',ascending=False).type.unique():
        a=g[(g.type==t)&(g.predictor=='B2->H2')].iloc[0]; b=g[(g.type==t)&(g.predictor=='B2->RCAP')].iloc[0]
        mm=m[m.type==t].set_index('predictor')
        hl=' class="hl"' if (gen,t) in [('qwen','quotation'),('llama','number_bullet_lists')] else ''
        body+=f'<tr{hl}><th scope="row">{t.replace("_"," ")}<span class="sub">{a.viol_rate*100:.1f}% violated</span></th><td class="num">{f(mm.loc["B2","auroc"])}</td><td class="num">{f(mm.loc["H2","auroc"])}</td><td class="num">{f(mm.loc["RCAP","auroc"])}</td>'
        for r in (a,b):
            body+=gapcell(r,'nll',4)+gapcell(r,'auroc')+gapcell(r,'brier',4)+gapcell(r,'ece',4)
        body+='</tr>'
    return f'''<div class="tw wide"><table class="full"><caption>{GEN[gen]}: every rule type, training folds (out-of-fold). Gaps are probe minus baseline; positive favours the probe.</caption>
<thead><tr><th rowspan="2">Rule type</th><th colspan="3">AUROC</th><th colspan="4">Hidden-state probe vs baseline</th><th colspan="4">Attention probe vs baseline</th></tr>
<tr><th>B2</th><th>H2</th><th>A2</th><th>ΔNLL</th><th>ΔAUROC</th><th>ΔBrier</th><th>ΔECE</th><th>ΔNLL</th><th>ΔAUROC</th><th>ΔBrier</th><th>ΔECE</th></tr></thead><tbody>{body}</tbody></table></div>'''
q=T[(T.gen=='qwen')&(T.type=='quotation')]; lb=T[(T.gen=='llama')&(T.type=='number_bullet_lists')]
xl=X[X.gen=='llama']; xq=X[X.gen=='qwen']
qb=T[(T.gen=='qwen')&(T.type=='number_bullet_lists')]
tmpl=open('page_template.html').read()
page=tmpl.replace('{{Q_TRAIN}}',metric_table(q,'Qwen3-8B, “wrap the whole response in double quotes”, training folds (22 pools, 5.0% of outcomes violated)'))\
 .replace('{{L_TRAIN}}',metric_table(lb,'Llama-3.1-8B, “exactly N bullet points”, training folds (25 pools, 28.2% violated)'))\
 .replace('{{L_TEST}}',metric_table(xl,'Llama-3.1-8B, “exactly N bullet points”, held-out TEST set (11 pools, 24.9% violated)'))\
 .replace('{{Q_BUL_TEST}}',metric_table(xq,'Qwen3-8B, “exactly N bullet points”, held-out TEST set (11 pools, 14.3% violated)'))\
 .replace('{{Q_BUL_TRAIN}}',metric_table(qb,'Qwen3-8B, “exactly N bullet points”, training folds (25 pools, 15.2% violated)'))\
 .replace('{{REL_Q}}',rel_svg('qwen_quotation',0.35,'Reliability, Qwen quotes'))\
 .replace('{{REL_L}}',rel_svg('llama_number_bullet_lists',0.8,'Reliability, Llama bullets'))\
 .replace('{{FULL_L}}',full_table('llama')).replace('{{FULL_Q}}',full_table('qwen'))\
 .replace('{{L_TEST_P}}',pv(xl[xl.predictor=='B2->H2'].auroc_perm_p.iloc[0]))

F=pd.read_csv('test_family.csv'); C=pd.read_csv('test_by_type_corrected.csv')
def pcell(x):
    cls='pos' if x<0.05 else 'ns'
    return f'<td class="num {cls}">{pv(x)}</td>'
def fam_table(gen):
    f=F[(F.gen==gen)&(F.version=='primary')]
    body=''
    for fam,lab in [('format','Format rules'),('other','Other rules')]:
        m=f[(f.family==fam)&(f.kind=='metric')].set_index('predictor'); r0=m.iloc[0]
        for cand,cl in [('H2','Hidden-state probe'),('RCAP','Attention probe')]:
            g=f[(f.family==fam)&(f.kind=='gap')&(f.predictor=='B2->'+cand)].iloc[0]
            body+=f'<tr><th scope="row">{lab} · {cl} − baseline<span class="sub" style="display:block">{int(r0.types)} rule types, {r0.viol_rate*100:.1f}% violated · AUROC {f_(m.loc["B2","auroc"])} → {f_(m.loc[cand,"auroc"])}</span></th>{gapcell(g,"nll",4)}{gapcell(g,"auroc")}{gapcell(g,"brier",4)}{gapcell(g,"ece",4)}</tr>'
    for cand,cl in [('H2','Hidden-state'),('RCAP','Attention')]:
        d=f[(f.kind=='diff')&(f.predictor=='B2->'+cand)].iloc[0]
        body+=f'<tr class="gaprow"><th scope="row">{cl}: format gain minus other gain</th><td class="ns">—</td>{gapcell(d,"auroc")}<td class="ns">—</td><td class="ns">—</td></tr>'
    return f'<div class="tw"><table class="m"><caption>{GEN[gen]}, held-out test set (22 pools). Positive favours the probe.</caption><thead><tr><th></th><th>ΔNLL</th><th>ΔAUROC</th><th>ΔBrier</th><th>ΔECE</th></tr></thead><tbody>{body}</tbody></table></div>'
def f_(x): return f(x)
def status(h,trlo):
    tr=trlo>0; te=h.auroc_holm<0.05; bh=h.auroc_bh<0.05
    if tr and te: return '<span class="pill ok">Replicated</span>'
    if tr and bh: return '<span class="pill ok">Replicated (BH)</span>'
    if tr: return '<span class="pill no">Not replicated</span>'
    if te: return '<span class="pill mid">New on test</span>'
    if bh: return '<span class="pill mid">New on test (BH)</span>'
    return ''
def test_table(gen):
    g=C[C.gen==gen]; body=''
    for t in g.sort_values('viol_rate',ascending=False).type.unique():
        h=g[(g.type==t)&(g.predictor=='B2->H2')].iloc[0]; a=g[(g.type==t)&(g.predictor=='B2->RCAP')].iloc[0]
        trk=' ✓' if h.train_auroc_lo>0 else ''
        body+=f'<tr><th scope="row">{t.replace("_"," ")}<span class="sub">{h.viol_rate*100:.1f}% violated · {int(h.pools)} pools</span>{status(h,h.train_auroc_lo)}</th><td class="num">{sg(h.train_auroc)}{trk}</td>'
        body+=gapcell(h,'nll',4)+pcell(h.nll_holm)+gapcell(h,'auroc')+pcell(h.auroc_holm)+pcell(h.auroc_bh)+gapcell(h,'brier',4)+gapcell(h,'ece',4)+gapcell(a,'auroc')+pcell(a.auroc_holm)+'</tr>'
    return f'''<div class="tw wide"><table class="full"><caption>{GEN[gen]}: every rule type, held-out test set. Gaps are probe minus baseline; positive favours the probe. Green p columns are below 0.05 after correction.</caption>
<thead><tr><th rowspan="2">Rule type</th><th rowspan="2">Training ΔAUROC</th><th colspan="7">Hidden-state probe vs baseline, test</th><th colspan="2">Attention probe, test</th></tr>
<tr><th>ΔNLL</th><th>Holm</th><th>ΔAUROC</th><th>Holm</th><th>BH</th><th>ΔBrier</th><th>ΔECE</th><th>ΔAUROC</th><th>Holm</th></tr></thead><tbody>{body}</tbody></table></div>'''
import vd_page; page=vd_page.fill(page)
TXT=__import__('json').load(open('page_text.json'))
page=page.replace('{{FAM_L}}',fam_table('llama')).replace('{{FAM_Q}}',fam_table('qwen')).replace('{{TEST_L}}',test_table('llama')).replace('{{TEST_Q}}',test_table('qwen'))
for k,v in TXT.items(): page=page.replace('{{'+k+'}}',v)
assert '{{' not in page
open('/mnt/project-files/pilots/slice_search/probe_vs_baseline_by_rule.html','w').write(page); print('ok',len(page))
