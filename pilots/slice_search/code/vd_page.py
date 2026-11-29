# Violation-count distribution section for the page (imported by page.py)
import pandas as pd, numpy as np
VH=pd.read_csv('viol_hist.csv'); VS=pd.read_csv('viol_summary.csv')
GEN={'llama':'Llama-3.1-8B','qwen':'Qwen3-8B'}
def pc(x): return f'{x*100:.1f}%'
def vd_tiles():
    body=''
    for gen in ['llama','qwen']:
        for split in ['TRAIN','TEST']:
            for fam in ['all','format','other']:
                r=VS[(VS.gen==gen)&(VS.split==split)&(VS.name==fam)&(VS.level!='type')].iloc[0]
                lab={'all':'All rules','format':'Format rules','other':'Other rules'}[fam]
                body+=f'<tr><th scope="row">{GEN[gen]} · {split.lower()} · {lab}<span class="sub" style="display:block">{int(r.rows):,} prompt × rule pairs · mean violation rate {pc(r.mean_rate)}</span></th><td class="num">{pc(r.share_0)}</td><td class="num">{pc(r.share_20)}</td><td class="num">{pc(r.share_mixed)}</td><td class="num"><b>{pc(r.share_02_08)}</b></td><td class="num">{pc(r.share_035_065)}</td></tr>'
    return f'<div class="tw"><table class="m"><caption>Share of prompt × rule pairs by how many of the 20 completions broke the rule.</caption><thead><tr><th></th><th>Never (0/20)</th><th>Always (20/20)</th><th>Mixed (1–19)</th><th>0.2–0.8 (4–16)</th><th>0.35–0.65 (7–13)</th></tr></thead><tbody>{body}</tbody></table></div>'
def vd_hist(gen):
    W,Hh,PL,PB,PT=520,250,44,34,14
    h=VH[(VH.gen==gen)&(VH.violations.between(1,19))]
    mx=0.12 if gen=='llama' else 0.08
    bw=(W-PL-10)/19
    sx=lambda c:PL+(c-1)*bw; sy=lambda v:PT+(1-v/mx)*(Hh-PT-PB)
    o=[f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="Histogram of violations out of 20, {GEN[gen]}"><title>{GEN[gen]}: violations out of 20</title>']
    for t in np.linspace(0,mx,5)[1:]:
        o.append(f'<line x1="{PL}" x2="{W-10}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/><text x="{PL-5}" y="{sy(t)+3:.1f}" class="tick" text-anchor="end">{t*100:.0f}%</text>')
    o.append(f'<rect x="{sx(4):.1f}" y="{PT}" width="{sx(17)-sx(4):.1f}" height="{sy(0)-PT:.1f}" class="band"/>')
    o.append(f'<text x="{(sx(4)+sx(17))/2:.1f}" y="{PT+12}" class="tick" text-anchor="middle">0.2–0.8 band (4–16 of 20)</text>')
    for c in range(1,20):
        tr=h[(h.split=='TRAIN')&(h.violations==c)].share.iloc[0]; te=h[(h.split=='TEST')&(h.violations==c)].share.iloc[0]
        x=sx(c); half=(bw-4)/2
        for i,(v,cl,lab) in enumerate([(tr,'c2','training'),(te,'c3','test')]):
            xx=x+2+i*half; y=sy(v)
            o.append(f'<rect x="{xx:.1f}" y="{y:.1f}" width="{half-1:.1f}" height="{sy(0)-y:.1f}" rx="1.5" class="{cl}"><title>{c}/20 violated, {lab}: {v*100:.2f}% of pairs</title></rect>')
        if c in (1,4,7,10,13,16,19): o.append(f'<text x="{x+bw/2:.1f}" y="{Hh-PB+14}" class="tick" text-anchor="middle">{c}</text>')
    o.append(f'<text x="{(W+PL)/2}" y="{Hh-4}" class="ax" text-anchor="middle">Completions (of 20) that broke the rule</text></svg>')
    return f'<figure>{"".join(o)}<figcaption>{GEN[gen]}. Share of prompt × rule pairs at each count from 1 to 19.</figcaption></figure>'
def vd_types():
    body=''
    tr=VS[(VS.level=='type')&(VS.split=='TRAIN')]; te=VS[(VS.level=='type')&(VS.split=='TEST')]
    for gen in ['llama','qwen']:
        body+=f'<tr class="gaprow"><th scope="row" colspan="8">{GEN[gen]}</th></tr>'
        for r in tr[tr.gen==gen].sort_values('share_02_08',ascending=False).itertuples():
            e=te[(te.gen==gen)&(te.name==r.name)].iloc[0]
            fam=' <span class="pill mid">format</span>' if r.family=='format' else ''
            body+=f'<tr><th scope="row">{r.name.replace("_"," ")}{fam}</th><td class="num">{pc(r.mean_rate)}</td><td class="num">{pc(r.share_0)}</td><td class="num">{pc(r.share_20)}</td><td class="num"><b>{pc(r.share_02_08)}</b></td><td class="num">{pc(r.share_035_065)}</td><td class="num">{pc(e.share_0)}</td><td class="num"><b>{pc(e.share_02_08)}</b></td></tr>'
    return ('<div class="tw wide"><table class="full"><caption>By rule type, sorted by the share in the 0.2–0.8 band on training pools.</caption>'
            '<thead><tr><th rowspan="2">Rule type</th><th colspan="5">Training pools</th><th colspan="2">Test pools</th></tr>'
            '<tr><th>Mean rate</th><th>0/20</th><th>20/20</th><th>0.2–0.8</th><th>0.35–0.65</th><th>0/20</th><th>0.2–0.8</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')
def fill(page):
    return page.replace('{{VD_TILES}}',vd_tiles()).replace('{{VD_HIST}}',vd_hist('llama')+vd_hist('qwen')).replace('{{VD_TYPES}}',vd_types())
