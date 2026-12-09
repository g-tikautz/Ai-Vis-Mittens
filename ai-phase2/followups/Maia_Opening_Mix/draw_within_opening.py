from pathlib import Path
from html import escape
import json
p=Path(__file__).resolve().parent;o=p/'within_opening'
d=json.loads((o/'line_gap_summary.json').read_text())
ink='#202725'; muted='#4a5754'; rule='#d7dcd5'; paper='#f3f5ef'; blue='#135d79'; warm='#9a482c'; soft='#edf1ee'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img" aria-labelledby="title"><title id="title">The first-reply knight preference survives reweighting openings</title>']
def r(x,y,w,h,fill,rad=0,stroke=None):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{fill}"'+(f' stroke="{stroke}"' if stroke else '')+'/>')
def t(x,y,z,size=24,color=ink,bold=False,anchor='start'):
 s.append(f'<text x="{x}" y="{y}" font-family="Helvetica,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(z)}</text>')
def line(x,y,x2,y2,c=rule,w=1.5):
 s.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')
r(0,0,1600,900,paper)
t(65,65,'MAIA-2  /  THE OPENING MIX',20,blue,True)
t(65,136,'Black’s first reply shows a broad knight preference.',49,bold=True)
t(65,184,'It survives giving common opening lines equal weight, then shrinks after the reply.',26,muted)
r(64,231,928,482,'#ffffff',20,rule)
r(1012,231,524,482,'#ffffff',20,rule)
t(96,282,'Extra kingside-knight top picks, relative to players',29,bold=True)
t(96,318,'Kingside minus queenside margin, model minus human · percentage points',21,muted)
zero=371; scale=4.2
line(zero,356,zero,601,'#667a71',2)
for i,x in enumerate(['Black’s first reply','White’s next move','Black’s next move']):
 pidx=str(i+1);y=388+80*i
 t(96,y+14,x,24,ink,i==0)
 for j,(ck,color) in enumerate([('blitz',blue),('rapid',warm)]):
  z=d[ck]['ply'][pidx]['common_lines']['equal_weight_excess']*100
  yy=y+26*j; end=zero+z*scale
  r(min(zero,end),yy-16,abs(end-zero),18,color,4)
  t(end+10,yy,f'{z:+.1f}',19,color,True)
t(96,655,'Blitz',21,blue,True);t(177,655,'Rapid',21,warm,True)
t(96,685,'Each common exact line (≥50 games per checkpoint) gets the same weight.',19,muted)
t(1044,282,'Some specific lines go the other way',27,bold=True)
t(1044,319,'Blitz · observed model-minus-human gap',21,muted)
for i,(k,lbl) in enumerate([('e2e4 e7e5','1.e4 e5'),('e2e4 d7d5','1.e4 d5'),('d2d4 g8f6','1.d4 Nf6')]):
 q=d['blitz']['exact_lines'][k];z=q['excess']*100;y=398+83*i
 t(1044,y,lbl,26,ink,True)
 t(1496,y,f'{z:+.1f} pp',28,blue if z>0 else warm,True,'end')
 t(1044,y+29,f'{q["n"]:,} positions',19,muted)
t(1044,682,'A negative gap means less kingside skew than players.',18,muted)
r(64,744,1472,103,'#e1e9e3',16)
t(96,788,'A broad first-reply tendency, then a ranking that depends much more on the actual line.',27,bold=True)
t(96,821,'27,666 eligible positions from 10,000 Phase I games. Both knight moves had to be legal.',20,muted)
s.append('</svg>')
svg=''.join(s)
(p/'Maia_Opening_Mix_vs_Preference.svg').write_text(svg,encoding='utf-8')
(p/'opening-mix-preview.html').write_text('<!DOCTYPE html><meta charset="utf-8"><style>html,body{margin:0;width:1600px;height:900px;overflow:hidden}svg{display:block}</style>'+svg,encoding='utf-8')
