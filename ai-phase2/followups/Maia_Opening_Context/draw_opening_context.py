from pathlib import Path
from html import escape
import pandas as pd
p=Path(__file__).resolve().parent
data={k:pd.read_csv(p/'context_followup'/f'{k}_legal_openings.csv').set_index(['move1','reply']) for k in ('blitz','rapid')}
ink='#202725'; muted='#4a5754'; rule='#d7dcd5'; paper='#f3f5ef'; g='#135d79'; b='#9a482c'; soft='#edf1ee'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img" aria-labelledby="title desc"><title id="title">One pawn reply can flip Maia’s preference</title><desc id="desc">After 1.e4, Maia favors Nf3 after e5 but Nc3 after d5 in both checkpoints. After 1.d4, the effect of replacing e5 with d5 is different.</desc>']
def r(x,y,w,h,fill,rad=0,stroke=None):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{fill}"'+(f' stroke="{stroke}"' if stroke else '')+'/>')
def t(x,y,z,size=24,color=ink,bold=False,anchor='start'):
 s.append(f'<text x="{x}" y="{y}" font-family="Helvetica,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(z)}</text>')
def line(x,y,x2,y2,c=rule,w=1.5):
 s.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')
r(0,0,1600,900,paper)
t(65,61,'MAIA-2  /  THE OPENING POSITION',20,g,True)
t(65,132,'One pawn reply can flip the knight ranking.',56,bold=True)
t(65,181,'White’s first move stays fixed within each panel. Only Black’s first pawn reply changes.',25,muted)
for k,(a,x) in enumerate([('e4',64),('d4',808)]):
 r(x,230,728,460,'#ffffff',20,rule)
 t(x+30,285,f'{k+1}   After White plays {a}',30,bold=True)
 t(x+30,325,'Score gap (Nf3 minus Nc3)',22,muted)
 zero=x+373; scale=95
 line(zero,354,zero,613,'#72847b',2)
 for j,(reply,ck) in enumerate([('e5','blitz'),('e5','rapid'),('d5','blitz'),('d5','rapid')]):
  val=float(data[ck].loc[(a,reply),'gap']);c=g if val>0 else b;y=383+61*j;end=zero+val*scale
  t(x+30,y+7,f'…{reply} · {ck.title()}',23,ink,j%2==0)
  r(min(end,zero),y-13,max(abs(end-zero),2),25,c,4)
  t(x+688,y+7,f'{val:+.2f}',21,c,True,'end')
 t(x+110,655,'Nc3 ranks higher',19,b)
 t(x+527,655,'Nf3 ranks higher',19,g)
r(64,724,1472,112,'#e1e9e3',16)
t(96,768,'The ranking depends on the opening position, not just the knight’s square.',29,bold=True)
t(96,808,'Two illustrative branches from 120 legal opening continuations. Both rating inputs held at 1500.',22,muted)
s.append('</svg>')
svg=''.join(s)
(p/'Maia_One_Pawn_Reply.svg').write_text(svg,encoding='utf-8')
(p/'opening-preview.html').write_text('<!DOCTYPE html><meta charset="utf-8"><style>html,body{margin:0;width:1600px;height:900px;overflow:hidden}svg{display:block}</style>'+svg,encoding='utf-8')
