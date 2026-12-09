from pathlib import Path
import math
from html import escape
import pandas as pd
p=Path(__file__).parent
co=pd.read_parquet(p/'architecture/cohort.parquet')
sel=(co.time_control_type=='blitz')&(co.band=='1-3')
def data(f):return pd.read_parquet(p/f).loc[sel]
base=data('architecture/blitz_baseline.parquet')
cols={'ink':'#202725','muted':'#4a5754','rule':'#d7dcd5','paper':'#f3f5ef','white':'#ffffff','g':'#135d79','b':'#9a482c','soft':'#edf1ee'}
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img" aria-labelledby="title desc"><title id="title">Same activation change. Opposite effects.</title><desc id="desc">Equalizing the two output offsets does not change the knight ranking. Applying the same activation change at Block 3 to g1 or b1 shifts the score gap in opposite directions.</desc>']
def rect(x,y,w,h,fill,rx=0,stroke=None):
 parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"'+(f' stroke="{stroke}"' if stroke else '')+'/>')
def txt(x,y,s,size=24,color=None,bold=False,anchor='start'):
 parts.append(f'<text x="{x}" y="{y}" font-family="Helvetica,Arial,sans-serif" font-size="{size}" fill="{color or cols["ink"]}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(s)}</text>')
def line(x,y,x2,y2,c=None,w=1.5):
 parts.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c or cols["rule"]}" stroke-width="{w}"/>')
rect(0,0,1600,900,cols['paper'])
txt(65,65,'MAIA-2  /  INSIDE THE MODEL',20,cols['g'],True)
txt(65,136,'Same activation change. Opposite effects.',58,bold=True)
txt(65,185,'What matters is where the signal is changed, not a fixed preference in the final output scores.',25,cols['muted'])
rect(64,231,594,476,cols['white'],22,cols['rule'])
rect(680,231,856,476,cols['white'],22,cols['rule'])
txt(96,282,'1   The output bias barely matters',29,bold=True)
txt(96,319,'How often Nf3 ranks above Nc3',22,cols['muted'])
a=data('architecture/blitz_equal_knight_biases.parquet')
sw=data('transport/blitz_b3_swap.parquet')
for j,(lab,z) in enumerate([('Original model',(base.gap>0).mean()),('Equalize final Nf3 / Nc3 offsets',(a.gap>0).mean()),('Swap g1 / b1 signals at Block 3',((sw.g1f3-sw.b1c3)>0).mean())]):
 y=381+j*98
 txt(96,y,lab,22,cols['ink'],j==1)
 txt(626,y,f'{100*z:.1f}%',28,cols['ink'],True,'end')
 rect(96,y+15,530,13,cols['soft'],6)
 rect(96,y+15,round(530*z),13,cols['g'] if j<2 else '#63766e',6)
txt(96,677,'Equalizing the offsets changes the raw gap by 0.0067.',20,cols['muted'])
txt(714,282,'2   Same change, different square',29,bold=True)
txt(714,319,'Shift in score gap (Nf3 minus Nc3)',22,cols['muted'])
zero=1118; scale=63
line(zero,356,zero,608,'#72847b',2)
for i,(sq,path,c) in enumerate([('g1','g1_0p5',cols['b']),('b1','b1_0p5',cols['g']),('f3','f3_0p5','#7c8b83'),('c3','c3_0p5','#7c8b83')]):
 x=data(f'address/blitz_{path}.parquet')
 z=float((x.gap-base.gap).mean()); after=float((x.gap>0).mean()); y=383+i*61
 txt(714,y+7,sq,25,cols['ink'],True)
 txt(766,y+7,'knight starts here' if i<2 else 'destination control',18,cols['muted'])
 pos=zero+z*scale
 rect(min(pos,zero),y-13,max(abs(pos-zero),1.8),25,c,4)
 txt(1302,y+7,f'{z:+.2f}' if abs(z)>=.005 else '0.00',21,c,True,'end')
 txt(1502,y+7,f'{100*after:.1f}% Nf3 above Nc3',18,cols['muted'],False,'end')
txt(913,644,'toward Nc3',18,cols['b'])
txt(1270,644,'toward Nf3',18,cols['g'],'','end')
txt(714,677,'We add the same internal change at one square at a time.',20,cols['muted'])
rect(64,732,1472,112,'#e1e9e3',16)
txt(96,775,'The model responds to the square, not just to which signal is there.',29,bold=True)
txt(96,813,'750 early blitz positions, one per game. This tests where the ranking changes, not why the model learned it.',22,cols['muted'])
parts.append('</svg>')
svg=''.join(parts)
(p/'Maia_What_Drives_The_Knight_Preference.svg').write_text(svg,encoding='utf-8')
(p/'mechanism-preview.html').write_text('<!DOCTYPE html><meta charset="utf-8"><style>html,body{margin:0;width:1600px;height:900px;overflow:hidden}svg{display:block}</style>'+svg,encoding='utf-8')
