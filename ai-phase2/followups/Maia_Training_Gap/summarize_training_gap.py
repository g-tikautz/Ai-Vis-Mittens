from pathlib import Path
import json,statistics as st,zipfile
from html import escape
p=Path(__file__).resolve().parent
data=json.loads((p/'training_gap_verified/results.json').read_text())
arms=[('baseline','Original'),('later_only','More later positions'),('opening_examples','Add first replies')]
def mean(ck,arm,test,metric):
 return st.mean(v[arm][test][metric] for v in data['seeds'][ck].values())
rows=[]
for ck in ('blitz','rapid'):
 for a,label in arms:
  vals=[mean(ck,a,'e4_unseen_first_reply',m) for m in ['top_nf6','rank_nf6','top1','nll']]
  later=[mean(ck,a,'later_ply_11_23',m) for m in ['top1','nll']]
  rows.append(f"| {ck.title()} | {label} | {vals[0]:.1%} | {vals[1]:.1%} | {vals[2]:.1%} | {vals[3]:.2f} | {later[0]:.1%} | {later[1]:.2f} |")
report=f"""# Why might Maia overpick the kingside knight?

**The leading explanation for the first-reply overpick is a gap in its opening training coverage. It is not a complete explanation for the two-knight ranking.**

The [Maia-2 paper, Appendix B](https://proceedings.neurips.cc/paper_files/paper/2024/file/250190819ff1dda47cd23cecc0c5a69b-Paper-Conference.pdf#page=17) documents excluding the first ten half-moves in the described Rapid training procedure. Both maintained presets ([Rapid](https://github.com/CSSLab/maia2/blob/main/maia2/configs/maia2-training-rapid.yaml), [Blitz](https://github.com/CSSLab/maia2/blob/main/maia2/configs/maia2-training-blitz.yaml)) also skip positions 0–9 in the current training code. This is not a complete training log for the shipped Blitz checkpoint. Later examples could still contain a transposed or repeated board, and the model has no direct move-number input.

## New matched Mac experiment

I froze the model and adjusted only its final move-prediction layer. Both training arms got the same common later positions, the same number of additional examples from the same games, the same optimization schedule and the same original start weights. The only difference was whether those additional examples were **Black’s first replies after openings other than 1.e4** or **more positions from plies 11–23**. Every test game was held out. The exact board after 1.e4 was absent from both training arms, including the later positions. Each result is a mean over three game splits; test sets can overlap, so they are not independent replications.

| Checkpoint | Training condition | After 1.e4: Nf6 top | After 1.e4: Nf6 above Nc6 | After 1.e4: human move matched | After 1.e4: log loss ↓ | Later: human move matched | Later: log loss ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The opening-trained head did **not** make Maia rank Nc6 above Nf6 after e4. It made Maia rank **other legal replies** higher. That separates two questions: why a knight outranks the other knight, and why that knight wins against every legal move. On held-out games across *all* first replies, the opening-trained head improved top-1 human matching from **10.7% to 39.2% (Blitz)** and **10.2% to 42.9% (Rapid)**. Later performance was roughly stable relative to the matched later-only head, but both fitted heads slightly worsened late log loss relative to the original. This is an explanatory test, not a recommended checkpoint.

## What we can rule out

- **Just the mix of opening lines:** the first-reply spike persisted with equal-weight common lines and with all e4 games excluded.
- **A fixed bonus in the final bias term:** setting the two move offsets equal barely changed their relative scores or win rate. This does not rule out a learned preference expressed by the final layer’s weights interacting with its inputs.
- **The activation function alone:** a small ReLU variant preserved the preference; a larger swap gave opposite changes in the two checkpoints and hurt prediction in both. The new positive result requires no activation-function change at all.
- **Simply “Nf6 is the objectively better move”:** the model’s ranking and Stockfish’s sometimes disagree, and Maia’s documented task is to predict a human move, not the best move.
- **Direct access to an opening label or move number:** the official inference inputs are the board, castling/en-passant state, and Elo categories. The board can still indirectly reveal opening context.

**What is still unknown:** missing early training is a supported explanation for the extreme over-selection at top 1, but this experiment does not identify what originally caused the shipped weights to acquire their Nf6-vs-Nc6 ordering. An original-cause test would train otherwise matched models from scratch, toggling only early exposure, while holding the architecture, training-game distribution, auxiliary objectives and compute fixed.

## Reproduce

Python 3.12, Maia-2 0.11.0, PyArrow, official model weights, Phase I position parquet as positions.parquet. Run training_gap_verified.py on Mac MPS (CPU fallback available if MPS is unavailable). Six epochs of Adam at 0.0003; the main network stays frozen and we optimize an additive update to its policy head with a small weight penalty. The archive has the script, aggregate metrics, and chart source, not raw game rows, trained parameters or model weights. Existing project artifacts and the presentation are unchanged.
"""
(p/'Maia_Training_Gap_Findings.md').write_text(report,encoding='utf-8')
ink='#202725'; muted='#4a5754'; rule='#d7dcd5'; paper='#f3f5ef'; blue='#135d79'; warm='#9a482c'; soft='#edf1ee'
v=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img" aria-labelledby="title"><title id="title">Opening examples change what Maia picks first</title>']
def r(x,y,w,h,fill,rad=0,stroke=None):
 v.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{fill}"'+(f' stroke="{stroke}"' if stroke else '')+'/>')
def t(x,y,z,size=24,color=ink,bold=False,anchor='start'):
 v.append(f'<text x="{x}" y="{y}" font-family="Helvetica,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(z)}</text>')
r(0,0,1600,900,paper)
t(65,64,'MAIA-2  /  THE TRAINING GAP',20,blue,True)
t(65,132,'Opening examples change what Maia picks first.',56,bold=True)
t(65,184,'Same model and training budget. Only the extra examples change. The board after 1.e4 was held out.',24,muted)
for i,(metric,title) in enumerate([('top_nf6','How often Maia puts Nf6 first'),('top1','How often Maia matches the player')]):
 x=64+744*i;r(x,232,728,467,'white',20,rule)
 t(x+32,286,title,30,bold=True)
 for j,(a,label) in enumerate(arms):
  y=350+j*96;t(x+32,y,label,23,ink,j==2)
  for k,(ck,col) in enumerate([('blitz',blue),('rapid',warm)]):
   q=mean(ck,a,'e4_unseen_first_reply',metric)
   yy=y+12+k*24
   r(x+32,yy,505,13,soft,6);r(x+32,yy,max(0,505*q),13,col,6)
   t(x+560,yy+13,f'{q:.1%}',19,col,True)
 t(x+32,665,'Blitz',20,blue,True);t(x+112,665,'Rapid',20,warm,True)
r(64,732,1472,112,'#e1e9e3',16)
t(96,777,'Nf6 stopped winning overall, but still outranked Nc6.',29,bold=True)
t(96,814,'Held-out games, average over three splits. The test shows what opening examples change, not the original training cause.',21,muted)
v.append('</svg>')
svg=''.join(v)
(p/'Maia_Training_Gap.svg').write_text(svg,encoding='utf-8')
(p/'training-gap-preview.html').write_text('<!DOCTYPE html><meta charset="utf-8"><style>html,body{margin:0;width:1600px;height:900px;overflow:hidden}svg{display:block}</style>'+svg,encoding='utf-8')
with zipfile.ZipFile(p/'Maia_Training_Gap_Repro.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in ('training_gap_verified.py','summarize_training_gap.py','training_gap_verified/results.json','Maia_Training_Gap_Findings.md','Maia_Training_Gap.svg'):z.write(p/k,k)
