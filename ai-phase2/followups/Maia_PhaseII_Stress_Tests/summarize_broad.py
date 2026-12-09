from pathlib import Path
import json,csv,statistics as st
import pandas as pd
from zipfile import ZipFile,ZIP_DEFLATED

p=Path(__file__).parent
checks=('blitz','rapid')
openings=('e4','d4','c4','Nf3','e4+d4')
o=json.loads((p/'broad_openings/results.json').read_text())['seeds']
assert (p/'broad_openings/DONE').exists() and (p/'broad_spatial/DONE').exists()
assert all(len(o[c])==2 and all(len(r)==5 for r in o[c].values()) for c in checks)
def pc(x):return f'{100*x:.1f}%'
def pp(x):return f'{100*x:+.1f} pp'
rows=[]
for c in checks:
 for k in openings:
  rs=[r[k] for r in o[c].values()]
  row={'checkpoint':c,'holdout':k,'test_size':f"{min(v['n'] for v in rs)}–{max(v['n'] for v in rs)}"}
  for arm in ('baseline','later_only','has_early','early_frequency'):
   for measure in ('top1','nll','rank_nf6','top_nf6'):
    row[arm+'_'+measure]=st.mean((r[arm] if arm=='early_frequency' else r[arm]['unseen'])[measure] for r in rs)
  rows.append(row)
opens=pd.DataFrame(rows)
assert len(opens)==10
n_top=int((opens.has_early_top1>opens.later_only_top1).sum())
n_ll=int((opens.has_early_nll<opens.later_only_nll).sum())
f_top=int((opens.has_early_top1>opens.early_frequency_top1).sum())
f_ll=int((opens.has_early_nll<opens.early_frequency_nll).sum())
elo=pd.concat([pd.read_csv(p/'broad_input_flags'/('elo_'+c+'.csv')).assign(checkpoint=c) for c in checks])
flags=elo.groupby(['checkpoint','flags']).agg(n=('first','size'),top_nf6=('top_nf6','mean'),mean_p_nf6=('p_nf6','mean'),rank_nf6=('head_to_head',lambda s:(s>0).mean())).reset_index()
std=flags.query("flags=='standard_fen'").set_index('checkpoint')
assert all(std.n==2420)
concept=[]
for i in [1,2,3,4,5]:
 for c in checks:
  z=json.loads((p/f'broad_concept_block{i}'/(c+'.json')).read_text())
  assert z['n_test']==z['n_matched_piece']==350 and z['n_train']==850
  row={'block':i,'checkpoint':c,'probe':z['pair_probe_accuracy']}
  for k,key in [('undefended','u_own_logp'),('defended','d_own_logp'),('quiet','quiet_own_logp'),('vs_abs_random','u_vs_unsigned_random')]:
    row[k],row[k+'_lo'],row[k+'_hi']=z[key]
  concept.append(row)
concept=pd.DataFrame(concept)
co=pd.read_parquet(p/'broad_spatial/cohort.parquet')
sp=[]
for c in checks:
 b=pd.read_parquet(p/'broad_spatial'/f'{c}_baseline.parquet')
 for f in (p/'broad_spatial').glob(f'{c}_layer*.parquet'):
  z=pd.read_parquet(f)
  assert len(z)==len(b)==len(co)
  _,l,s=f.stem.split('_')
  for band in [str(x) for x in co.band.unique()]:
   k=(co.band==band)&(co.time_control_type==c)
   sp.append(dict(checkpoint=c,block=int(l[5:]),square=s,phase=band,n=int(k.sum()),mean_gap_diff=float((z.gap[k]-b.gap[k]).mean()),nll_diff=float((z.nll[k]-b.nll[k]).mean())))
sp=pd.DataFrame(sp)
for X,n in [(opens,'held_openings'),(flags,'input_flags'),(concept,'matched_capture_probes'),(sp,'same_delta_spatial')]:
 X.to_csv(p/('Broad_'+n+'.csv'),index=False)
band=sp[sp.phase=='1-3']
nh=0
for c in checks:
 v=band[band.checkpoint.eq(c)].pivot(index='block',columns='square',values='mean_gap_diff')
 nh+=int(((v.g1<0)&(v.b1>0)).sum())
blockn=len(band[band.square.eq('g1')])
lines=['# Maia-2 Phase II: What held up after the stress tests','',
'**Main finding:** Maia-2 repeatedly ranks the kingside knight first in very early positions. That is not the same as giving it nearly all the probability. Showing the frozen model early examples makes its top choices more human-like, but does not erase the ranking between the two knights.','',
'## 1. The first-reply mismatch is broad, not universal','',
f'On the 10,000 observed Phase I first replies, Maia picked Nf6 9,965 times versus 1,003 human choices. On a separate synthetic grid of every legal White first move × every pair of 11 rating categories, the original checkpoint put Nf6 first in **{pc(std.loc["blitz","top_nf6"])} of Blitz** and **{pc(std.loc["rapid","top_nf6"])} of Rapid** inputs (2,420 per checkpoint). Neither castling-right flags nor the notation-only en-passant field removed the pattern. Ratings and flags can still change individual scores.','',
'## 2. Early-training results generalize, with limits','',
f'We held out e4, d4, c4, Nf3, and e4+d4 together, on both checkpoints and two overlapping game splits. Neither training arm saw the exact held-out board(s). The early-examples refit improved the probability assigned to actual human moves (lower log loss) in **{n_ll}/10** comparisons and improved top-move agreement in **{n_top}/10** compared with a size- and game-matched later-only refit. The simple baseline that predicts from early move counts without looking at the board was still competitive: the early refit beat it in **{f_ll}/10** on log loss and **{f_top}/10** on top choice.','',
'| Held-out first move | Blitz: later only → with early examples | Rapid: later only → with early examples |',
'| --- | ---: | ---: |']
for k in openings:
 vals=[]
 for c in checks:
  a=opens.query('checkpoint==@c and holdout==@k').iloc[0]
  vals.append(f"{pc(a.later_only_top1)} → {pc(a.has_early_top1)}")
 lines.append(f'| {k} | {vals[0]} | {vals[1]} |')
lines+=['', 'Numbers are agreement with the actual human move, averaged across two splits; c4 and Nf3 have the smallest samples. c4 is a useful counterexample: early exposure worsened Blitz top-move agreement but improved log loss. **Nf6 still outranked Nc6 on all held-out sets in the early-examples refit.** This is evidence for an opening-data coverage issue in top-pick behavior, not a reconstruction of how the original model learned the preference.','',
'## 3. What we can read is not necessarily what the model uses','',
f'- **Knights:** Applying the same activation change at g1 and b1 pushed the two moves in opposite directions in **{nh}/{blockn} block/checkpoint combinations** on early positions. Earlier destination-square controls were much smaller. This supports a spatial effect, not a claim that Block 3 is the only layer responsible.',
f'- **Hanging pieces:** On a stricter game-held-out test (350 cases per checkpoint, equal types for both capturer and target, checked legal recapture), the square-level probe distinguished the two targets in **{pc(concept.probe.min())}–{pc(concept.probe.max())}** of selected pairs across all five tested convolution blocks. Editing the direction shifted scores for undefended captures, defended captures and quiet moves. We did not isolate a hanging-piece-specific mechanism. This selected pair test is distinct from the original board-level probe, whose improvement across layers is still useful to show.','',
'## What goes in the video','',
'Open with the by-ply cliff, use the board-level hanging-piece curve to show what becomes more readable, and demonstrate the knight-square edit live. Close with the two paired results: **early examples improve agreement with human moves; the knight ranking can survive.** Keep detailed rating, metadata, random-direction and low-sample controls as backup.']
report=p/'Maia_PhaseII_Condensed_Findings.md'
report.write_text('\n'.join(lines)+'\n')
files=['broad_openings.py','broad_elo_flags.py','broad_concepts.py','broad_spatial.py','tendencies.py','architecture_ablation.py','summarize_broad.py','broad_openings/results.json','broad_openings/DONE',report.name]+[f'Broad_{n}.csv' for n in ('held_openings','input_flags','matched_capture_probes','same_delta_spatial')]+[f'broad_input_flags/elo_{ck}.csv' for ck in checks]+[f'broad_concept_block{i}/{ck}.json' for i in [1,2,3,4,5] for ck in checks]
# Include raw per-position summary inputs for reproducibility; no private data beyond Phase I public game references.
files += [str(x.relative_to(p)) for x in sorted((p/'broad_spatial').glob('*.parquet'))]+['broad_spatial/DONE']
with ZipFile(p/'Maia_PhaseII_Stress_Tests_Repro.zip','w',ZIP_DEFLATED) as z:
 z.writestr('README.md','Use Python 3.12, torch 2.8, maia2==0.11.0, numpy, pandas, pyarrow; official Maia-2 Blitz/Rapid weights and the Phase I Lichess parquet as positions.parquet. To reproduce, run broad_openings.py, broad_elo_flags.py, broad_concepts.py with MAIA_BLOCK=1,2,3,4,5 in separate invocations, and broad_spatial.py with MAIA_N=180. Run summarize_broad.py to regenerate the condensed results. Model weights are not saved or changed.\n')
 for name in files:z.write(p/name,name)
print(report.read_text())
