from pathlib import Path
import json, csv, statistics as stats
from zipfile import ZipFile, ZIP_DEFLATED
p=Path(__file__).parent
out=p/'alternate_heads'
res=json.loads((out/'results.json').read_text())['seeds']
assert (out/'DONE').is_file() and len(res)==2 and all(len(v)==3 for v in res.values())
labels={
 'baseline':'Original Maia-2',
 'later_only_refit':'Adjust original move scores, later data only',
 'opening_examples_refit':'Adjust original move scores, opening data included',
 'opening_examples_bias_only':'Adjust only one constant per move',
 'opening_examples_reset_pair':'Reset knight scores to a tie, natural labels incl. openings',
 'opening_examples_reset_pair_balanced':'Reset knight scores to a tie, balanced labels incl. openings',
 'later_only_reset_pair_balanced':'Reset knight scores to a tie, balanced labels, later only',
 'opening_examples_reset_all':'Rebuild entire move head, opening data included',
 'later_only_reset_all':'Rebuild entire move head, later data only'}
def percent(x):return f'{100*x:.1f}%'
lines=['# Maia-2: What else might explain the knight preference?', '',
'## 1. Is it a single fixed bonus for Nf6, or can the model relearn the preference?',
'',
'Keep the Maia-2 backbone frozen. Use the same game splits, sample counts and Black-to-move positions as the earlier matched-head test. For each training game, one later position is shared. In the comparison arms, we add either an opening example after a first move other than 1.e4, or one more later example from the very same game. Neither arm sees the board after 1.e4. Each run uses 12 epochs, with the original head or a deliberately reset head as specified below. Three 80/20 game splits have overlapping test sets; ranges describe repeatability, not confidence intervals.',
'',
'For the two-knight reset, we replace the two scores with their per-position mean before training. Only those two output rows can change; every other score is left untouched. For the balanced arm, we weight the two knight labels to equal total weight when both moves are legal. We do not change other labels. This changes their marginal training weight, not whether they are equally common in every board context. The full reset gives every move a fresh zero-initialized linear output, using the same frozen features.',
'',
'### Held-out reply to 1.e4','','The pair rank asks only whether Nf6 is scored above Nc6. Top Nf6 asks whether Nf6 beats every legal move. Move agreement compares the top legal prediction with the move the human actually played.',
'','| Checkpoint | Test | Nf6 over Nc6 (range across splits) | Top Nf6 | Human move agreement | Later move agreement |',
'|---|---|---:|---:|---:|---:|']
for ck,seeds in res.items():
 for k,label in labels.items():
  allx=[v['baseline'] if k=='baseline' else v['arms'][k] for v in seeds.values()]
  near=[x['e4_unseen_first_reply'] for x in allx]
  far=[x['later_ply_11_23'] for x in allx]
  rf=[v['rank_nf6'] for v in near]
  x=percent(stats.mean(rf)); r='' if min(rf)==max(rf) else f' ({percent(min(rf))}–{percent(max(rf))})'
  lines.append(f"| {ck.title()} | {label} | {x}{r} | {percent(stats.mean(v['top_nf6'] for v in near))} | {percent(stats.mean(v['top1'] for v in near))} | {percent(stats.mean(v['top1'] for v in far))} |")
 for s,v in seeds.items():
  assert v['baseline']['e4_unseen_first_reply']['n']==v['baseline']['e4_unseen_first_reply']['pair_n']>0
lines+=['','## 2. Does Maia prefer every move on the kingside?',
'','No. On the exact board after 1.e4, both checkpoints prefer the kingside knight for both knight destinations but prefer the queenside rook pawn one-square push. For the mirrored f/c pawn pair, the two checkpoints disagree sharply. Keeping lower-ranked moves separate from top choice matters: none of these pawn moves was the top prediction after 1.e4.',
'','| Black’s candidate pair after 1.e4 | Blitz: kingside scores higher | Rapid: kingside scores higher |',
'|---|---:|---:|']
with (out/'move_family_controls.csv').open() as f:
 rows={(r['checkpoint'],r['pair']):r for r in csv.DictReader(f) if r['opening']=='e2e4' and r['phase']=='1'}
 for pair,label in [('knight_center','Nf6 vs Nc6'),('knight_edge','Nh6 vs Na6'),('pawn_h_a_1','h6 vs a6'),('pawn_g_b_2','g5 vs b5'),('pawn_f_c_2','f5 vs c5'),('pawn_e_d_2','e5 vs d5')]:
  lines.append(f"| {label} | {percent(float(rows['blitz',pair]['model_rank']))} | {percent(float(rows['rapid',pair]['model_rank']))} |")
lines+=['','Same board, ratings drawn from the actual Phase I games: Blitz n=3,913, Rapid n=2,165. The output CSV also includes the full first-reply cohort (n=10,000), the initial board and White’s next turn. Repeated boards are treated as game observations with their recorded rating inputs, not as thousands of distinct positions.',
'','## What this does not establish',
'','These are interventions on frozen, already-trained models, not counterfactual retraining of Maia-2. They test what can be fixed or relearned at the move head. They cannot cleanly divide the original tendency among training data, learned backbone features, and their interaction. Reweighting the reply labels is a diagnostic, not a recommended correction.']
report=p/'Maia_Alternative_Explanations.md'
report.write_text('\n'.join(lines)+'\n')
files=['alternate_heads.py','move_family_controls.py','summarize_alternate_heads.py','alternate_heads/results.json','alternate_heads/move_family_controls.csv','alternate_heads/DONE',report.name]
with ZipFile(p/'Maia_Alternative_Explanations_Repro.zip','w',ZIP_DEFLATED) as z:
 z.writestr('README.md', 'Run alternate_heads.py, move_family_controls.py and summarize_alternate_heads.py from this directory. Input: Phase I non-ai-phase1/data/moves_2024-06.parquet copied as positions.parquet; Python 3.12, torch 2.8, maia2==0.11.0, numpy, pandas, pyarrow; official Maia-2 Blitz/Rapid checkpoint files in models/ or downloaded by maia2. CPU fallback is supported. No weights are saved.\n')
 for f in files:z.write(p/f,f)
print(report.read_text())
