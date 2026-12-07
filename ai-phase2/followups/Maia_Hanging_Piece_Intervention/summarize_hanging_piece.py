from pathlib import Path
import json
from zipfile import ZipFile,ZIP_DEFLATED
p=Path(__file__).parent
sets=['hanging_piece','hanging_piece_dose','hanging_piece_quiet']
d={run:{ck:json.loads((p/run/(ck+'.json')).read_text()) for ck in ('blitz','rapid')} for run in sets}
for ck in ('blitz','rapid'):
 assert all(d[k][ck]['n_test']==600 and d[k][ck]['n_train']==1500 for k in sets)
 assert d[sets[0]][ck]['pair_probe_accuracy']==d[sets[1]][ck]['pair_probe_accuracy']
def pc(v):return f'{100*v:.2f}%'
def ci(v):return f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
lines=['# Hanging-piece follow-up: Does changing the probe signal change Maia’s move choice?','',
'We tested the direction that a new square-level probe reads from Block 5. It is related to, but not the same as, the earlier board-level hanging-piece probe. No model weights changed.','',
'**Setup.** For each checkpoint, we fit on 1,500 games and tested on 600 different games, using one position per game (half-moves 24–100). Every selected position offered both a legal capture of an undefended opposing piece and a legal capture of a defended opposing piece. The probe learned to rank the undefended destination over the defended one using the two activation vectors. We measured the same legal moves before and after independently adding or subtracting the learned direction at one square. The main dose was one training-set standard deviation of the activation projected onto that direction; we also tested three standard deviations. Six random directions, each orthogonal to the probe direction, used the same edit norm.','',
'## Results: capture of an undefended piece','',
'| Checkpoint | Probe picks the undefended square | Weaken signal (1 SD) | Original model | Strengthen signal (1 SD) | Weaken / strengthen (3 SD) |',
'| --- | ---: | ---: | ---: | ---: | ---: |']
for ck in ('blitz','rapid'):
 a=d[sets[0]][ck];q=d[sets[1]][ck]['probabilities'];b=a['probabilities']
 lines.append(f"| {ck.title()} | {pc(a['pair_probe_accuracy'])} | {pc(b['U_minus']['u'])} | {pc(b['baseline']['u'])} | {pc(b['U_plus']['u'])} | {pc(q['U_minus']['u'])} / {pc(q['U_plus']['u'])} |")
lines+=['','The move columns are **mean probability for the chosen capture**, not frequency with which it became the top move. Changing the probe direction moved the output probabilities while the aggregate rate of top picks moved little.','',
'## Controls: it is not specific to hanging targets','',
'The table uses the signed change in natural-log move probability, measured as half the difference between the positive and negative 1-SD edits. These effects compare moves with very different starting probabilities; do not read them as percentage points or relative changes in top-move accuracy. Brackets give percentile bootstrap intervals across the 600 games, conditional on the fitted direction and the fixed six random controls.','',
'| Checkpoint | Undefended capture | Defended capture | Quiet move to an edited empty destination | Undefended vs mean absolute random response |',
'| --- | ---: | ---: | ---: | ---: |']
for ck in ('blitz','rapid'):
 a=d[sets[0]][ck];q=d[sets[2]][ck]
 lines.append(f"| {ck.title()} | {ci(a['u_own_logp'])} | {ci(a['d_own_logp'])} | {ci(q['quiet_own_logp'])} | {ci(a['u_vs_unsigned_random'])} |")
lines+=['','Editing an unrelated empty square barely shifted the undefended capture. Editing the defended capture’s destination boosted that capture too. The defended capture had a lower original probability, which helps explain why its relative log-probability change can look larger. In a separate control we edited the destination of a legal quiet move and measured that quiet move itself. For the random comparison, the last column subtracts the mean absolute response over six equally sized random directions from the absolute response along the probe direction.','',
'**Presentation takeaway:** We can read whether a capturable piece is undefended from Block 5. When we edit that signal at a square, we can move the corresponding move scores, but the edit is not exclusive to hanging pieces. It is not proof that Maia makes the same conceptual calculation a human does.','',
'**Scope:** These are selected non-check positions with both types of captures, not all games or a measure of chess quality. “Defended” uses a board-attack rule, not a full exchange calculation. A direction fitted to distinguish these examples may also encode piece, occupancy, and tactical features. A broader replication should control material trade and repeat across independently fitted directions.']
report=p/'Maia_Hanging_Piece_Intervention.md'
report.write_text('\n'.join(lines)+'\n')
files=['hanging_piece_intervention.py','hanging_piece_dose.py','hanging_piece_quiet.py','summarize_hanging_piece.py',report.name]+[s+'/'+ck+'.json' for s in sets for ck in ('blitz','rapid')]
with ZipFile(p/'Maia_Hanging_Piece_Intervention_Repro.zip','w',ZIP_DEFLATED) as z:
 z.writestr('README.md','Use Python 3.12, torch 2.8, maia2==0.11.0, numpy, pandas, pyarrow. Copy the Phase I Lichess parquet to positions.parquet and official Maia-2 checkpoint weights to models/ (or allow package download). Run hanging_piece_intervention.py, hanging_piece_dose.py, hanging_piece_quiet.py, and summarize_hanging_piece.py. The main script also supports a small --smoke run. No model weights are overwritten. Test game IDs are not included in this archive.\n')
 for f in files:z.write(p/f,f)
print(report.read_text())
