from pathlib import Path
import pandas as pd,numpy as np,json
p=Path(__file__).resolve().parent; out=p/'within_opening'
cols=['mf','mc','hf','hc','pf','pc','outranks','model_margin','human_margin','excess','mass_excess']
rng=np.random.default_rng(358402)
report={}
tables=[]
def ci(t, weights=None):
 w=np.ones(len(t)) if weights is None else weights
 z=pd.DataFrame({'game_id':t.game_id.to_numpy(),'w':w,'target':w*t.excess.to_numpy()}).groupby('game_id').sum()
 x=z.target.to_numpy(); y=z.w.to_numpy()
 boot=[]
 for j in range(12):
  ix=rng.integers(len(z),size=(100,len(z)))
  boot.extend((x[ix].sum(1)/y[ix].sum(1)).tolist())
 return [round(float(v),5) for v in np.quantile(boot,[.025,.975])]
def summary(t,ci_on=False):
 v={k:round(float(t[k].mean()),5) for k in cols}
 v.update(n=len(t),n_games=int(t.game_id.nunique()))
 if ci_on:v['excess_ci']=ci(t)
 return v
for ck in ('blitz','rapid'):
 d=pd.read_parquet(out/f'{ck}_positions.parquet')
 d=d[d.ply.gt(0)]
 rows=d.groupby(['ply','first','line'],sort=True)[cols].agg('mean').reset_index()
 rows['n']=d.groupby(['ply','first','line']).size().to_numpy();rows.insert(0,'checkpoint',ck);tables.append(rows)
 v={'overall':summary(d,True),'ply':{},'first':{},'leave_first_out':{},'exact_lines':{}}
 for ply,j in d.groupby('ply'):
  z=rows[rows.ply.eq(ply)]
  common=z[z.n.ge(50)]
  z_all=j[j.line.isin(common.line)]
  eq=(z_all.line.map(common.set_index('line').n).astype(float).rdiv(1)).to_numpy()
  v['ply'][str(ply)]={**summary(j,True),'common_lines':{
    'groups':len(common),'positions':len(z_all),
    'positive':int((common.excess>0).sum()),'positive_mass':int((common.mass_excess>0).sum()),
    'equal_weight_excess':round(float(common.excess.mean()),5),'equal_weight_mass_excess':round(float(common.mass_excess.mean()),5),
    'equal_weight_excess_ci':ci(z_all,eq),'observed_weighted_common_excess':round(float(z_all.excess.mean()),5)
  }}
 for name,j in d.groupby('first'):
  if len(j)<50:continue
  v['first'][name]=summary(j,True)
  if name in ['e4','d4','c4','Nf3','g3','b3']:
   v['leave_first_out'][name]=summary(d[d['first']!=name],True)
 for _,z in rows[rows.n.ge(50)].iterrows():
  j=d[d.line.eq(z.line)]
  v['exact_lines'][z.line]={**summary(j,True),'ply':int(z.ply),'first':z['first']}
 report[ck]=v
 op=pd.read_csv(p/'context_followup'/f'{ck}_legal_openings.csv')
 report[ck]['controlled']={'n':len(op),'positive':int((op.gap>0).sum()),'by_first':{k:{'n':len(g),'positive':int((g.gap>0).sum()),'min':round(float(g.gap.min()),4),'max':round(float(g.gap.max()),4)} for k,g in op.groupby('move1')}}
(out/'line_gap_summary.json').write_text(json.dumps(report,indent=2))
pd.concat(tables,ignore_index=True).to_csv(out/'exact_opening_lines.csv',index=False)
for ck,v in report.items():
 print('\n',ck,v['overall'])
 for ply,z in v['ply'].items():print(ply, {k:z[k] for k in ['n','model_margin','human_margin','excess','mass_excess']},z['common_lines'])
 for name,j in v['first'].items():print('first',name,j['n'],j['excess'],j['mass_excess'])
 print('no e4:',v['leave_first_out']['e4']['excess'])
 for k,j in sorted(v['exact_lines'].items(),key=lambda z:-z[1]['n'])[:16]:
  print(k,j['n'],j['model_margin'],j['human_margin'],j['excess'],j['mass_excess'])
 print('controlled',v['controlled'])
