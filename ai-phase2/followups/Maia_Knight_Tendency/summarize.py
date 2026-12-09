from pathlib import Path
import numpy as np,pandas as pd,json
p=Path(__file__).parent
x=pd.read_parquet(p/'cohort.parquet')
rnd=np.random.default_rng(20261206)
def ci(a):
 a=np.asarray(a,dtype='float64'); a=a[np.isfinite(a)]
 if len(a)==0:return [None,None,None]
 pts=a[rnd.integers(len(a),size=(1200,len(a)))].mean(axis=1)
 return [round(float(z),4) for z in (a.mean(),*np.quantile(pts,[.025,.975]))]
def by(name):return pd.read_parquet(p/f'{name}.parquet')
base=by('blitz_real'); rap=by('rapid_real')
measures=['top_n','top_nf3','top_nc3','above','p_nf3','p_nc3','knight_mass','hit','nll','g_gap','edge_above','edge_gap','center_minus_edge']
out={'matched':{},'same_board':{},'edit':{},'context':{}}
for (tc,band),g in x.groupby(['time_control_type','band']):
 nm=tc+'_'+band;i=g.index;m=(base if tc=='blitz' else rap).loc[i]
 human_n=g.human_knight.astype(float)
 out['matched'][nm]={'n':len(g),'edge_n':int(g.edge_pair.sum()),'human_nf3':ci(g.human=='g1f3'),'human_nc3':ci(g.human=='b1c3'),'human_n':ci(human_n),'excess_top':ci(m.top_n.astype(float)-human_n),'excess_mass':ci(m.knight_mass-human_n),**{k:ci(m[k]) for k in measures}}
for (tc,band),g in x.groupby(['time_control_type','band']):
 nm=tc+'_'+band;i=g.index
 out['same_board'][nm]={}
 for mdl in ['blitz','rapid']:
  fixed=[by(mdl+'_'+e).loc[i] for e in ['900','1500','2200']]
  out['same_board'][nm][mdl]={'fixed':{e:{k:ci(s[k]) for k in ['above','top_nf3','g_gap']} for e,s in zip(['900','1500','2200'],fixed)},'elo_high_minus_low':{k:ci(fixed[2][k].astype(float)-fixed[0][k].astype(float)) for k in ['above','top_nf3','g_gap']}}
 out['same_board'][nm]['rapid_minus_blitz_1500']={k:ci(by('rapid_1500').loc[i,k].astype(float)-by('blitz_1500').loc[i,k].astype(float)) for k in ['above','top_nf3','g_gap']}
for (tc,band),g in x.groupby(['time_control_type','band']):
 if tc!='blitz':continue
 i=g.index;b=base.loc[i];out['edit'][band]={}
 for nm in ['g1_0.25','g1_0.5','g1_1','b1_1','f3_1','c3_1','g2_1','b2_1']:
  a=by('blitz_'+nm).loc[i]
  out['edit'][band][nm]={'after':{k:ci(a[k]) for k in ['top_nf3','top_nc3','above','hit','knight_mass']},'delta':{k:ci(a[k].astype(float)-b[k].astype(float)) for k in ['top_nf3','top_nc3','above','hit','nll','g_gap','knight_mass']}}
for (tc,band,state),g in x.groupby(['time_control_type','band','enemy_central_pawns']):
 if len(g)<35: continue
 m=(base if tc=='blitz' else rap).loc[g.index]
 out['context'][tc+'_'+band+'_'+state]={'n':len(g),'above':ci(m.above),'g_gap':ci(m.g_gap)}
out.update(json.loads((p/'DONE').read_text()))
(p/'summary.json').write_text(json.dumps(out,indent=2))
for k,v in out['matched'].items():
 print(k, 'n',v['n'],'human',v['human_nf3'][0],v['human_nc3'][0],'top',v['top_nf3'][0],v['top_nc3'][0],'above',v['above'][0],'edge',v['edge_above'][0],'knight excess top/mass',v['excess_top'][0],v['excess_mass'][0])
for k,v in out['same_board'].items():
 print(k,'Elo 900 to 2200 Blitz',v['blitz']['elo_high_minus_low']['above'],'Rapid',v['rapid']['elo_high_minus_low']['above'],'Rapid minus Blitz 1500',v['rapid_minus_blitz_1500']['above'])
for k,v in out['edit'].items():
 for a,z in v.items(): print(k,a,'delta top',z['delta']['top_nf3'][0],'delta rank',z['delta']['above'][0],'delta hit',z['delta']['hit'],'delta nll',z['delta']['nll'])
