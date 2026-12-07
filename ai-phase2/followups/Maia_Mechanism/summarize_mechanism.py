from pathlib import Path
import pandas as pd,numpy as np,json
p=Path(__file__).parent
sets=['architecture','transport','address','readout']
data=pd.read_parquet(p/'architecture/cohort.parquet')
orig=json.loads((p/'architecture/DONE').read_text())
out={'manifest':orig,'metrics':{}}
summary_tables=[]
rng=np.random.default_rng(3584)
def stats(a):
 a=np.asarray(a,dtype='float64'); a=a[np.isfinite(a)]
 if a.size==0:return [None,None,None]
 m=a[rng.integers(len(a),size=(1200,len(a)))].mean(axis=1)
 return [round(float(z),6) for z in (a.mean(),*np.quantile(m,[.025,.975]))]
def prepared(path):
 z=pd.read_parquet(path)
 if 'gap' not in z:
  return z.assign(gap=z.g1f3-z.b1c3,edgegap=z.g1h3-z.b1a3,nf3=z.top_nf3,nc3=z.top_nc3,hits=z.hit)
 return z
for s in sets:
 pb=p/s
 d=pd.read_parquet(pb/'cohort.parquet')
 pd.testing.assert_frame_equal(data,d)
 out['metrics'][s]={}
 for ck in ('blitz','rapid'):
  base=prepared(pb/f'{ck}_baseline.parquet')
  reference=prepared(p/'architecture'/f'{ck}_baseline.parquet')
  assert np.max(np.abs(base.gap-reference.gap))<1e-4
  sel=data.time_control_type.eq(ck)
  sub={}
  files=sorted(pb.glob(f'{ck}_*.parquet'))
  for band in ('1-3','4-9','10-23'):
   ix=data.index[sel&data.band.eq(band)]
   ie=data.index[sel&data.band.eq(band)&data.edge_pair]
   vals={}
   for fn in files:
    nm=fn.stem[len(ck)+1:]; a=prepared(fn)
    a=a.assign(rank=a.gap>0,edgerank=a.edgegap>0)
    b=base.assign(rank=base.gap>0,edgerank=base.edgegap>0)
    metrics=[('rank',ix),('gap',ix),('nf3',ix),('nc3',ix),('hits',ix),('nll',ix),('edgegap',ie),('edgerank',ie)]
    metrics += [('p_human',ix)] if 'p_human' in a else []
    v={k:{'level':stats(a.loc[i,k]),'change':stats(a.loc[i,k].astype(float)-b.loc[i,k].astype(float))} for k,i in metrics}
    if 'same_top' in a:v['same_top']={'level':stats(a.loc[ix,'same_top'])}
    elif 'top' in a:v['same_top']={'level':stats(a.loc[ix,'top']==b.loc[ix,'top'])}
    vals[nm]=v
    summary_tables.append(dict(family=s,checkpoint=ck,band=band,condition=nm,n=len(ix),rank=v['rank']['level'][0],gap=v['gap']['level'][0],nf3_top=v['nf3']['level'][0],human_top1=v['hits']['level'][0],human_nll=v['nll']['level'][0],edge_rank=v['edgerank']['level'][0],baseline_top1_retained=v.get('same_top',{}).get('level',[None])[0]))
   sub[band]=vals
  out['metrics'][s][ck]=sub
for ck in ('blitz','rapid'):
 t=pd.read_csv(p/'transport'/f'{ck}_opening_context.csv')
 out.setdefault('opening_context',{})[ck]=t.to_dict('records')
(p/'mechanism_summary.json').write_text(json.dumps(out,indent=2))
pd.DataFrame(summary_tables).to_csv(p/'mechanism_metrics.csv',index=False)
for s in sets:
 print('\\n'+s)
 for ck in ('blitz','rapid'):
  print(ck)
  for n,a in out['metrics'][s][ck]['1-3'].items():
   print(n, 'above',a['rank']['level'][0],'gap',a['gap']['level'][0],'gap Δ',a['gap']['change'],'hit',a['hits']['level'][0],'NLL',a['nll']['level'][0],'retained',a.get('same_top',{}).get('level',[None])[0])
