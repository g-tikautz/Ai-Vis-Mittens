from pathlib import Path
import numpy as np,pandas as pd,torch,chess,math
from maia2 import inference,model
from maia2.utils import board_to_tensor,mirror_move,map_to_category
p=Path(__file__).parent
out=p/'alternate_heads';out.mkdir(exist_ok=True)
torch.set_num_threads(3)
dev='mps' if torch.backends.mps.is_available() else 'cpu'
moves,buckets,_=inference.prepare()
pairs=[('knight_center','g1f3','b1c3'),('knight_edge','g1h3','b1a3')]
pairs += [(f'pawn_{r}_{t}_{step}',r+'2'+r+str(2+step),t+'2'+t+str(2+step)) for r,t in [('h','a'),('g','b'),('f','c'),('e','d')] for step in (1,2)]
ids=torch.tensor([[moves[a],moves[b]] for _,a,b in pairs])
raw=pd.read_parquet(p/'positions.parquet',columns=['ply','game_id','fen','move','elo_self','elo_oppo','time_control_type'])
raw=raw[raw.ply.isin((0,1,2))].copy()
first=raw.loc[raw.ply.eq(0),['game_id','move']].set_index('game_id').move
assert first.index.is_unique
raw['first']=raw.game_id.map(first)
output=[]
def compose(x):
 res=[]
 for j,(name,a,b) in enumerate(pairs):
  d=x[x[f'{name}_legal']]
  if d.empty:continue
  h1=int((d.human==a).sum());h2=int((d.human==b).sum())
  res.append(dict(pair=name,n=len(d),model_rank=float((d[f'{name}_gap']>0).mean()),mean_gap=float(d[f'{name}_gap'].mean()),
        human_k=h1,human_q=h2,human_rank=h1/(h1+h2) if h1+h2 else np.nan,
        top_k=float((d.top==moves[a]).mean()),top_q=float((d.top==moves[b]).mean())))
 return res
for ck in ('blitz','rapid'):
 d=raw[raw.time_control_type.eq(ck)].copy().reset_index(drop=True)
 enc={}; vectors=[];es=[];os=[];masks=[];keys=[]
 for row in d.itertuples(index=False):
  bb=chess.Board(row.fen)
  b=bb if bb.turn else bb.mirror()
  e=map_to_category(row.elo_self,buckets);o=map_to_category(row.elo_oppo,buckets)
  f=' '.join(b.fen(en_passant='fen').split()[:4])
  key=f,e,o
  label=row.move if bb.turn else mirror_move(row.move)
  if key not in enc:
   enc[key]=len(vectors);vectors.append(board_to_tensor(b));es.append(e);os.append(o)
   m=torch.zeros(len(moves),dtype=torch.bool)
   m[[moves[x.uci()] for x in b.legal_moves]]=True;masks.append(m)
  assert masks[enc[key]][moves[label]]
  keys.append((enc[key],label))
 T=torch.stack(vectors);M=torch.stack(masks);E=torch.tensor(es);O=torch.tensor(os)
 n=model.from_pretrained(ck,device=dev,save_root=str(p/'models'));n.eval()
 gaps=[];tops=[]
 with torch.inference_mode():
  for j in range(0,len(T),128):
   s=slice(j,j+128);q=n(T[s].to(dev),E[s].to(dev),O[s].to(dev))[0].cpu()
   v=q[:,ids]
   gaps.append(v[:,:,0]-v[:,:,1]);tops.append(q.masked_fill(~M[s],-torch.inf).argmax(1))
 gaps=torch.cat(gaps);tops=torch.cat(tops)
 r=torch.tensor([k for k,_ in keys]);d['human']=[u for _,u in keys];d['top']=tops[r].numpy()
 for j,(name,*_) in enumerate(pairs):
  d[name+'_gap']=gaps[r,j].numpy();d[name+'_legal']=M[r][:,ids[j]].all(1).numpy()
 outgroups=[('all',x) for _,x in d.groupby('ply')]+[(a,x) for a,x in d[d.ply.eq(1)].groupby('first') if len(x)>=35]
 for opening,x in outgroups:
  for item in compose(x):output.append(dict(checkpoint=ck,phase=int(x.ply.iloc[0]),opening=opening,**item))
 print(ck,len(d),len(T),flush=True)
 del n
 if dev=='mps':torch.mps.empty_cache()
pd.DataFrame(output).to_csv(out/'move_family_controls.csv',index=False)
