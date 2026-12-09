from pathlib import Path
import json,itertools
import chess,numpy as np,pandas as pd,torch
from maia2 import inference,model
from maia2.utils import board_to_tensor,mirror_move,map_to_category
p=Path(__file__).parent
out=p/'within_opening';out.mkdir(exist_ok=True)
torch.set_num_threads(5)
dev='mps' if torch.backends.mps.is_available() else 'cpu'
moves,buckets,rev=inference.prepare()
ids=[moves['g1f3'],moves['b1c3']]
q=pd.read_parquet(p/'positions.parquet',columns=['ply','game_id','fen','move','elo_self','elo_oppo','time_control_type'])
q=q[q.ply.between(0,3)].copy()
history=q.pivot(index='game_id',columns='ply',values='move')
firsts=['e2e4','d2d4','c2c4','g1f3','g2g3','b2b3']
first_names=dict(zip(firsts,['e4','d4','c4','Nf3','g3','b3']))
support=[]
for ck in ('blitz','rapid'):
 rows=[];keys={};Ts=[];Ls=[];es=[];eo=[]
 for row in q[q.time_control_type.eq(ck)].itertuples(index=False):
  source=chess.Board(row.fen)
  b=source if source.turn else source.mirror()
  if b.piece_at(chess.G1)!=chess.Piece(chess.KNIGHT,chess.WHITE) or b.piece_at(chess.B1)!=chess.Piece(chess.KNIGHT,chess.WHITE):continue
  if not (chess.Move.from_uci('g1f3') in b.legal_moves and chess.Move.from_uci('b1c3') in b.legal_moves):continue
  previous=tuple(history.loc[row.game_id,j] for j in range(row.ply))
  first=previous[0] if previous else 'start'
  elig_name=first_names.get(first,first)
  e=map_to_category(row.elo_self,buckets);o=map_to_category(row.elo_oppo,buckets)
  # Native input has no move counters. Preserve the en-passant target when encoding.
  k=(' '.join(b.fen(en_passant='fen').split()[:4]),e,o)
  if k not in keys:
   keys[k]=len(Ts);Ts.append(board_to_tensor(b))
   legal=[moves[m.uci()] for m in b.legal_moves]
   m=torch.zeros(len(moves),dtype=torch.bool);m[legal]=True
   Ls.append(m);es.append(e);eo.append(o)
  actual=row.move if source.turn else mirror_move(row.move)
  assert Ls[keys[k]][moves[actual]]
  rows.append((row.game_id,row.ply,elig_name,' '.join(previous) or 'start',keys[k],int(actual=='g1f3'),int(actual=='b1c3')))
 print(ck,'rows',len(rows),'unique inputs',len(Ts),flush=True)
 T=torch.stack(Ts); L=torch.stack(Ls); es=torch.tensor(es);eo=torch.tensor(eo)
 df=pd.DataFrame(rows,columns=['game_id','ply','first','line','key','hf','hc'])
 n=model.from_pretrained(ck,device=dev,save_root=str(p/'models'));n.eval()
 pred=[]
 with torch.inference_mode():
  for j in range(0,len(T),128):
   s=slice(j,j+128);y=n(T[s].to(dev),es[s].to(dev),eo[s].to(dev))[0].cpu()
   prob=y.masked_fill(~L[s],-torch.inf).softmax(-1);top=prob.argmax(-1)
   pred.append(pd.DataFrame(dict(mf=(top==ids[0]).numpy(),mc=(top==ids[1]).numpy(),pf=prob[:,ids[0]].numpy(),pc=prob[:,ids[1]].numpy(),outranks=(y[:,ids[0]]>y[:,ids[1]]).numpy(),gap=(y[:,ids[0]]-y[:,ids[1]]).numpy())))
 pr=pd.concat(pred,ignore_index=True);df=df.join(pr,on='key').drop(columns='key')
 df['model_margin']=df.mf.astype(int)-df.mc.astype(int);df['human_margin']=df.hf-df.hc
 df['excess']=df.model_margin-df.human_margin;df['mass_excess']=df.pf-df.pc-df.human_margin
 df.to_parquet(out/f'{ck}_positions.parquet',index=False)
 print(ck,'complete',flush=True)
 del n
 if dev=='mps':torch.mps.empty_cache()
(out/'DONE').write_text('complete\n')
