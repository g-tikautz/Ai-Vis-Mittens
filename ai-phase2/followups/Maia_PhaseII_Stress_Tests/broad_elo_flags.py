from pathlib import Path
import itertools,json
import torch,chess,pandas as pd
from maia2 import inference,model
from maia2.utils import board_to_tensor,map_to_category

p=Path(__file__).parent
out=p/'broad_input_flags';out.mkdir(exist_ok=True)
torch.set_num_threads(3)
dev='mps' if torch.backends.mps.is_available() else 'cpu'
moves,buckets,_=inference.prepare()
back={v:k for k,v in moves.items()}
starts=sorted(chess.Board().legal_moves,key=lambda x:x.uci())
elo_cat={}
for elo in range(500,2901,25):elo_cat.setdefault(map_to_category(elo,buckets),[]).append(elo)
ratings=[(v[len(v)//2],k) for k,v in sorted(elo_cat.items())]
ids=[moves[u] for u in ('g1f3','b1c3')]
metadata=[];boards=[];masks=[];eq=[];eo=[]
for m in starts:
 raw=chess.Board();san=raw.san(m);raw.push(m); b=raw.mirror()
 lc=[moves[v.uci()] for v in b.legal_moves];assert all(k in lc for k in ids)
 mask=torch.zeros(len(moves),dtype=torch.bool);mask[lc]=True
 for flag in ('standard_fen','raw_ep','no_castling','opponent_no_castling','mover_no_castling'):
  cb=b.copy()
  if flag!='raw_ep':cb.ep_square=None
  if flag=='no_castling':cb.castling_rights=0
  if flag=='opponent_no_castling':cb.castling_rights&=chess.BB_RANK_1
  if flag=='mover_no_castling':cb.castling_rights&=chess.BB_RANK_8
  assert [moves[v.uci()] for v in cb.legal_moves]==lc
  for (elo_our,c_our),(elo_opp,c_opp) in itertools.product(ratings,repeat=2):
   metadata.append((san,elo_our,elo_opp,flag))
   boards.append(board_to_tensor(cb));masks.append(mask);eq.append(c_our);eo.append(c_opp)
T=torch.stack(boards);M=torch.stack(masks);E=torch.tensor(eq);O=torch.tensor(eo)
for ck in ('blitz','rapid'):
 n=model.from_pretrained(ck,device=dev,save_root=str(p/'models'));n.eval();log=[]
 with torch.inference_mode():
  for j in range(0,len(T),128):
   s=slice(j,j+128);q=n(T[s].to(dev),E[s].to(dev),O[s].to(dev))[0].cpu().masked_fill(~M[s],-torch.inf)
   log.append(q)
 q=torch.cat(log); pp=q.softmax(1);top=q.topk(2,dim=1)
 d=pd.DataFrame(metadata,columns=['first','black_elo','white_elo','flags'])
 d['p_nf6']=pp[:,ids[0]].numpy();d['p_nc6']=pp[:,ids[1]].numpy()
 d['head_to_head']=(q[:,ids[0]]-q[:,ids[1]]).numpy()
 d['top_nf6']=(top.indices[:,0]==ids[0]).numpy()
 d['top_nc6']=(top.indices[:,0]==ids[1]).numpy()
 d['top_margin']=(top.values[:,0]-top.values[:,1]).numpy()
 d['top_move']=[back[int(k)] for k in top.indices[:,0]]
 d.to_csv(out/('elo_'+ck+'.csv'),index=False)
 print(ck,d.groupby('flags')[['top_nf6','p_nf6']].mean().to_dict(),flush=True)
 print(ck,'rating categories',ratings,'top',d.top_nf6.mean(),'range by opening',d.groupby('first').top_nf6.mean().agg(['min','max']).to_dict(),'after e4',d[d['first']=='e4'].top_nf6.mean(),'mass after e4',d[d['first']=='e4'].p_nf6.agg(['min','max','mean']).to_dict(),flush=True)
 del n
 if dev=='mps':torch.mps.empty_cache()
