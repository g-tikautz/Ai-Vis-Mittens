from pathlib import Path
import contextlib, collections, hashlib, json, os, sys, time
import pandas as pd, numpy as np, torch, chess
from maia2 import inference, model
from maia2.utils import map_to_category, board_to_tensor, mirror_move
root=Path(__file__).parent
sample_n=int(os.getenv("MAIA_N","750"))
BS=128
torch.set_num_threads(5)
dev=("mps" if torch.backends.mps.is_available() else "cpu") if not os.getenv("MAIA_CPU") else "cpu"
seed=20261206
rng=np.random.default_rng(seed)
moves, buckets, reverse=inference.prepare()
keys=['g1f3','b1c3','g1h3','b1a3']
idx={k:moves[k] for k in keys}
knight=chess.Piece(chess.KNIGHT,chess.WHITE)
pawn=chess.Piece(chess.PAWN,chess.BLACK)
def prep(row):
 b=chess.Board(row.fen)
 bm=b if b.turn else b.mirror()
 legal=[(m.uci(),moves[m.uci()]) for m in bm.legal_moves]
 names={m for m,i in legal}
 if not {'g1f3','b1c3'}<=names or bm.piece_at(chess.G1)!=knight or bm.piece_at(chess.B1)!=knight: return
 human=row.move if b.turn else mirror_move(row.move)
 assert human in names,(row.fen,human)
 t=board_to_tensor(bm)
 mask=torch.zeros(len(moves),dtype=torch.bool)
 mask[[i for m,i in legal]]=True
 knmask=torch.zeros_like(mask)
 knmask[[i for m,i in legal if bm.piece_at(chess.parse_square(m[:2]))==knight]]=True
 enemy_d=bm.piece_at(chess.D7)!=pawn
 enemy_e=bm.piece_at(chess.E7)!=pawn
 context='both moved' if enemy_d and enemy_e else 'd moved' if enemy_d else 'e moved' if enemy_e else 'neither moved'
 a={k:getattr(row,k) for k in ['game_id','ply','side','time_control_type','elo_self','elo_oppo','fen']}
 a.update(human=human,human_knight=bool(knmask[moves[human]]),edge_pair=('g1h3' in names and 'b1a3' in names),enemy_central_pawns=context)
 return a,t,mask,knmask
tab=pd.read_parquet(root/'positions.parquet',columns=['game_id','ply','side','time_control_type','elo_self','elo_oppo','fen','move'])
tab=tab.loc[tab.ply.between(1,23)].dropna()
tab['band']=pd.cut(tab.ply,[0,3,9,23],labels=['1-3','4-9','10-23'])
metadata=[]; ts=[]; ls=[]; ns=[]
for (tc,band),g in tab.groupby(['time_control_type','band'],observed=True):
 seen=set(); num=0
 for row in g.sample(frac=1,random_state=seed).itertuples(index=False):
  if row.game_id in seen: continue
  rec=prep(row)
  if rec is None: continue
  a,t,m,kn=rec;a['band']=band
  metadata.append(a);ts.append(t);ls.append(m);ns.append(kn);seen.add(row.game_id);num+=1
  if num==sample_n: break
 print('eligible',tc,band,num,flush=True)
B=torch.stack(ts); L=torch.stack(ls); K=torch.stack(ns)
df=pd.DataFrame(metadata)
real_self=torch.tensor([map_to_category(x,buckets) for x in df.elo_self])
real_opp=torch.tensor([map_to_category(x,buckets) for x in df.elo_oppo])
true=torch.tensor([moves[x] for x in df.human])
@contextlib.contextmanager
def edit(net,square=None,strength=0):
 if square is None: yield; return
 sq=chess.parse_square(square); row,col=divmod(sq,8)
 def hook(module, args, value):
  out=value.clone()
  x=out[:,:,row,col]
  ref=(value.sum(dim=(2,3))-x)/63
  out[:,:,row,col]=x+(ref-x)*strength
  return out
 h=net.chess_cnn.layers[2].register_forward_hook(hook)
 try: yield
 finally: h.remove()
def calc(net,which,es,eo,sq=None,strength=0):
 frames=[]
 with torch.inference_mode(),edit(net,sq,strength):
  for j in range(0,len(df),BS):
   sl=slice(j,j+BS)
   y=net(B[sl].to(dev),es[sl].to(dev),eo[sl].to(dev))[0].cpu()
   prob=y.masked_fill(~L[sl],-torch.inf).softmax(-1)
   top=prob.argmax(-1)
   frames.append(pd.DataFrame(dict(
    top_n=K[sl].gather(1,top[:,None]).squeeze(1).numpy(),
    top_nf3=(top==idx['g1f3']).numpy(),top_nc3=(top==idx['b1c3']).numpy(),
    g_gap=(y[:,idx['g1f3']]-y[:,idx['b1c3']]).numpy(),
    edge_gap=(y[:,idx['g1h3']]-y[:,idx['b1a3']]).numpy(),
    knight_mass=(prob*K[sl]).sum(-1).numpy(),
    p_nf3=prob[:,idx['g1f3']].numpy(),p_nc3=prob[:,idx['b1c3']].numpy(),
    hit=(top==true[sl]).numpy(),
    nll=(-prob.gather(1,true[sl,None]).squeeze(1).clamp_min(1e-12).log()).numpy()
   )))
 out=pd.concat(frames,ignore_index=True);out.index=df.index
 out['above']=out.g_gap>0
 out['edge_above']=(out.edge_gap>0).where(df.edge_pair)
 out['center_minus_edge']=((out.g_gap-out.edge_gap)).where(df.edge_pair)
 out.to_parquet(root/f'{which}.parquet',index=False)
 print('completed',which,len(out),flush=True)
def ready_load(tc):
 n=model.from_pretrained(tc,device=dev,save_root=str(root/'models'));n.eval();return n
smoke=bool(os.getenv('MAIA_SMOKE'))
if smoke:
 net=ready_load('blitz')
 with torch.inference_mode():
  a=net(B[:8].to(dev),real_self[:8].to(dev),real_opp[:8].to(dev))[0].cpu()
  with edit(net,'g1',1):
   b=net(B[:8].to(dev),real_self[:8].to(dev),real_opp[:8].to(dev))[0].cpu()
  p=inference.preprocessing(df.iloc[0].fen,df.iloc[0].elo_self,df.iloc[0].elo_oppo,buckets,moves)
  assert torch.equal(p[0],B[0]) and torch.equal(p[3].bool(),L[0])
 print('smoke verified; max delta',float((a-b).abs().max()),'device',dev,flush=True)
 sys.exit()
df.drop(columns='fen').to_parquet(root/'cohort.parquet',index=False)
for tc in ['blitz','rapid']:
 net=ready_load(tc)
 for variant in ['real','900','1500','2200']:
  es=real_self if variant=='real' else torch.full_like(real_self,map_to_category(int(variant),buckets))
  eo=real_opp if variant=='real' else es
  calc(net,f'{tc}_{variant}',es,eo)
 if tc=='blitz':
  for sq,strength in [('g1',0.25),('g1',0.5),('g1',1),('b1',1),('f3',1),('c3',1),('g2',1),('b2',1)]:
   calc(net,f'{tc}_{sq}_{strength:g}',real_self,real_opp,sq,strength)
 del net
(root/'DONE').write_text(json.dumps({'device':dev,'n':len(df),'n_game':df.game_id.nunique(),'seed':seed}))
print('DONE',flush=True)
