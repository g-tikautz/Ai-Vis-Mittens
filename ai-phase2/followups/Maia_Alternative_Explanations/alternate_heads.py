from pathlib import Path
import numpy as np,pandas as pd,torch,chess,hashlib,json
import torch.nn.functional as F
from maia2 import inference,model
from maia2.utils import board_to_tensor,mirror_move,map_to_category
p=Path(__file__).parent
out=p/'alternate_heads';out.mkdir(exist_ok=True)
torch.set_num_threads(5)
dev='mps' if torch.backends.mps.is_available() else 'cpu'
moves,buckets,rev=inference.prepare()
nf=moves['g1f3'];nc=moves['b1c3']
raw=pd.read_parquet(p/'positions.parquet',columns=['ply','game_id','fen','move','elo_self','elo_oppo','time_control_type'])
# Only Black-to-move examples, so color cannot explain the training-arm difference.
raw=raw[raw.ply.isin([0,1,11,13,15,17,19,21,23])].copy()
first=raw.loc[raw.ply.eq(0),['game_id','move']].set_index('game_id').move
assert first.index.is_unique
results={'device':dev,'seeds':{}}
for ck in ('blitz','rapid'):
 d=raw[raw.time_control_type.eq(ck)&raw.ply.ne(0)].copy()
 d['first']=d.game_id.map(first)
 sliced=[]
 for _,g in d.groupby('game_id',sort=False):
  e=g[g.ply.eq(1)]
  late=g[g.ply.gt(10)]
  if len(e)!=1 or len(late)<2:continue
  # Use identical games and one shared later position in both arms.
  picks=late.sample(n=2,random_state=20261206)
  sliced.extend([(e.iloc[0],'early'),(picks.iloc[0],'common_late'),(picks.iloc[1],'extra_late')])
 keys={};ts=[];es=[];os=[];ls=[];labels=[];metadata=[]
 for row,kind in sliced:
  b0=chess.Board(row.fen)
  assert b0.turn==chess.BLACK
  b=b0.mirror();e=map_to_category(row.elo_self,buckets);o=map_to_category(row.elo_oppo,buckets)
  f=' '.join(b.fen(en_passant='fen').split()[:4])
  key=f,e,o
  if key not in keys:
   keys[key]=len(ts);ts.append(board_to_tensor(b));es.append(e);os.append(o)
   m=torch.zeros(len(moves),dtype=torch.bool)
   m[[moves[x.uci()] for x in b.legal_moves]]=True;ls.append(m)
  u=moves[mirror_move(row.move)]
  assert ls[keys[key]][u]
  labels.append(u);metadata.append((row.game_id,kind,row['first'],keys[key],f))
 df=pd.DataFrame(metadata,columns=['game','kind','first','key','board'])
 T=torch.stack(ts); es=torch.tensor(es); os=torch.tensor(os); L=torch.stack(ls)
 Y=torch.tensor(labels).to(dev)
 ri=torch.tensor(df.key.to_numpy()); M=L[ri].to(dev)
 n=model.from_pretrained(ck,device=dev,save_root=str(p/'models'));n.eval()
 w0=n.fc_1.weight.detach();b0=n.fc_1.bias.detach()
 features=[];log=[]
 def store_features(m,args,z):features.append(z.detach().cpu())
 h=n.last_ln.register_forward_hook(store_features)
 with torch.inference_mode():
  for j in range(0,len(T),128):
   s=slice(j,j+128);r=n(T[s].to(dev),es[s].to(dev),os[s].to(dev))[0];log.append(r.cpu())
 h.remove()
 z=torch.cat(features).to(dev).clone(); l=torch.cat(log).to(dev).clone()
 assert float((F.linear(z[:300],w0,b0)-l[:300]).abs().max())<1e-4
 Z=z[ri]; baseline=l[ri]
 print(ck,len(df),len(T),'ready',flush=True)
 kind=df.kind.to_numpy();white=df['first'].to_numpy()
 def selection(mask):return torch.tensor(np.flatnonzero(mask),device=dev)
 def metrics(logit,i):
  q=logit.masked_fill(~M[i],-torch.inf)
  top=q.argmax(-1); n=len(i)
  chosen=(top==nf).float().mean().item()
  valid=M[i,nf]&M[i,nc]
  rank=(q[valid,nf]>q[valid,nc]).float().mean().item()
  gap=(q[valid,nf]-q[valid,nc]).mean().item()
  human_pair=Y[i][(Y[i]==nf)|(Y[i]==nc)]
  hp=(human_pair==nf).float().mean().item() if len(human_pair) else None
  return dict(n=n,top_nf6=chosen,rank_nf6=rank,top1=(top==Y[i]).float().mean().item(),
              pair_n=int(valid.sum()),mean_gap=gap,human_pair_n=len(human_pair),human_pair_nf6=hp,top_nc6=(top==nc).float().mean().item(),nll=F.cross_entropy(q,Y[i]).item(),human_nf6=(Y[i]==nf).float().mean().item())
 def pct_info(i):
  q=torch.softmax(baseline[i].masked_fill(~M[i],-torch.inf),-1)
  return float(q[:,nf].mean())
 for seed in [42,43,44]:
  rng=np.random.default_rng(seed)
  gg=np.unique(df.game.to_numpy());rng.shuffle(gg)
  k=int(.8*len(gg));train_ids=set(gg[:k]);test_ids=set(gg[k:])
  tr=df.game.isin(train_ids).to_numpy(); te=df.game.isin(test_ids).to_numpy()
  mask_common=tr&(kind=='common_late')
  eligible_early=tr&(kind=='early')&(white!='e2e4')
  exp_games=set(df.game[eligible_early])
  control=tr&(kind=='extra_late')&df.game.isin(exp_games).to_numpy()
  assert int(control.sum())==int(eligible_early.sum())
  arms={'later_only':mask_common|control,'opening_examples':mask_common|eligible_early}
  tests={'e4_unseen_first_reply':selection(te&(kind=='early')&(white=='e2e4')),
         'other_first_reply':selection(te&(kind=='early')&(white!='e2e4')),
         'all_first_replies':selection(te&(kind=='early')),
         'later_ply_11_23':selection(te&(kind=='common_late'))}
  ex_boards=set(df.board[eligible_early]); e4_boards=set(df.board[te&(kind=='early')&(white=='e2e4')])
  assert not (ex_boards&e4_boards)
  assert not (e4_boards&set(df.board[mask_common|control]))
  assert all(len(i)>0 for i in tests.values())
  assert 0<eligible_early.sum()<mask_common.sum()
  rec={'train_count':int(arms['later_only'].sum()),'early_count':int(eligible_early.sum()),'test_games':len(test_ids),'baseline':{k:metrics(baseline[i],i) for k,i in tests.items()}}
  rec['arms']={}
  for arm, mode in [('later_only','refit'),('opening_examples','refit'),('opening_examples','bias_only'),('opening_examples','reset_pair'),('opening_examples','reset_pair_balanced'),('later_only','reset_pair_balanced'),('opening_examples','reset_all'),('later_only','reset_all')]:
   tr_ix=np.flatnonzero(arms[arm])
   opt_rng=np.random.default_rng(seed+1234)
   delta=torch.zeros_like(w0,requires_grad=True);db=torch.zeros_like(b0,requires_grad=True)
   pair=torch.tensor([nf,nc],device=dev)
   pair_reset=torch.zeros_like(b0)
   if mode.startswith('reset_pair'):
    pair_reset[pair]=1
   num_y=[int(((Y[tr_ix]==c)&M[tr_ix,nf]&M[tr_ix,nc]).sum()) for c in [nf,nc]]
   assert min(num_y)>0
   train_weight=torch.ones(len(df),device=dev)
   if mode.endswith('balanced'):
    for c,count in zip([nf,nc],num_y):
     train_weight[(Y==c)&M[:,nf]&M[:,nc]]=sum(num_y)/(2*count)
   if mode.startswith('reset_pair'):
    # Equal initial Nf6 and Nc6 logits at their original per-board average.
    def score(i):
     q=baseline[i]
     avg=q[:,pair].mean(dim=1,keepdim=True)
     q=q.clone();q[:,pair]=avg
     return q+F.linear(Z[i],delta*pair_reset[:,None],db*pair_reset)
   elif mode=='reset_all':
    def score(i):return F.linear(Z[i],delta,db)
   elif mode=='bias_only':
    def score(i):return baseline[i]+db
   else:
    def score(i):return baseline[i]+F.linear(Z[i],delta,db)
   opt=torch.optim.Adam([delta,db],lr=0.0006 if mode=='reset_all' else 0.0003)
   for epoch in range(12):
    for ids in np.array_split(opt_rng.permutation(tr_ix),max(1,len(tr_ix)//128)):
     i=torch.tensor(ids,device=dev)
     y=score(i)
     per=F.cross_entropy(y.masked_fill(~M[i],-torch.inf),Y[i],reduction='none')
     loss=(per*train_weight[i]).sum()/train_weight[i].sum()+0.1*delta.square().sum()/len(moves)
     opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   with torch.no_grad():rec['arms'][arm+'_'+mode]={'train_pair_counts':num_y,**{k:metrics(score(i),i) for k,i in tests.items()}}
   del delta,db,opt
  results['seeds'].setdefault(ck,{})[str(seed)]=rec
  print(ck,seed,rec['train_count'],[(k,*[round(v['e4_unseen_first_reply'][f],3) for f in ('top_nf6','rank_nf6','top1','nll')]) for k,v in rec['arms'].items()],flush=True)
  (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
 del n,w0,b0,Z,baseline,z,l,M,Y
 if dev=='mps':torch.mps.empty_cache()
(out/'DONE').write_text('complete\n')
