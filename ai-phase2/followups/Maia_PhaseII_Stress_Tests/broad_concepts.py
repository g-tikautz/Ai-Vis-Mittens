from pathlib import Path
import math,json,sys,os
import numpy as np,pandas as pd,torch,chess
import torch.nn.functional as F
from maia2 import inference, model
from maia2.utils import board_to_tensor,map_to_category

p=Path(__file__).parent
block=int(os.environ.get('MAIA_BLOCK','5'))
out=p/f'broad_concept_block{block}';out.mkdir(exist_ok=True)
torch.set_num_threads(4)
dev='mps' if torch.backends.mps.is_available() else 'cpu'
moves,buckets,_=inference.prepare()
seed=911027
smoke='--smoke' in sys.argv
rng=np.random.default_rng(seed)
raw=pd.read_parquet(p/'positions.parquet',columns=['ply','game_id','fen','elo_self','elo_oppo','time_control_type'])
raw=raw[raw.ply.between(24,100)]
def select(ck):
 d=raw[raw.time_control_type.eq(ck)]
 gs=np.sort(d.game_id.unique()); rng=np.random.default_rng(seed);rng.shuffle(gs)
 cut=int(.72*len(gs));train=set(gs[:cut]); test=set(gs[cut:])
 assert not train&test
 caps=(48,32) if smoke else (850,350)
 nums=[0,0];seen=set()
 T=[];E=[];O=[];L=[];P=[];N=[];PS=[];NS=[];CS=[];QS=[];rows=[]
 for row in d.sample(frac=1,random_state=seed).itertuples(index=False):
  g=int(row.game_id in test)
  if nums[g]>=caps[g] or row.game_id in seen:continue
  b=chess.Board(row.fen)
  if not b.turn:b=b.mirror()
  if b.is_check():continue
  legal=list(b.legal_moves)
  pairs=[]
  for m in legal:
   if not b.is_capture(m) or b.is_en_passant(m) or m.promotion:continue
   target=b.piece_type_at(m.to_square)
   taker=b.piece_type_at(m.from_square)
   if target is None or target==chess.KING:continue
   defense=bool(b.attackers(chess.BLACK,m.to_square))
   b.push(m)
   try:recapture=any(x.to_square==m.to_square for x in b.legal_moves)
   finally:b.pop()
   if defense!=recapture:continue
   pairs.append((defense,m,target,taker))
  plus=[v for v in pairs if not v[0]];minus=[v for v in pairs if v[0]]
  if not plus or not minus:continue
  cost=np.array([4*(a[2]!=b2[2])+2*(a[3]!=b2[3])+0.25*chess.square_distance(a[1].to_square,b2[1].to_square) for a in plus for b2 in minus])
  match=np.array([a[2]==b2[2] and a[3]==b2[3] for a in plus for b2 in minus])
  if not match.any():continue
  cost=np.where(match,cost,np.inf)
  j=int(rng.choice(np.flatnonzero(cost==cost.min())))
  _,m,pt,pa=plus[j//len(minus)];_,n,nt,na=minus[j%len(minus)]
  assert m.to_square!=n.to_square
  # Empty spatial control, off the source / destination files when possible.
  empties=[s for s in chess.SQUARES if b.piece_at(s) is None and chess.square_distance(s,m.to_square)>1 and chess.square_distance(s,n.to_square)>1]
  assert empties
  control=int(rng.choice(empties))
  quiet=[x for x in legal if not b.is_capture(x) and not x.promotion and not b.is_castling(x)]
  if not quiet:continue
  qm=min(quiet,key=lambda x:(x.from_square!=m.from_square,b.piece_type_at(x.from_square)!=pa,abs(chess.square_distance(x.from_square,x.to_square)-chess.square_distance(m.from_square,m.to_square)),x.uci()))
  control=qm.to_square
  assert b.piece_at(control) is None
  QS.append(moves[qm.uci()])
  T.append(board_to_tensor(b)); E.append(map_to_category(row.elo_self,buckets)); O.append(map_to_category(row.elo_oppo,buckets))
  mask=torch.zeros(len(moves),dtype=torch.bool);mask[[moves[x.uci()] for x in legal]]=True;L.append(mask)
  P.append(moves[m.uci()]);N.append(moves[n.uci()]);PS.append(m.to_square);NS.append(n.to_square);CS.append(control)
  rows.append(dict(game=str(row.game_id),ply=int(row.ply),split='test' if g else 'train',upiece=pt,dpiece=nt,utaker=pa,dtaker=na,umove=m.uci(),dmove=n.uci()))
  nums[g]+=1;seen.add(row.game_id)
  if nums==list(caps):break
 print(ck,'sample',nums,flush=True)
 assert nums==list(caps)
 for i,x in enumerate(rows):assert L[i][P[i]] and L[i][N[i]]
 return (torch.stack(T),torch.tensor(E),torch.tensor(O),torch.stack(L),torch.tensor(P),torch.tensor(N),torch.tensor(PS),torch.tensor(NS),torch.tensor(CS),torch.tensor(QS),pd.DataFrame(rows))

def bootstrap(x,rseed=307):
 x=np.asarray(x);rng=np.random.default_rng(rseed)
 b=x[rng.integers(len(x),size=(3000,len(x)))].mean(axis=1)
 return [float(x.mean()),*map(float,np.quantile(b,[.025,.975]))]
def main(ck):
 T,E,O,L,P,N,PS,NS,CS,QS,meta=select(ck)
 net=model.from_pretrained(ck,device=dev,save_root=str(p/'models'));net.eval()
 layer=net.chess_cnn.layers[block-1]
 assert len(net.chess_cnn.layers)>=block
 def execute(index,sq=None,delta=None,feature=False):
  outputs=[];fu=[];fd=[]
  with torch.inference_mode():
   for off in range(0,len(index),96):
    sl=slice(off,off+96);ix=index[sl]
    def hook(m,args,z):
     assert z.ndim==4 and z.shape[2:]==(8,8)
     b=torch.arange(len(ix),device=dev)
     if feature:
      s=PS[ix].to(dev);u=NS[ix].to(dev)
      fu.append(z[b,:,s//8,s%8].cpu());fd.append(z[b,:,u//8,u%8].cpu());return
     sz=sq[sl].to(dev); out=z.clone()
     out[b,:,sz//8,sz%8]=out[b,:,sz//8,sz%8]+delta.to(dev)[None,:]
     return out
    h=layer.register_forward_hook(hook) if feature or delta is not None else None
    try:q=net(T[ix].to(dev),E[ix].to(dev),O[ix].to(dev))[0].cpu()
    finally:
     if h:h.remove()
    outputs.append(q)
  return torch.cat(outputs), None if not feature else (torch.cat(fu).clone(),torch.cat(fd).clone())
 allix=torch.arange(len(T))
 base,(fu,fd)=execute(allix,feature=True)
 tr=torch.tensor(meta.split.eq('train').to_numpy()); ix=torch.where(~tr)[0]
 audit,_=execute(ix[:12])
 assert torch.allclose(base[ix[:12]],audit,atol=2e-5,rtol=1e-5)
 f=torch.cat([fu,fd])
 spread=f[torch.cat([tr,tr])].std(0).clamp_min(.01)
 diff=(fu[tr]-fd[tr])/spread
 v=torch.zeros(f.shape[1],requires_grad=True)
 opt=torch.optim.LBFGS([v],max_iter=120,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad()
  loss=F.softplus(-diff@v).mean()+.04*v.square().sum()
  loss.backward();return loss
 opt.step(closure)
 w=v.detach()/spread;w=w/w.norm()
 aligned=float(((fu[ix]-fd[ix])@w>0).float().mean())
 projection_scale=float((f[torch.cat([tr,tr])]@w).std())
 assert projection_scale>0
 for target in ['U','D']:assert len(ix)==len((P if target=='U' else N)[ix])
 print(ck,'held-out probe paired accuracy',aligned,'scale',projection_scale,flush=True)
 base=base[ix].masked_fill(~L[ix],-torch.inf)
 rr=torch.arange(len(ix));u=P[ix];d=N[ix];qq=QS[ix]
 def measure(q):
  q=q.masked_fill(~L[ix],-torch.inf);s=q.log_softmax(1);top=q.argmax(1)
  return dict(u=s[rr,u].exp().numpy(),d=s[rr,d].exp().numpy(),
              ug=(q[rr,u]-q[rr,d]).numpy(),ut=(top==u).numpy(),dt=(top==d).numpy(),
              ln_u=s[rr,u].numpy(),ln_d=s[rr,d].numpy(),ln_q=s[rr,qq].numpy(),q=s[rr,qq].exp().numpy())
 b=measure(base); measured={}
 def run(name,sq,cond):
  q,_=execute(ix,sq,cond)
  measured[name]=measure(q)
  print(ck,name,flush=True)
 for target,sq in [('U',PS[ix]),('D',NS[ix]),('empty',CS[ix])]:
  run(target+'_plus',sq,w*projection_scale)
  run(target+'_minus',sq,-w*projection_scale)
 rng=np.random.default_rng(seed+42)
 for j in range(2 if smoke else 4):
  r=torch.tensor(rng.normal(size=len(w)),dtype=w.dtype);r-=torch.dot(r,w)*w;r*=projection_scale/r.norm()
  for target,sq in [('U',PS[ix]),('D',NS[ix]),('empty',CS[ix])]:
   run(target+'_rand'+str(j)+'_plus',sq,r)
   run(target+'_rand'+str(j)+'_minus',sq,-r)
 jn=2 if smoke else 4
 def response(stem,k):return (measured[stem+'_plus'][k]-measured[stem+'_minus'][k])*.5
 us=response('U','ln_u'); uc=response('U','ln_d')
 ds=response('D','ln_d'); dc=response('D','ln_u')
 er=response('empty','ln_u')
 random_u=np.stack([response('U_rand'+str(j),'ln_u') for j in range(jn)])
 random_d=np.stack([response('D_rand'+str(j),'ln_d') for j in range(jn)])
 exact=(meta.iloc[ix.numpy()].upiece==meta.iloc[ix.numpy()].dpiece).to_numpy()
 assert exact.any()
 D=dict(checkpoint=ck,block=block,seed=seed,n_train=int(tr.sum()),n_test=len(ix),pair_probe_accuracy=aligned,
        projection_sd=projection_scale,n_matched_piece=int(exact.sum()),
        baseline_u_top=float(np.mean(b['ut'])),baseline_d_top=float(np.mean(b['dt'])),
        quiet_own_logp=bootstrap(response('empty','ln_q')),u_vs_quiet=bootstrap(us-response('empty','ln_q')),quiet_vs_unsigned_random=bootstrap(np.abs(response('empty','ln_q'))-np.abs(np.stack([response('empty_rand'+str(j),'ln_q') for j in range(jn)])).mean(0)),u_own_logp=bootstrap(us),u_other_logp=bootstrap(uc),d_own_logp=bootstrap(ds),d_other_logp=bootstrap(dc),
        u_vs_defended=bootstrap(us-ds),u_vs_empty=bootstrap(us-er),u_vs_random=bootstrap(us-random_u.mean(0)),
        u_vs_unsigned_random=bootstrap(np.abs(us)-np.abs(random_u).mean(0)),
        u_vs_defended_same_piece=bootstrap((us-ds)[exact]),empty_own_logp=bootstrap(er),
        random_u_direction_means=list(map(float,random_u.mean(1))),random_d_direction_means=list(map(float,random_d.mean(1))),
        probabilities={k:dict(u=float(np.mean(a['u'])),d=float(np.mean(a['d'])),u_top=float(np.mean(a['ut'])),d_top=float(np.mean(a['dt'])),q=float(np.mean(a['q']))) for k,a in {'baseline':b,**{k:v for k,v in measured.items() if 'rand' not in k}}.items()})
 table=meta.iloc[ix.numpy()].assign(u_own=us,u_other=uc,d_own=ds,d_other=dc,empty=er,random_u=random_u.mean(0),base_u=b['u'],plus_u=measured['U_plus']['u'],minus_u=measured['U_minus']['u'])
 table.to_csv(out/((ck+'_smoke' if smoke else ck)+'_rows.csv'),index=False)
 (out/((ck+'_smoke' if smoke else ck)+'.json')).write_text(json.dumps(D,indent=2))
 print(json.dumps(D),flush=True)
 del net
 if dev=='mps':torch.mps.empty_cache()
for ck in (['blitz'] if smoke else ['blitz','rapid']):main(ck)
