from pathlib import Path
import itertools,json
import pandas as pd,numpy as np,torch,chess
root=Path(__file__).parent
src=(root/'architecture_ablation.py').read_text()
exec(src.split('bias={}',1)[0].replace("outdir=root/'architecture'","outdir=root/'context_followup'"))

def encode(b):
 t=board_to_tensor(b)
 l=set(v.uci() for v in b.legal_moves)
 return t,l
def f_sq(s):return chess.square(7-chess.square_file(s),chess.square_rank(s))
def f_uci(uci):
 mv=chess.Move.from_uci(uci)
 return chess.Move(f_sq(mv.from_square),f_sq(mv.to_square),promotion=mv.promotion).uci()
def table(net,bt,es,eo):
 ans=[]
 with torch.inference_mode():
  for j in range(0,len(bt),BS):
   sl=slice(j,j+BS)
   y=net(bt[sl].to(dev),es[sl].to(dev),eo[sl].to(dev))[0].cpu()
   ans.append(y)
 return torch.cat(ans)
def extract(y,mask,kt):
 q=y.masked_fill(~mask,-torch.inf);top=q.argmax(1);prob=q.softmax(1)
 return pd.DataFrame(dict(gap=(y[:,idx['g1f3']]-y[:,idx['b1c3']]).numpy(),
                          edgegap=(y[:,idx['g1h3']]-y[:,idx['b1a3']]).numpy(),
                          nf3=(top==idx['g1f3']).numpy(), nc3=(top==idx['b1c3']).numpy(),
                          p_human=prob.gather(1,kt[:,None]).squeeze(1).numpy(),
                          hit=(top==kt).numpy(), nll=-q.log_softmax(1).gather(1,kt[:,None]).squeeze(1).numpy()))
matching=[]; mirrors=[]; mirrored_masks=[]; mirrored_humans=[]; origin_masks=[]; origin_humans=[]; native_off=[]
valid_rights=[]
for i,row in df.iterrows():
 b=chess.Board(row.fen)
 if not b.turn:b=b.mirror()
 orig_t,_=encode(b)
 assert torch.equal(orig_t,B[i])
 valid_rights.append((b.has_kingside_castling_rights(chess.WHITE),b.has_queenside_castling_rights(chess.WHITE),b.has_kingside_castling_rights(chess.BLACK),b.has_queenside_castling_rights(chess.BLACK)))
 b.castling_rights=0
 bt,la=encode(b)
 assert torch.equal(bt,B[i] * torch.tensor([1]*13+[0]*4+[1])[:,None,None])
 b2=b.transform(chess.flip_horizontal)
 mt,lb=encode(b2)
 if not b2.is_valid() or lb!={f_uci(k) for k in la}:continue
 if row.human not in la:continue
 matching.append(i);mirrors.append(mt);native_off.append(bt)
 am=torch.zeros(len(moves),dtype=torch.bool);am[[moves[k] for k in la]]=True;origin_masks.append(am);origin_humans.append(moves[row.human])
 bm=torch.zeros(len(moves),dtype=torch.bool);bm[[moves[k] for k in lb]]=True;mirrored_masks.append(bm);mirrored_humans.append(moves[f_uci(row.human)])
mt=torch.stack(mirrors);ot=torch.stack(native_off); om=torch.stack(origin_masks);mm=torch.stack(mirrored_masks)
ei=torch.tensor(matching)
eval_cohort=df.drop(columns='fen').copy()
for j,k in enumerate(['our_K','our_Q','opp_K','opp_Q']):eval_cohort[k]=[v[j] for v in valid_rights]
eval_cohort.to_parquet(outdir/'cohort.parquet',index=False)
# Genuine two-ply openings: vary the opponent's pawn reply, hold White's first move fixed.
opening=[]
firsts=('e4','d4','c4','Nf3','Nc3','g3','b3','f4','e3','d3','h3','a3')
replies=('e5','d5','e6','d6','c5','c6','f5','f6','a5','h5','a6','h6')
for a,b in itertools.product(firsts,replies):
 q=chess.Board();q.push_san(a)
 try:q.push_san(b)
 except ValueError:continue
 t,e,o,l=inference.preprocessing(q.fen(),1500,1500,buckets,moves)
 if not (l[idx['g1f3']] and l[idx['b1c3']]):continue
 if q.piece_at(chess.G1)!=knight or q.piece_at(chess.B1)!=knight:continue
 opening.append((a,b,t,e,o))
variants={'baseline':[], 'drop_our_K':[13],'drop_our_Q':[14],'drop_opp_K':[15],'drop_opp_Q':[16],
          'drop_our_both':[13,14],'drop_opp_both':[15,16],'drop_all':[13,14,15,16]}
for ck in ('blitz','rapid'):
 net=ready_load(ck)
 for name,drop in variants.items():
  bt=B.clone()
  if drop:bt[:,drop]=0
  z=extract(table(net,bt,real_self,real_opp),L,true)
  z.to_parquet(outdir/f'{ck}_{name}.parquet',index=False)
  print(ck,name,flush=True)
 a=extract(table(net,ot,real_self[ei],real_opp[ei]),om,torch.tensor(origin_humans))
 c=extract(table(net,mt,real_self[ei],real_opp[ei]),mm,torch.tensor(mirrored_humans))
 comp=pd.DataFrame({'row':matching,'gap':a.gap,'reflected_fixed_file_gap':c.gap,'orig_nll':a.nll,'reflected_nll':c.nll,'orig_hit':a.hit,'reflected_hit':c.hit})
 comp.to_parquet(outdir/f'{ck}_reflection.parquet',index=False)
 fileswap=list(map(f_uci,keys))
 assert fileswap==['b1c3','g1f3','b1a3','g1h3']
 t=torch.stack([r[2] for r in opening]); e=torch.tensor([r[3] for r in opening]);o=torch.tensor([r[4] for r in opening])
 raw=table(net,t,e,o)
 op=pd.DataFrame({'move1':[r[0] for r in opening],'reply':[r[1] for r in opening],'gap':(raw[:,idx['g1f3']]-raw[:,idx['b1c3']]).numpy()})
 op.to_csv(outdir/f'{ck}_legal_openings.csv',index=False)
 del net
 if dev=='mps':torch.mps.empty_cache()
(outdir/'DONE').write_text(json.dumps({'n':len(df),'matched_reflection':len(matching),'legal_openings':len(opening),'device':dev}))
print('DONE',flush=True)
