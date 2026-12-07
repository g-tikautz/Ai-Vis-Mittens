from pathlib import Path
import torch.nn.functional as F
root=Path(__file__).parent
# Import the data setup and ablation functions, but do not rerun its job.
src=(root/'architecture_ablation.py').read_text()
exec(src.split('bias={}',1)[0].replace("outdir=root/'architecture'","outdir=root/'transport'"))
# 2x2 transport: intrinsic vector or spatial address? Same board and model.
def transport(net,i,mode,squares):
 a,b=map(chess.parse_square,squares)
 ra,ca=divmod(a,8);rb,cb=divmod(b,8)
 def hook(module,args,x):
  y=x.clone();u=x[:,:,ra,ca];v=x[:,:,rb,cb]
  if mode=='swap': y[:,:,ra,ca]=v;y[:,:,rb,cb]=u
  if mode=='average': y[:,:,ra,ca]=(u+v)/2;y[:,:,rb,cb]=(u+v)/2
  if mode=='a_to_b':y[:,:,rb,cb]=u
  if mode=='b_to_a':y[:,:,ra,ca]=v
  return y
 return net.chess_cnn.layers[i].register_forward_hook(hook)
for ck in ('blitz','rapid'):
 net=ready_load(ck); records=[]
 edits=[('baseline',None,None,None)]
 edits += [(f'b3_{mode}',2,mode,('g1','b1')) for mode in ('swap','average','a_to_b','b_to_a')]
 edits += [(f'b3_control_{pair[0]}_{pair[1]}',2,'swap',pair) for pair in [('f3','c3'),('g2','b2'),('e1','d1'),('h1','a1')]]
 edits += [(f'block{i+1}_swap',i,'swap',('g1','b1')) for i in [0,1,3,4]]
 for name,i,mode,sq in edits:
  h=transport(net,i,mode,sq) if i is not None else None
  rows=[]
  try:
   with torch.inference_mode():
    for j in range(0,len(df),BS):
     sl=slice(j,j+BS)
     y=net(B[sl].to(dev),real_self[sl].to(dev),real_opp[sl].to(dev))[0].cpu()
     z=y.masked_fill(~L[sl],-torch.inf).log_softmax(-1)
     top=z.argmax(-1)
     rows.append(pd.DataFrame({**{k:y[:,idx[k]].numpy() for k in keys},
      'top_nf3':(top==idx['g1f3']).numpy(),'top_nc3':(top==idx['b1c3']).numpy(),
      'top':top.numpy(),'hit':(top==true[sl]).numpy(),
      'nll':-z.gather(1,true[sl,None]).squeeze(1).numpy()}))
  finally:
   if h:h.remove()
  data=pd.concat(rows,ignore_index=True); data.to_parquet(outdir/f'{ck}_{name}.parquet',index=False)
  print(ck,name,flush=True)
 with torch.inference_mode():
  # Legal opening-counterfactuals; experimental, not claims about human move rates.
  row=[]
  for san in ('e4','d4','c4','Nf3','Nc3','g3','b3','h3','a3','e3','d3','f4','b4','g4'):
   q=chess.Board();q.push_san(san)
   t,e,o,l=inference.preprocessing(q.fen(),1500,1500,buckets,moves)
   if not all(l[idx[k]] for k in keys):continue
   y=net(t[None].to(dev),torch.tensor([e],device=dev),torch.tensor([o],device=dev))[0].cpu()[0]
   row.append({'previous_white_move':san,'center_gap':float(y[idx['g1f3']]-y[idx['b1c3']]),'edge_gap':float(y[idx['g1h3']]-y[idx['b1a3']])})
  pd.DataFrame(row).to_csv(outdir/f'{ck}_opening_context.csv',index=False)
 del net
 if dev=='mps':torch.mps.empty_cache()
(outdir/'DONE').write_text('complete\n')
