from pathlib import Path
root=Path(__file__).parent
src=(root/'architecture_ablation.py').read_text()
exec(src.split('bias={}',1)[0].replace("outdir=root/'architecture'","outdir=root/'broad_spatial'"))
native_mod=mod
@contextlib.contextmanager
def mod(net,kind,i=0,param=None):
 if kind!='identical':
  with native_mod(net,kind,i,param):yield
  return
 square,alpha=param; rr,cc=divmod(chess.parse_square(square),8)
 def hook(module,args,x):
  g=x[:,:,0,6];b=x[:,:,0,1]
  pair_mean=(g+b)*.5
  rest=(x.sum(dim=(2,3))-g-b)/62
  delta=(rest-pair_mean)*alpha
  y=x.clone();y[:,:,rr,cc]=x[:,:,rr,cc]+delta
  return y
 h=net.chess_cnn.layers[i].register_forward_hook(hook)
 try:yield
 finally:h.remove()
for ck in ('blitz','rapid'):
 net=ready_load(ck)
 base,ref=eval_condition(net,ck,'baseline',('base',))
 for layer_i in range(len(net.chess_cnn.layers)):
  for sq in ('g1','b1'):
   eval_condition(net,ck,f'layer{layer_i+1}_{sq}',('identical',layer_i,(sq,.5)),ref)
 for sq in ('f3','c3','g2','b2'):
  eval_condition(net,ck,f'layer3_{sq}',('identical',2,(sq,.5)),ref)
 del net,ref
 if dev=='mps':torch.mps.empty_cache()
(outdir/'DONE').write_text('complete\n')
