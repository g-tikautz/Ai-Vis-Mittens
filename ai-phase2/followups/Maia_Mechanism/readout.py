from pathlib import Path
import math
root=Path(__file__).parent
src=(root/'architecture_ablation.py').read_text()
exec(src.split('bias={}',1)[0].replace("outdir=root/'architecture'","outdir=root/'readout'"))
native_mod=mod
@contextlib.contextmanager
def mod(net,kind,i=0,param=None):
 if kind not in ('projection','finalmap'):
  with native_mod(net,kind,i,param):yield
  return
 a,b=map(chess.parse_square,param)
 if kind=='projection':
  linear=net.to_patch_embedding[0]
  original=linear.forward
  w=linear.weight.detach().clone()
  tmp=w[:,a].clone()
  if i==0: w[:,a]=(w[:,a]+w[:,b])*.5;w[:,b]=w[:,a]
  else:w[:,a]=w[:,b];w[:,b]=tmp
  linear.forward=types.MethodType(lambda m,x:F.linear(x,w,m.bias),linear)
  try:yield
  finally:linear.forward=original
 else:
  ar,ac=divmod(a,8); br,bc=divmod(b,8)
  def hook(m,args,x):
   u=x[:,:,ar,ac];v=x[:,:,br,bc];pair=(u+v)*.5
   delta=((x.sum(dim=(2,3))-u-v)/62-pair)*.5
   y=x.clone()
   r,c=(ar,ac) if i==0 else (br,bc)
   y[:,:,r,c]=x[:,:,r,c]+delta
   return y
  h=net.chess_cnn.bn_last.register_forward_hook(hook)
  try:yield
  finally:h.remove()
for ck in ('blitz','rapid'):
 net=ready_load(ck);base,ref=eval_condition(net,ck,'baseline',('base',))
 cond={}
 for a,b in [('g1','b1'),('f3','c3'),('g2','b2'),('e1','d1')]:
  cond[f'tie_projection_{a}_{b}']=('projection',0,(a,b))
 cond['swap_projection_g1_b1']=('projection',1,('g1','b1'))
 cond['finalmap_same_delta_g1']=('finalmap',0,('g1','b1'))
 cond['finalmap_same_delta_b1']=('finalmap',1,('g1','b1'))
 for k,code in cond.items():eval_condition(net,ck,k,code,ref)
 del net,ref
 if dev=='mps':torch.mps.empty_cache()
(outdir/'DONE').write_text('complete\n')
