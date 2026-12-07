from pathlib import Path
import math, types
import torch.nn.functional as F
root=Path(__file__).parent
# Reuse the exact original selection/encoding, not the previous model run.
exec((root/'tendencies.py').read_text().split("smoke=bool",1)[0])
outdir=root/'architecture'
outdir.mkdir(exist_ok=True)
df.drop(columns='fen').to_parquet(outdir/'cohort.parquet',index=False)
pairs=[(idx['g1f3'],idx['b1c3']),(idx['g1h3'],idx['b1a3'])]
@contextlib.contextmanager
def mod(net, kind, i=0, param=None):
 handles=[]; originals=[]
 def forward(module, fn):
  originals.append((module,module.forward))
  module.forward=types.MethodType(fn,module)
 def activate(x):
  if param=='relu':return F.relu(x)
  if param=='leaky01':return F.leaky_relu(x,0.01)
  if param=='leaky10':return F.leaky_relu(x,0.1)
  if param=='gelu':return F.gelu(x)
  if param=='silu':return F.silu(x)
  if param=='identity':return x
  raise ValueError(param)
 try:
  if kind=='head_bias':
   def h(m,inp,out):
    if param=='zero_all':return out-m.bias
    y=out.clone()
    for j,k in pairs:
     mid=(m.bias[j]+m.bias[k])/2
     y[:,j]+=mid-m.bias[j];y[:,k]+=mid-m.bias[k]
    return y
   handles.append(net.fc_1.register_forward_hook(h))
  elif kind in ('cnn','cnn_all','pre','post','cnn_stem'):
   inds=range(len(net.chess_cnn.layers)) if kind=='cnn_all' else [i]
   if kind=='cnn_stem':
    def stem(m,x):return m.bn_last(m.conv_last(m.layers(activate(m.bn1(m.conv1(x))))))
    forward(net.chess_cnn,stem)
   else:
    for j in inds:
     def block(m,x):
      r=m.bn1(m.conv1(x))
      r=F.relu(r) if kind=='post' else activate(r)
      r=m.bn2(m.conv2(m.dropout(r)))+x
      return F.relu(r) if kind=='pre' else activate(r)
     forward(net.chess_cnn.layers[j],block)
  elif kind=='gelu_swap':
   ff=net.transformer.elo_layers[i][1]
   assert sum(isinstance(m,torch.nn.GELU) for m in ff.modules())==1
   act=next(m for m in ff.modules() if isinstance(m,torch.nn.GELU))
   forward(act,lambda m,x:activate(x))
  elif kind in ('attention','ff','elo'):
   j=1 if kind=='ff' else 0
   target=net.transformer.elo_layers[i][j]
   if kind=='elo':target=target.elo_query
   handles.append(target.register_forward_hook(lambda m,inp,out:out*param))
  elif kind=='origin_blend':
   with edit(net,param,1): yield
   return
  elif kind=='swap_origins':
   def h(m,inp,x):
    y=x.clone();y[:,:,0,1]=x[:,:,0,6];y[:,:,0,6]=x[:,:,0,1];return y
   handles.append(net.chess_cnn.layers[i].register_forward_hook(h))
  elif kind!='base': raise ValueError(kind)
  yield
 finally:
  for h in handles:h.remove()
  for m,original in reversed(originals):m.forward=original
def eval_condition(net,ck,label,code,reference=None):
 t=time.monotonic(); chunks=[]; logits0=[]
 with torch.inference_mode(),mod(net,*code):
  for j in range(0,len(df),BS):
   sl=slice(j,j+BS)
   y=net(B[sl].to(dev),real_self[sl].to(dev),real_opp[sl].to(dev))[0].cpu()
   assert torch.isfinite(y).all()
   if reference is None:logits0.append(y)
   logp=y.masked_fill(~L[sl],-torch.inf).log_softmax(-1)
   pr=logp.exp(); top=logp.argmax(-1)
   r=pd.DataFrame(dict(
    gap=y[:,pairs[0][0]].numpy()-y[:,pairs[0][1]].numpy(),
    edgegap=y[:,pairs[1][0]].numpy()-y[:,pairs[1][1]].numpy(),
    nf3=(top==pairs[0][0]).numpy(),nc3=(top==pairs[0][1]).numpy(),
    night=K[sl].gather(1,top[:,None]).squeeze(1).numpy(),
    knight_mass=(pr*K[sl]).sum(-1).numpy(),
    hits=(top==true[sl]).numpy(),
    p_human=pr.gather(1,true[sl,None]).squeeze(1).numpy(),
    nll=-logp.gather(1,true[sl,None]).squeeze(1).numpy()
   ))
   if reference is not None:
    logq=reference[sl].masked_fill(~L[sl],-torch.inf).log_softmax(-1)
    r['same_top']=(logq.argmax(-1)==top).numpy()
    r['kl']=(logq.exp()*(logq-logp).masked_fill(~L[sl],0)).sum(-1).numpy()
    r['max_delta']=(y-reference[sl]).abs().max(1).values.numpy()
   chunks.append(r)
 res=pd.concat(chunks,ignore_index=True)
 res.to_parquet(outdir/f'{ck}_{label}.parquet',index=False)
 print(ck,label,round(time.monotonic()-t,1),flush=True)
 return (res,torch.cat(logits0)) if reference is None else res
bias={}
SMOKE=bool(os.getenv('ARCH_SMOKE'))
for ck in (['blitz'] if SMOKE else ['blitz','rapid']):
 net=ready_load(ck)
 head=net.fc_1
 bias[ck]={m:float(head.bias[idx[m]].detach().cpu()) for m in keys}
 base,ref=eval_condition(net,ck,'baseline',('base',))
 eq=eval_condition(net,ck,'reimplemented_relu_b3',('cnn',2,'relu'),ref)
 assert eq.max_delta.max()<1e-4,(ck,eq.max_delta.max())
 if not SMOKE:
  old=pd.read_parquet(root/f'{ck}_real.parquet')
  assert np.max(np.abs(base.gap-old.g_gap))<1e-4
  assert np.array_equal(base['nf3'],old.top_nf3)
 cond={
 'no_head_bias':('head_bias',0,'zero_all'),
 'equal_knight_biases':('head_bias',0,'equal'),
 'b3_leaky01':('cnn',2,'leaky01'),'b3_leaky10':('cnn',2,'leaky10'),
 'b3_gelu':('cnn',2,'gelu'),'b3_silu':('cnn',2,'silu'),'b3_identity':('cnn',2,'identity'),
 'b3_pre_gelu':('pre',2,'gelu'),'b3_post_gelu':('post',2,'gelu'),
 'stem_gelu':('cnn_stem',0,'gelu'),'b1_gelu':('cnn',0,'gelu'),'b5_gelu':('cnn',4,'gelu'),
 'all_blocks_gelu':('cnn_all',0,'gelu'),
 'g1_blend':('origin_blend',2,'g1'),'b1_blend':('origin_blend',2,'b1'),'swap_home_squares':('swap_origins',2),
 }
 for k in range(len(net.transformer.elo_layers)):
  cond.update({
    f'att{k+1}_half':('attention',k,.5),f'att{k+1}_off':('attention',k,0.0),
    f'ff{k+1}_off':('ff',k,0.0),f'ff{k+1}_relu':('gelu_swap',k,'relu'),
    f'elo{k+1}_off':('elo',k,0.0)})
 if SMOKE:
  cond={k:cond[k] for k in ('no_head_bias','b3_gelu','att1_off','ff1_relu','g1_blend')}
 for lbl,code in cond.items():
  x=eval_condition(net,ck,lbl,code,ref)
  if lbl in ('equal_knight_biases','no_head_bias'):
   for col,a,b in [('gap','g1f3','b1c3'),('edgegap','g1h3','b1a3')]:
    expect=bias[ck][a]-bias[ck][b]
    assert np.abs((base[col]-x[col])-expect).max()<2e-6
 del net,ref
 if dev=='mps':torch.mps.empty_cache()
(outdir/('SMOKE' if SMOKE else 'DONE')).write_text(json.dumps({'bias':bias,'n':len(df),'device':dev},indent=2))
print('SMOKE OK' if SMOKE else 'DONE',flush=True)
