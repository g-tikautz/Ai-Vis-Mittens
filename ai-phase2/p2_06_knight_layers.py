"""Measure every spatial-CNN layer subset on the mover half-board."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch


def read_story(p):
    html=p.read_text(encoding="utf-8-sig")
    m=re.search(r'<script type="application/json" id="story-data">(.+?)</script>',html,re.S)
    if not m:
        raise ValueError(f"No embedded story data in {p}")
    return json.loads(m[1])


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--phase2",type=Path,default=Path(__file__).resolve().parent)
    a.add_argument("--output",type=Path)
    a.add_argument("--template",type=Path)
    a.add_argument("--html",type=Path)
    p=a.parse_args()
    sys.path.insert(0,str(p.phase2))
    import common as c
    import p2_04_knight_explorer as prior
    from p2_05_knight_story import editor

    story=read_story(p.phase2/"knight_story.html")
    size=32
    # Mask 0 and one-layer masks reuse the proven previous sweep; all others are joint model runs.
    combos=[(mask,sq,alpha) for mask in range(1,128) if mask.bit_count()>1
            for alpha in (.5,1.) for sq in range(size)]
    dev=c.device()
    net=c.load_net("blitz",dev)
    with torch.inference_mode():
        for key,d in prior.get_cohorts(c,story["cohorts"]["early"]["n"]):
            ref=story["cohorts"][key]
            bd,es,eo,legal=[t.to(dev) for t in c.encode(d.fen,d.elo_self,d.elo_oppo)]
            vocab,_,_=c.prep()
            ids=torch.tensor([vocab[prior.RIGHT],vocab[prior.LEFT]],device=dev)
            assert legal[:,ids].all()
            base=c.forward_instrumented(net,bd,es,eo)[0][:,ids].mean(0).cpu().numpy()
            np.testing.assert_allclose(base,ref["base"],atol=1e-4,rtol=0)
            sums=np.zeros((len(combos),2),dtype=np.float64)
            for i in range(0,len(combos),48):
                cb=combos[i:i+48]
                k=len(cb)
                m=torch.tensor([x[0] for x in cb],device=dev)
                s=torch.tensor([x[1] for x in cb],device=dev)
                strength=torch.tensor([x[2] for x in cb],device=dev)
                selectors=[torch.where((m & (1<<j))!=0)[0] for j in range(7)]
                for b in range(0,len(d),8):
                    bre=min(b+8,len(d)); n=bre-b
                    rs=torch.arange(n,device=dev)
                    bds,ess,eos=bd[b:bre].repeat(k,1,1,1),es[b:bre].repeat(k),eo[b:bre].repeat(k)
                    edits={}
                    for j,selected in enumerate(selectors):
                        if len(selected):
                            rows=(selected[:,None]*n+rs).flatten()
                            edits[story["layers"][j]]=editor(rows,s[selected].repeat_interleave(n),strength[selected].repeat_interleave(n))
                    logits=c.forward_instrumented(net,bds,ess,eos,edit=edits)[0][:,ids]
                    sums[i:i+k]+=logits.reshape(k,n,2).sum(1).cpu().numpy()
                if i%1536==0:
                    print(key, f"{i+k}/{len(combos)} new settings",flush=True)
            out=np.empty((128,2,32,2),dtype=np.float64)
            out[0]=base
            for j,l in enumerate(story["layers"]):
                out[1<<j]=np.asarray([ref["layers"][l]["after"][2],ref["layers"][l]["after"][4]])
            for i,(mask,sq,alpha) in enumerate(combos):
                out[mask,int(alpha==1.),sq]=sums[i]/len(d)
            assert np.isfinite(out).all()
            # Prior two-layer sweep is independent. Check three overlapping measured settings.
            for a,b,s,i in [(1,5,6,1),(0,6,1,0),(2,3,21,1)]:
                q=2*story["stackSquares"].index(s)+i
                np.testing.assert_allclose(out[(1<<a)|(1<<b),i,s],ref["stacks"][f"{a}-{b}"][q*8+q],atol=.025,rtol=0)
            # All seven: explicit non-vectorized-over-configurations forward pass.
            rows=torch.arange(len(d),device=dev)
            s=torch.full((len(d),),6,device=dev)
            strength=torch.full((len(d),),.5,device=dev)
            edits={l:editor(rows,s,strength) for l in story["layers"]}
            direct=c.forward_instrumented(net,bd,es,eo,edit=edits)[0][:,ids].mean(0).cpu()
            np.testing.assert_allclose(out[127,0,6],direct,atol=.025,rtol=0)
            ref["layerMaps"]=out.round(5).tolist()
            ref.pop("stacks",None)
            print(key,"verified all 128 toggle states × 2 strengths × 32 squares",flush=True)
    target=p.output or p.phase2/"knight_layer_maps.json"
    encoded=json.dumps(story,allow_nan=False,separators=(",",":"))
    target.write_text(encoded,encoding="utf-8")
    template=(p.template or p.phase2/"knight_story_layers.template.html").read_text(encoding="utf-8-sig")
    assert template.count("__STORY_DATA__")==1
    html=p.html or p.phase2/"knight_story_layers.html"
    html.write_text(template.replace("__STORY_DATA__",encoded),encoding="utf-8")
    print("Wrote",target,"and",html,flush=True)

if __name__=="__main__":
    main()
