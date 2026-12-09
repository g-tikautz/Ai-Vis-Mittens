"""Measure two corrections together, then build the offline knight story."""
import argparse
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

SQUARES = (6, 1, 21, 18)  # g1, b1, f3, c3
STRENGTH_INDEX = (2, 4)  # same 50%, 100% as the single-correction dataset
PAIRS = list(itertools.product(range(8), repeat=2))


def payload(path):
    html = path.read_text(encoding="utf-8-sig")
    match = re.search(r'<script type="application/json" id="embedded">(.+?)</script>', html, re.S)
    if not match:
        raise ValueError("Missing embedded v1 data: run p2_04_knight_explorer.py first")
    return json.loads(match[1])


def editor(rows, squares, strengths):
    def edit(t):
        flat = t.reshape(len(t), t.shape[1], 64)
        out = flat.clone()
        old = flat[rows, :, squares]
        mean_other = (flat[rows].sum(2)-old) / 63
        out[rows, :, squares] = torch.lerp(old, mean_other, strengths[:, None])
        return out.reshape_as(t)
    return edit


def measure(c, mod, net, data, ref, layers):
    device = c.device()
    bd, es, eo, legal = [t.to(device) for t in c.encode(data.fen, data.elo_self, data.elo_oppo)]
    vocab, _, _ = c.prep()
    ids = torch.tensor([vocab[mod.RIGHT], vocab[mod.LEFT]], device=device)
    assert legal[:, ids].all()
    np.testing.assert_allclose(c.forward_instrumented(net, bd, es, eo)[0][:, ids].mean(0).cpu(),
                               ref["base"], atol=1e-4)
    squares = torch.tensor(SQUARES, device=device)
    lev = torch.tensor([.50, 1.], device=device)
    n = len(data)
    result = {}
    for li, lj in itertools.combinations(range(7), 2):
        layer1, layer2 = layers[li], layers[lj]
        sum_logits = np.zeros((64, 2), dtype=np.float64)
        # One forward pass has both edits in execution order. No aggregation of single-pass outputs.
        for start in range(0,n,16):
            stop = min(start+16,n)
            nb = stop-start
            for batch_start in range(0,64,8):
                configs = torch.tensor(PAIRS[batch_start:batch_start+8],device=device)
                k = len(configs)
                rows = torch.arange(nb*k, device=device)
                a, b = configs.repeat_interleave(nb,dim=0).T
                boards, own, opp = bd[start:stop].repeat(k,1,1,1), es[start:stop].repeat(k), eo[start:stop].repeat(k)
                hooks = {layer1:editor(rows,squares[a//2],lev[a%2]),layer2:editor(rows,squares[b//2],lev[b%2])}
                logits = c.forward_instrumented(net,boards,own,opp,edit=hooks)[0][:,ids]
                sum_logits[batch_start:batch_start+k] += logits.reshape(k,nb,2).sum(1).cpu().numpy()
        result[f"{li}-{lj}"] = (sum_logits/n).round(5).tolist()
    assert len(result)==21 and all(np.isfinite(v).all() for v in result.values())
    # Adding a zero-strength second edit must recover the earlier single-edit evidence.
    rows = torch.arange(n,device=device)
    s = torch.full((n,),6,device=device)
    zero = torch.zeros(n,device=device)
    one = torch.ones(n,device=device)
    layers_active = {layers[1]:editor(rows,s,one), layers[5]:editor(rows,s,zero)}
    one_only = c.forward_instrumented(net,bd,es,eo,edit=layers_active)[0][:,ids].mean(0).cpu()
    exact_single = c.forward_instrumented(net,bd,es,eo,edit={layers[1]:editor(rows,s,one)})[0][:,ids].mean(0).cpu()
    torch.testing.assert_close(one_only,exact_single,atol=1e-6,rtol=0)
    # The v1 table and our config-batched reference can use different CUDA kernels.
    np.testing.assert_allclose(one_only,ref["layers"][layers[1]]["after"][4][6],atol=.015,rtol=0)
    # Independent unbatched-over-configurations reference for a real nonzero stack.
    direct = c.forward_instrumented(net,bd,es,eo,
        edit={layers[1]:editor(rows,s,one),layers[5]:editor(rows,s,one)})[0][:,ids].mean(0).cpu()
    np.testing.assert_allclose(direct,result["1-5"][9],atol=.015,rtol=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("knight_story.template.html"))
    parser.add_argument("--output", type=Path)
    p = parser.parse_args()
    sys.path.insert(0,str(p.phase2))
    import common as c
    import p2_04_knight_explorer as mod
    d = payload(p.phase2/"knight_explorer.html")
    n = d["cohorts"]["early"]["n"]
    net=c.load_net("blitz")
    with torch.inference_mode():
        for key,data in mod.get_cohorts(c,n):
            d["cohorts"][key]["stacks"] = measure(c,mod,net,data,d["cohorts"][key],d["layers"])
            print(key,": 1,344 measured two-layer settings verified",flush=True)
    # Only send squares a1 to h4 to the new interface. v1 retains the complete map.
    for cohort in d["cohorts"].values():
        cohort["layers"]={key:{**entry,"after":[s[:32] for s in entry["after"]]}
                           for key,entry in cohort["layers"].items() if key!="vit_embed"}
    d["layers"]=d["layers"][:7]
    d["stackSquares"]=list(SQUARES)
    d["stackStrengthIndex"]=list(STRENGTH_INDEX)
    tpl=p.template.read_text(encoding="utf-8-sig")
    assert tpl.count("__STORY_DATA__")==1
    out=p.output or p.phase2/"knight_story.html"
    out.write_text(tpl.replace("__STORY_DATA__",json.dumps(d,allow_nan=False,separators=(",",":"))),encoding="utf-8")
    print("Wrote",out,flush=True)

if __name__=="__main__":
    main()
