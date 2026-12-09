"""Per-layer strengths (0/25/50/75/100%) for the presentation explorer: exact counts and mean logits.

Same pipeline as p2_08_knight_counts.py (cohorts, blitz checkpoint, real Elo, editor, one joint
forward pass per configuration), but each of the seven CNN layers gets its own strength.

The full grid is 5^7 - 1 = 78,124 configurations x 32 squares (about 2.5M settings per cohort, about
3.5 h on the RTX 5070 Ti, and a payload far too large for a standalone HTML file). The measured
design is instead:
  A. every configuration with 1 to 3 edited layers, each at any of 25/50/75/100%   (2,604)
  B. every subset of 4 to 7 layers at one shared strength                            (256)
  C. three mixed presets with 4 or more layers at different strengths                (3)
Anything else is not measured, and the page says so instead of showing a substitute.

Counted per position (nothing derived from averaged logits):
  above   Nf3 logit > Nc3 logit          toNc3   was above before the edit, not after
  nf3Top  Nf3 is the arg-max over legal moves (illegal moves masked to -inf)
  nc3Top  Nc3 is that arg-max
toNf3 is not stored: it equals above - base + toNc3 (asserted for every setting).

  .venv/Scripts/python.exe ai-phase2/p2_09_knight_mixed.py --estimate
  .venv/Scripts/python.exe ai-phase2/p2_09_knight_mixed.py
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from p2_08_knight_counts import read_story, stats

STRENGTHS = (0., .25, .5, .75, 1.)
SIZE = 32
PRESETS = {"ramp-in": (1, 2, 3, 4, 0, 0, 0), "ramp-out": (4, 3, 2, 1, 0, 0, 0),
           "b3-plus-quarter": (1, 1, 1, 4, 1, 1, 1)}
FIELDS = ["above", "toNc3", "nf3Top", "nc3Top", "nf3Mean1000", "nc3Mean1000"]


def code(digits):
    return sum(d * 5 ** j for j, d in enumerate(digits))


def design():
    out = set()
    for k in (1, 2, 3):
        for layers in itertools.combinations(range(7), k):
            for ss in itertools.product(range(1, 5), repeat=k):
                d = [0] * 7
                for l, s in zip(layers, ss):
                    d[l] = s
                out.add(tuple(d))
    for k in (4, 5, 6, 7):
        for layers in itertools.combinations(range(7), k):
            for s in range(1, 5):
                out.add(tuple(s if j in layers else 0 for j in range(7)))
    out.update(PRESETS.values())
    return sorted(out, key=code)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--phase2", type=Path, default=Path(__file__).resolve().parent)
    a.add_argument("--estimate", action="store_true")
    a.add_argument("--configs", type=int, default=48)
    a.add_argument("--positions", type=int, default=16)
    p = a.parse_args()
    sys.path.insert(0, str(p.phase2))
    import common as c
    import p2_04_knight_explorer as prior
    from p2_05_knight_story import editor

    story = read_story(p.phase2 / "knight_story_layers.html")
    v2 = json.loads((p.phase2 / "results" / "knight_counts.json").read_text(encoding="utf-8"))
    layers = story["layers"]
    configs = design()
    assert len(configs) == 2863, len(configs)
    combos = [(ci, sq) for ci in range(len(configs)) for sq in range(SIZE)]
    full = (5 ** 7 - 1) * SIZE
    dev = c.device()
    print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)
    net = c.load_net("blitz", dev)
    vocab, _, _ = c.prep()
    digits = torch.tensor(configs, device=dev)                    # (C, 7) strength indices
    strength = torch.tensor(STRENGTHS, device=dev)[digits]         # (C, 7)
    out = {"source": f"p2_09_knight_mixed.py: per-position joint passes, blitz checkpoint, seed {c.SEED}",
           "strengths": list(STRENGTHS), "layers": layers, "squares": SIZE, "fields": FIELDS,
           "design": "A: 1-3 edited layers at any strengths; B: 4-7 layers at one shared strength; "
                     "C: mixed presets. code = sum(strengthIndex[j] * 5**j)",
           "presets": {k: list(v) for k, v in PRESETS.items()},
           "codes": [code(d) for d in configs],
           "layout": "data[(configIndex*32+square)*6 + field]; toNf3 = above - base[0] + toNc3",
           "cohorts": {}, "checks": {}}
    with torch.inference_mode():
        for key, d in prior.get_cohorts(c, story["cohorts"]["early"]["n"]):
            ref = story["cohorts"][key]
            bd, es, eo, legal = [t.to(dev) for t in c.encode(d.fen, d.elo_self, d.elo_oppo)]
            ids = torch.tensor([vocab[prior.RIGHT], vocab[prior.LEFT]], device=dev)
            n = len(d)
            clean = c.forward_instrumented(net, bd, es, eo)[0]
            before = clean[:, ids[0]] > clean[:, ids[1]]
            base = stats(clean[None], legal[None], ids, before[None])[0][0].tolist()
            assert base[0] == ref["headToHead"] and base[3:5] == ref["top"], base
            cnt = np.zeros((len(configs), SIZE, 5), dtype=np.int64)
            sums = np.zeros((len(configs), SIZE, 2), dtype=np.float64)
            t0 = time.perf_counter()
            for i in range(0, len(combos), p.configs):
                cb = combos[i:i + p.configs]
                k = len(cb)
                cidx = torch.tensor([x[0] for x in cb], device=dev)
                s = torch.tensor([x[1] for x in cb], device=dev)
                st = strength[cidx]                                   # (k, 7)
                acc = torch.zeros((k, 5), dtype=torch.int64, device=dev)
                accs = torch.zeros((k, 2), dtype=torch.float64, device=dev)
                for b in range(0, n, p.positions):
                    e = min(b + p.positions, n); nb = e - b
                    rs = torch.arange(nb, device=dev)
                    edits = {}
                    for j in range(7):
                        sel = torch.where(st[:, j] > 0)[0]
                        if len(sel):
                            rows = (sel[:, None] * nb + rs).flatten()
                            edits[layers[j]] = editor(rows, s[sel].repeat_interleave(nb),
                                                      st[sel, j].repeat_interleave(nb))
                    lg = c.forward_instrumented(net, bd[b:e].repeat(k, 1, 1, 1), es[b:e].repeat(k),
                                                eo[b:e].repeat(k), edit=edits)[0].reshape(k, nb, -1)
                    ct, sm = stats(lg, legal[b:e][None].expand(k, -1, -1), ids, before[b:e][None].expand(k, -1))
                    acc += ct; accs += sm.double()
                acc = acc.cpu().numpy(); accs = accs.cpu().numpy()
                for r, (ci, sq) in enumerate(cb):
                    cnt[ci, sq] = acc[r]; sums[ci, sq] = accs[r]
                done = i + k
                if p.estimate and done >= 8 * p.configs:
                    per = (time.perf_counter() - t0) / done
                    print(f"{key}: {per*1e3:.2f} ms/setting; design {len(combos):,} settings = "
                          f"{per*len(combos)/60:.1f} min; full 5^7 grid {full:,} settings = {per*full/3600:.1f} h",
                          flush=True)
                    break
                if done % (p.configs * 200) == 0:
                    el = time.perf_counter() - t0
                    print(f"{key}: {done:,}/{len(combos):,}, {el:.0f}s, eta {el/done*(len(combos)-done):.0f}s", flush=True)
            if p.estimate:
                continue
            secs = round(time.perf_counter() - t0, 1)
            assert (cnt[..., 0] == base[0] - cnt[..., 1] + cnt[..., 2]).all()
            means = sums / n
            # Overlap 1: uniform 50% / 100% subsets equal the v2 counts and the published layer maps.
            v2c = v2["cohorts"][key]["counts"]
            cmap = {code(dd): i for i, dd in enumerate(configs)}
            maps = ref["layerMaps"]
            eq, dmap = 0, 0.
            for mask in range(1, 128):
                for si, sidx in ((0, 2), (1, 4)):
                    i = cmap[code([sidx if mask >> j & 1 else 0 for j in range(7)])]
                    assert cnt[i].tolist() == v2c[mask][si], (key, mask, si)
                    eq += 1
                    dmap = max(dmap, float(np.abs(means[i] - np.asarray(maps[mask][si])).max()))
            # Overlap 2: single layers at 25/50/75/100% vs the published single-layer sweep.
            dsingle = 0.
            for j in range(7):
                for sidx in range(1, 5):
                    i = cmap[code([sidx if jj == j else 0 for jj in range(7)])]
                    dsingle = max(dsingle, float(np.abs(means[i] - np.asarray(ref["layers"][layers[j]]["after"][sidx])).max()))
            print(key, f"{eq} uniform settings equal v2 counts; mean diff vs layerMaps {dmap:.2e}, "
                       f"vs single-layer sweep {dsingle:.2e}; {secs}s", flush=True)
            assert dmap < .025 and dsingle < .025
            # Unbatched direct passes for the guided cases.
            guided = {"g1 Block3 100%": ((0, 0, 0, 4, 0, 0, 0), 6), "b1 Block3 100%": ((0, 0, 0, 4, 0, 0, 0), 1),
                      "g1 Block3 100% + Stem 25%": ((1, 0, 0, 4, 0, 0, 0), 6),
                      "g1 Stem 75% + Block2 25% + Last 50%": ((3, 0, 1, 0, 0, 0, 2), 6),
                      "g1 Block3 75%": ((0, 0, 0, 3, 0, 0, 0), 6)}
            guided.update({f"g1 {k}": (v, 6) for k, v in PRESETS.items()})
            guided["b1 b3-plus-quarter"] = (PRESETS["b3-plus-quarter"], 1)
            gchk = {}
            rows = torch.arange(n, device=dev)
            for name, (dd, sq) in guided.items():
                edits = {layers[j]: editor(rows, torch.full((n,), sq, device=dev),
                                           torch.full((n,), STRENGTHS[dd[j]], device=dev))
                         for j in range(7) if dd[j]}
                lg = c.forward_instrumented(net, bd, es, eo, edit=edits)[0]
                direct = stats(lg[None], legal[None], ids, before[None])[0][0].tolist()
                swept = cnt[cmap[code(dd)], sq].tolist()
                gchk[name] = {"direct": direct, "sweep": swept, "equal": direct == swept}
                print(key, name, direct, "EQUAL" if direct == swept else f"DIFF sweep {swept}", flush=True)
            flat = np.concatenate([cnt[..., [0, 1, 3, 4]], np.rint(means * 1000).astype(np.int64)], -1)
            out["cohorts"][key] = {"n": n, "base": base, "data": flat.reshape(-1).tolist()}
            out["checks"][key] = {"uniformEqualV2": eq, "maxMeanDiffLayerMaps": dmap,
                                  "maxMeanDiffSingleLayer": dsingle, "guided": gchk, "seconds": secs}
    if p.estimate:
        return
    target = p.phase2 / "results" / "knight_mixed.json"
    target.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("Wrote", target, f"{target.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
