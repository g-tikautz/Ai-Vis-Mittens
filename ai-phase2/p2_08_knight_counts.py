"""Exact per-position counts for every layer subset x strength x square (mover ranks 1 to 4).

The layer maps in knight_story_layers.html keep only mean logits. This script reruns the same
edit pipeline (same cohorts, blitz checkpoint, real Elo, same editor and joint passes as
p2_06_knight_layers.py) and counts, position by position:

  above    Nf3 logit > Nc3 logit (strict, as headToHead in p2_04)
  toNc3    positions where Nf3 was above Nc3 before the edit and is not after
  toNf3    positions where Nf3 was not above Nc3 before the edit and is after
  nf3Top   Nf3 is the arg-max over all LEGAL moves (illegal logits masked to -inf)
  nc3Top   Nc3 is that arg-max

Nothing is derived from averaged logits. The original story payload is not modified; the
counts go to results/knight_counts.json, and the presentation builder embeds them separately.

  .venv/Scripts/python.exe ai-phase2/p2_08_knight_counts.py --estimate   # time a few batches
  .venv/Scripts/python.exe ai-phase2/p2_08_knight_counts.py              # full run
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

FIELDS = ["above", "toNc3", "toNf3", "nf3Top", "nc3Top"]
STRENGTHS = (.5, 1.)
SIZE = 32  # a1 to h4 in the mover frame


def read_story(p):
    m = re.search(r'<script type="application/json" id="story-data">(.+?)</script>',
                  p.read_text(encoding="utf-8-sig"), re.S)
    if not m:
        raise ValueError(f"No embedded story data in {p}")
    return json.loads(m[1])


def stats(logits, legal, ids, before):
    """Per-setting counts from per-row logits shaped (k, n, V)."""
    pair = logits[..., ids]
    above = pair[..., 0] > pair[..., 1]
    top = logits.masked_fill(~legal, float("-inf")).argmax(-1)
    return torch.stack([above.sum(1),
                        (before & ~above).sum(1),
                        (~before & above).sum(1),
                        (top == ids[0]).sum(1),
                        (top == ids[1]).sum(1)], 1), pair.sum(1)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--phase2", type=Path, default=Path(__file__).resolve().parent)
    a.add_argument("--estimate", action="store_true", help="time a few batches and stop")
    a.add_argument("--configs", type=int, default=48)
    a.add_argument("--positions", type=int, default=16)
    p = a.parse_args()
    sys.path.insert(0, str(p.phase2))
    import common as c
    import p2_04_knight_explorer as prior
    from p2_05_knight_story import editor

    story = read_story(p.phase2 / "knight_story_layers.html")
    layers = story["layers"]
    combos = [(mask, sq, al) for mask in range(1, 128) for al in STRENGTHS for sq in range(SIZE)]
    dev = c.device()
    print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)
    net = c.load_net("blitz", dev)
    vocab, _, _ = c.prep()
    out = {"source": "p2_08_knight_counts.py: per-position joint passes, blitz checkpoint, seed "
                     f"{c.SEED}", "fields": FIELDS, "strengths": list(STRENGTHS), "squares": SIZE,
           "layout": "counts[mask][strengthIndex][square] = [above,toNc3,toNf3,nf3Top,nc3Top]; "
                     "mask bit j = layer j; mask 0 = unedited", "cohorts": {}, "checks": {}}
    with torch.inference_mode():
        for key, d in prior.get_cohorts(c, story["cohorts"]["early"]["n"]):
            ref = story["cohorts"][key]
            bd, es, eo, legal = [t.to(dev) for t in c.encode(d.fen, d.elo_self, d.elo_oppo)]
            ids = torch.tensor([vocab[prior.RIGHT], vocab[prior.LEFT]], device=dev)
            assert legal[:, ids].all()
            n = len(d)
            clean = c.forward_instrumented(net, bd, es, eo)[0]
            before = clean[:, ids[0]] > clean[:, ids[1]]
            base, base_sum = stats(clean[None], legal[None], ids, before[None])
            base = base[0].tolist()
            np.testing.assert_allclose(clean[:, ids].mean(0).cpu().numpy(), ref["base"], atol=1e-4, rtol=0)
            assert base[0] == ref["headToHead"] and base[3] == ref["top"][0] and base[4] == ref["top"][1], base
            print(key, "baseline", dict(zip(FIELDS, base)), "matches headToHead and top", flush=True)
            counts = np.zeros((128, 2, SIZE, 5), dtype=np.int64)
            counts[0, :, :] = base
            sums = np.zeros((128, 2, SIZE, 2), dtype=np.float64)
            sums[0, :, :] = base_sum[0].cpu().numpy()
            t0 = time.perf_counter()
            for i in range(0, len(combos), p.configs):
                cb = combos[i:i + p.configs]
                k = len(cb)
                m = torch.tensor([x[0] for x in cb], device=dev)
                s = torch.tensor([x[1] for x in cb], device=dev)
                st = torch.tensor([x[2] for x in cb], device=dev)
                selectors = [torch.where((m & (1 << j)) != 0)[0] for j in range(7)]
                acc = torch.zeros((k, 5), dtype=torch.int64, device=dev)
                accs = torch.zeros((k, 2), dtype=torch.float64, device=dev)
                for b in range(0, n, p.positions):
                    e = min(b + p.positions, n); nb = e - b
                    rs = torch.arange(nb, device=dev)
                    edits = {}
                    for j, sel in enumerate(selectors):
                        if len(sel):
                            rows = (sel[:, None] * nb + rs).flatten()
                            edits[layers[j]] = editor(rows, s[sel].repeat_interleave(nb), st[sel].repeat_interleave(nb))
                    lg = c.forward_instrumented(net, bd[b:e].repeat(k, 1, 1, 1), es[b:e].repeat(k),
                                                eo[b:e].repeat(k), edit=edits)[0].reshape(k, nb, -1)
                    cnt, sm = stats(lg, legal[b:e][None].expand(k, -1, -1), ids, before[b:e][None].expand(k, -1))
                    acc += cnt; accs += sm.double()
                acc = acc.cpu().numpy(); accs = accs.cpu().numpy()
                for r, (mask, sq, al) in enumerate(cb):
                    counts[mask, int(al == 1.), sq] = acc[r]
                    sums[mask, int(al == 1.), sq] = accs[r]
                done = i + k
                if p.estimate and done >= 4 * p.configs:
                    per = (time.perf_counter() - t0) / done
                    print(f"{key}: {done} settings in {time.perf_counter()-t0:.1f}s; "
                          f"estimate {per*len(combos)/60:.1f} min for {len(combos)} settings", flush=True)
                    break
                if done % (p.configs * 32) == 0:
                    el = time.perf_counter() - t0
                    print(f"{key}: {done}/{len(combos)} settings, {el:.0f}s, eta {el/done*(len(combos)-done):.0f}s", flush=True)
            if p.estimate:
                continue
            # Internal consistency: before/after/flip bookkeeping.
            assert (counts[..., 0] == base[0] - counts[..., 1] + counts[..., 2]).all()
            assert (counts[..., 3] + counts[..., 4] <= n).all() and (counts >= 0).all()
            # Mean logits from these per-position passes vs the published layer maps.
            means = sums / n
            maps = np.asarray(ref["layerMaps"], dtype=np.float64)
            diff = float(np.abs(means - maps).max())
            print(key, f"max |mean logit here - published layerMaps| = {diff:.2e}", flush=True)
            assert diff < .025, diff
            # Unbatched references for the guided presets and a b1 comparator.
            guided = {"g1 Block3 100%": (8, 1, 6), "b1 Block3 100%": (8, 1, 1),
                      "g1 early three 50%": (7, 0, 6), "g1 all seven 100%": (127, 1, 6),
                      "b1 all seven 100%": (127, 1, 1), "g1 Block3 50%": (8, 0, 6)}
            gchk = {}
            for name, (mask, si, sq) in guided.items():
                rows = torch.arange(n, device=dev)
                edits = {layers[j]: editor(rows, torch.full((n,), sq, device=dev),
                                           torch.full((n,), STRENGTHS[si], device=dev))
                         for j in range(7) if mask & (1 << j)}
                lg = c.forward_instrumented(net, bd, es, eo, edit=edits)[0]
                direct = stats(lg[None], legal[None], ids, before[None])[0][0].tolist()
                swept = counts[mask, si, sq].tolist()
                gchk[name] = {"direct": dict(zip(FIELDS, direct)), "sweep": dict(zip(FIELDS, swept)),
                              "equal": direct == swept}
                print(key, name, "direct", direct, "sweep", swept, "EQUAL" if direct == swept else "DIFF", flush=True)
            out["checks"][key] = {"baseline": dict(zip(FIELDS, base)), "headToHead": ref["headToHead"],
                                  "top": ref["top"], "maxMeanLogitDiffVsLayerMaps": diff, "guided": gchk,
                                  "seconds": round(time.perf_counter() - t0, 1)}
            out["cohorts"][key] = {"n": n, "base": base, "counts": counts.tolist()}
    if p.estimate:
        return
    target = p.phase2 / "results" / "knight_counts.json"
    target.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("Wrote", target, flush=True)


if __name__ == "__main__":
    main()
