"""Generate the phase-II Nf3 vs Nc3 activation-intervention explorer (blitz)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import chess
import numpy as np
import pandas as pd
import torch

LAYERS = ["cnn_stem", *(f"cnn_block{i}" for i in range(1, 6)), "cnn_out", "vit_embed"]
STRENGTHS = [0, .25, .50, .75, 1.]
RIGHT, LEFT = "g1f3", "b1c3"
NOTEWORTHY = [chess.G1, chess.B1, chess.F3, chess.C3]


def get_cohorts(c, n):
    d = pd.read_parquet(c.MOVES_FILE, columns=["fen", "game_id", "ply", "move", "elo_self", "elo_oppo", "time_control_type"])
    d = d[(d.time_control_type == "blitz") & d.ply.between(1, 9)].copy()
    def eligible(fen):
        b = c.mover_board(fen)
        return all(chess.Move.from_uci(m) in b.legal_moves for m in (RIGHT, LEFT))
    allowed = {f for f in d.fen.unique() if eligible(f)}
    d = d[d.fen.isin(allowed)].sample(frac=1, random_state=c.SEED).drop_duplicates("game_id").head(n)
    if len(d) != n or not d.game_id.is_unique:
        raise ValueError(f"Expected {n} eligible independent game samples; got {len(d)}")
    s = pd.DataFrame(dict(fen=[chess.STARTING_FEN], elo_self=[1500], elo_oppo=[1500], move=[None]))
    return [("start", s), ("early", d)]


def checks(profiles, base, size):
    assert profiles.shape == (len(STRENGTHS), size, len(base), 2)
    assert np.isfinite(profiles).all()
    np.testing.assert_array_equal(profiles[0], np.broadcast_to(base, profiles[0].shape))


def evaluate(c, net, data, cohort):
    bd, es, eo, legal = [t.to(c.device()) for t in c.encode(data.fen, data.elo_self, data.elo_oppo)]
    vocab, _, _ = c.prep()
    ids = torch.tensor([vocab[RIGHT], vocab[LEFT]], device=bd.device)
    assert legal[:, ids].all(), "Both target moves must be legal in every input"
    clean = c.forward_instrumented(net, bd, es, eo)[0]
    direct = net(bd, es, eo)[0]
    torch.testing.assert_close(clean, direct, atol=1e-4, rtol=1e-5)
    base = clean[:, ids].cpu().numpy()
    p = c.masked_probs(clean, legal)
    top = p.argmax(1).cpu().numpy()
    human = [c.mover_move(m, f) for m, f in zip(data.move, data.fen)] if cohort == "early" else None
    bgap = base[:, 0] - base[:, 1]
    draws = np.random.default_rng(c.SEED).integers(0, len(data), (500, len(data)))
    info = {"n": len(data), "base": base.mean(0).tolist(),
            "top": [int((top == j).sum()) for j in ids.cpu().numpy()],
            "headToHead": int((bgap > 0).sum()),
            "human": [human.count(RIGHT), human.count(LEFT)] if human is not None else None,
            "modelProbability": p[:, ids].mean(0).cpu().tolist(),
            "layers": {}}
    for layer in LAYERS:
        tokens = layer == "vit_embed"
        size = 8 if tokens else 64
        profiles = np.empty((len(STRENGTHS), size, len(data), 2), dtype=np.float32)
        profiles[0] = base
        # Square-major order. Each row repeats one unchanged board; only one location is edited.
        for pos in range(0, len(data), 32):
            stop = min(pos + 32, len(data))
            n = stop - pos
            for site in range(0, size, 4):
                sel = torch.arange(site, min(site + 4, size), device=bd.device)
                k = len(sel)
                picks = sel.repeat_interleave(n)
                row = torch.arange(n*k, device=bd.device)
                boards, own, opp = bd[pos:stop].repeat(k,1,1,1), es[pos:stop].repeat(k), eo[pos:stop].repeat(k)
                def edited(t, alpha):
                    if tokens:
                        out = t.clone()
                        old = t[row, picks, :]
                        mean = (t.sum(1) - old) / (size - 1)
                        out[row, picks, :] = torch.lerp(old, mean, alpha)
                        return out
                    flat = t.reshape(len(t), t.shape[1], 64)
                    out = flat.clone()
                    old = flat[row, :, picks]
                    mean = (flat.sum(2) - old) / 63
                    out[row, :, picks] = torch.lerp(old, mean, alpha)
                    return out.reshape_as(t)
                for si, alpha in enumerate(STRENGTHS[1:], 1):
                    logits = c.forward_instrumented(net, boards, own, opp, edit={layer: lambda t: edited(t, alpha)})[0]
                    profiles[si, site:site+k, pos:stop] = logits[:, ids].cpu().numpy().reshape(k,n,2)
                if layer == LAYERS[0] and pos == site == 0:
                    plain = c.forward_instrumented(net, boards, own, opp, edit={layer: lambda t: edited(t, 0.)})[0]
                    torch.testing.assert_close(plain[:,ids], clean[pos:stop, ids].repeat(k,1), atol=1e-4, rtol=1e-5)
        checks(profiles, base, size)
        delta = bgap[None, None, :] - (profiles[..., 0] - profiles[..., 1])
        entry = {"after": profiles.mean(2).round(5).tolist()}
        if not tokens and len(data) > 1:
            # One position per game: resampling these rows resamples games. Unadjusted intervals.
            ci = {}
            for square in NOTEWORTHY:
                bs = delta[:, square, draws].mean(2)
                ci[chess.square_name(square)] = np.quantile(bs, [.025,.975], axis=1).T.round(5).tolist()
            for a,b in [(chess.G1,chess.B1),(chess.F3,chess.C3)]:
                bs = (delta[:,a,draws] - delta[:,b,draws]).mean(2)
                ci[chess.square_name(a)+"-"+chess.square_name(b)] = np.quantile(bs, [.025,.975], axis=1).T.round(5).tolist()
            entry["ci"] = ci
        info["layers"][layer] = entry
        print(f"{cohort}: {layer} done", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=int, default=128)
    parser.add_argument("--phase2", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("knight_explorer.template.html"))
    args = parser.parse_args()
    if args.positions < 2:
        parser.error("--positions must be at least 2")
    sys.path.insert(0,str(args.phase2))
    import common as c
    net = c.load_net("blitz")
    with torch.inference_mode():
        out = {k:evaluate(c,net,d,k) for k,d in get_cohorts(c,args.positions)}
    payload = {"strengths":STRENGTHS,"layers":LAYERS,"cohorts":out,"seed":c.SEED}
    template = args.template.read_text(encoding="utf-8-sig")
    assert template.count("__EXPLORER_DATA__") == 1
    encoded = json.dumps(payload,separators=(",",":"),allow_nan=False)
    target = args.output or args.phase2 / "knight_explorer.html"
    target.write_text(template.replace("__EXPLORER_DATA__",encoded), encoding="utf-8")
    print(f"Verified instrumented/no-op inference; wrote {target}",flush=True)

if __name__ == "__main__":
    main()
