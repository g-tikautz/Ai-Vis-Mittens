"""Smoke tests: orientation, instrumented forward == untouched net(), agreement with the official
maia2 inference function and with the Phase I prediction file.
Run: .venv/Scripts/python.exe ai-phase2/p2_00_smoke.py [n_positions]
"""
import json
import sys

import chess
import numpy as np
import torch

import common as C

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
res = {"n_per_tc": N}

# 1) orientation of the encoding --------------------------------------------------------------
from maia2.utils import board_to_tensor, mirror_move
t0 = board_to_tensor(C.mover_board(chess.STARTING_FEN))
assert t0[1, 0, 1] == 1 and t0[1, 0, 6] == 1, "mover knights should be on b1/g1 (row 0)"
assert t0[7, 7, 1] == 1 and t0[7, 7, 6] == 1, "opponent knights should be on b8/g8 (row 7)"
fen_b = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"   # after 1.e4, Black to move
t1 = board_to_tensor(C.mover_board(fen_b))
assert t1[6, 4, 4] == 1, "White's e4 pawn must appear as an opponent pawn on e5 in the mover frame"
assert t1[1, 0, 6] == 1 and t1[12].min() == 1, "Black's g8 knight -> mover g1; turn plane = 1"
assert mirror_move("g8f6") == "g1f3"
res["orientation"] = "ok"

# 2) instrumented == untouched on a random game-grouped sample --------------------------------
m = C.load_moves(with_maia=C.MAIA_FILE.exists())
m = m[~m["forced"]]
rng = np.random.default_rng(C.SEED)
dev = C.device()
amd, ed, rev = C.prep()
for tc in ("blitz", "rapid"):
    net = C.load_net(tc, dev)
    sub = m[m["time_control_type"] == tc]
    gids = rng.choice(sub["game_id"].unique(), 400, replace=False)
    sub = sub[sub["game_id"].isin(gids)]
    sub = sub.sample(min(N, len(sub)), random_state=C.SEED).reset_index(drop=True)
    bd, es, eo, lg = [x.to(dev) for x in C.encode(sub["fen"], sub["elo_self"], sub["elo_oppo"])]
    with torch.no_grad():
        l_ref, _, v_ref = net(bd, es, eo)
        l_ins, v_ins, acts = C.forward_instrumented(net, bd, es, eo, capture=C.LAYERS,
                                                    edit={"cnn_out": lambda t: t.clone()})
    p_ref, p_ins = C.masked_probs(l_ref, lg), C.masked_probs(l_ins, lg)
    top_ref, top_ins = p_ref.argmax(1), p_ins.argmax(1)
    r = {"n": len(sub), "n_games": int(sub["game_id"].nunique()),
         "max_abs_logit_diff": float((l_ref - l_ins).abs().max()),
         "max_abs_value_diff": float((v_ref - v_ins).abs().max()),
         "top1_legal_agree": float((top_ref == top_ins).float().mean()),
         "max_abs_prob_diff": float((p_ref - p_ins).abs().max()),
         "top1_is_legal": float(lg.gather(1, top_ins[:, None]).float().mean()),
         "act_shapes": {k: list(v.shape[1:]) for k, v in acts.items()}}
    # official maia2.inference.inference_each on 25 positions
    from maia2.inference import inference_each
    agree = 0
    for i in range(25):
        probs, _ = inference_each(net, C.prep(), sub["fen"][i], int(sub["elo_self"][i]), int(sub["elo_oppo"][i]))
        best = max(probs, key=probs.get)
        mine = rev[int(top_ins[i])]
        mine = mirror_move(mine) if sub["fen"][i].split(" ")[1] == "b" else mine
        agree += best == mine
    r["official_inference_each_agree_25"] = agree / 25
    # Phase I file
    if "maia_move" in sub:
        mine = [mirror_move(rev[int(k)]) if f.split(" ")[1] == "b" else rev[int(k)]
                for k, f in zip(top_ins.cpu().numpy(), sub["fen"])]
        r["phase1_file_top1_agree"] = float(np.mean(np.array(mine) == sub["maia_move"].to_numpy()))
        r["phase1_file_max_abs_p_top1_diff"] = float(np.abs(p_ins.max(1).values.cpu().numpy() - sub["maia_p_top1"].to_numpy()).max())
    res[tc] = r
    print(tc, json.dumps(r, indent=1))
    assert r["max_abs_logit_diff"] < 1e-4 and r["top1_legal_agree"] == 1.0

(C.OUT / "smoke.json").write_text(json.dumps(res, indent=1))
print("SMOKE OK ->", C.OUT / "smoke.json")
