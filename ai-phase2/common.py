"""Shared helpers for the AI-aided Phase II analysis of Maia-2.

Encoding is identical to ai-phase1/run_maia.py (Phase I): positions are mirrored so the side to
move is White, the board is encoded with maia2.utils.board_to_tensor, Elo with map_to_category,
and the policy is masked to legal moves before the softmax.

Frames: every square index in this module is a python-chess square index in the *mover frame*
(the board after mirroring when Black is to move). Square s sits at tensor[row=s//8, col=s%8],
so row 0 is the mover's back rank and col 0 is the a-file.
"""
from __future__ import annotations

import os
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent          # repo/worktree root
P2 = Path(__file__).resolve().parent                     # ai-phase2/
OUT = P2 / "results"
FIG = P2 / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
MOVES_FILE = ROOT / "non-ai-phase1" / "data" / "moves_2024-06.parquet"
MAIA_FILE = ROOT / "ai-phase1" / "data" / "moves_maia_2024-06.parquet"
MODEL_DIR = ROOT / "maia2_models"
SEED = 20261206

PIECE_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_PREP = None


def prep():
    global _PREP
    if _PREP is None:
        from maia2.inference import prepare
        _PREP = prepare()  # all_moves_dict, elo_dict, all_moves_dict_reversed
    return _PREP


def load_net(tc: str, dev=None):
    """Load a shipped Maia-2 checkpoint (sha256-validated by maia2.model.from_pretrained)."""
    from maia2 import model as maia_model
    cwd = os.getcwd()
    try:
        os.chdir(ROOT)  # from_pretrained saves/validates into ./maia2_models
        net = maia_model.from_pretrained(type=tc, device=str(dev or device()))
    finally:
        os.chdir(cwd)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def mover_board(fen: str) -> chess.Board:
    b = chess.Board(fen)
    return b.mirror() if b.turn == chess.BLACK else b


def mover_move(uci: str, fen: str) -> str:
    from maia2.utils import mirror_move
    return mirror_move(uci) if fen.split(" ")[1] == "b" else uci


def encode(fens, elo_self, elo_oppo):
    """Return board tensor (N,18,8,8), elo cats (N,), (N,), legal mask (N,V) on CPU."""
    from maia2.utils import board_to_tensor, map_to_category
    amd, ed, _ = prep()
    n = len(fens)
    boards = torch.zeros(n, 18, 8, 8)
    legal = torch.zeros(n, len(amd), dtype=torch.bool)
    es = torch.zeros(n, dtype=torch.long)
    eo = torch.zeros(n, dtype=torch.long)
    for i, (f, a, b) in enumerate(zip(fens, elo_self, elo_oppo)):
        bd = mover_board(f)
        boards[i] = board_to_tensor(bd)
        legal[i, [amd[m.uci()] for m in bd.legal_moves]] = True
        es[i] = map_to_category(int(a), ed)
        eo[i] = map_to_category(int(b), ed)
    return boards, es, eo, legal


# ----------------------------------------------------------------------------------------------
# Instrumented forward pass. Re-implements MAIA2Model.forward step by step so we can read and
# optionally modify intermediate activations. verify_instrumented() checks equality with net().
# ----------------------------------------------------------------------------------------------
LAYERS = ["input", "cnn_stem", "cnn_block1", "cnn_block2", "cnn_block3", "cnn_block4", "cnn_block5",
          "cnn_out", "vit_embed", "vit_layer1", "vit_layer2", "pooled"]


def forward_instrumented(net, boards, es, eo, capture=(), edit=None):
    """Run Maia-2 in eval mode.

    capture: iterable of layer names to return.
    edit: optional dict {layer_name: fn(tensor) -> tensor} applied after that layer.
    Returns (logits_maia, value_logit, acts_dict).
    """
    import torch.nn.functional as F
    acts = {}
    edit = edit or {}

    def hook(name, t):
        if name in edit:
            t = edit[name](t)
        if name in capture:
            acts[name] = t
        return t

    bs = boards.size(0)
    x = boards.view(bs, net.cfg.input_channels, 8, 8)
    x = hook("input", x)
    cnn = net.chess_cnn
    x = F.relu(cnn.bn1(cnn.conv1(x)))
    x = hook("cnn_stem", x)
    for i, blk in enumerate(cnn.layers):
        x = blk(x)
        x = hook(f"cnn_block{i + 1}", x)
    x = cnn.bn_last(cnn.conv_last(x))          # (B, 8 channels, 8, 8): the 8 "tokens" are channels
    x = hook("cnn_out", x)
    x = x.view(bs, x.size(1), 64)
    x = net.to_patch_embedding(x) + net.pos_embedding
    x = net.dropout(x)
    x = hook("vit_embed", x)
    elo = torch.cat((net.elo_embedding(es), net.elo_embedding(eo)), dim=1)
    tr = net.transformer
    for i, (attn, ff) in enumerate(tr.elo_layers):
        x = attn(x, elo) + x
        x = ff(x) + x
        if i == len(tr.elo_layers) - 1:
            x = tr.norm(x)
        x = hook(f"vit_layer{i + 1}", x)
    x = x.mean(dim=1)
    x = net.last_ln(x)
    x = hook("pooled", x)
    logits = net.fc_1(x)
    value = net.fc_3(net.dropout(torch.relu(net.fc_3_1(x)))).squeeze(-1)
    return logits, value, acts


def masked_probs(logits, legal):
    return logits.masked_fill(~legal, float("-inf")).softmax(-1)


def batched_policy(net, df, batch=1024, extra=None):
    """Full legal-masked policy for each row of df (columns fen, elo_self, elo_oppo).

    extra(probs, logits, legal, rows_slice) -> dict of per-row numpy arrays, optional.
    Returns dict with top1 move (mover frame index), p_top1, plus whatever extra returns.
    """
    dev = next(net.parameters()).device
    out = {"top_idx": [], "p_top": []}
    fens, a, b = df["fen"].tolist(), df["elo_self"].tolist(), df["elo_oppo"].tolist()
    with torch.no_grad():
        for s in range(0, len(fens), batch):
            bd, es, eo, lg = encode(fens[s:s + batch], a[s:s + batch], b[s:s + batch])
            bd, es, eo, lg = bd.to(dev), es.to(dev), eo.to(dev), lg.to(dev)
            logits, _, _ = forward_instrumented(net, bd, es, eo)
            pr = masked_probs(logits, lg)
            p, i = pr.max(1)
            out["top_idx"].append(i.cpu().numpy())
            out["p_top"].append(p.cpu().numpy())
            if extra is not None:
                for k, v in extra(pr, logits, lg, slice(s, s + batch)).items():
                    out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------
# Move-type helpers (mover frame vocabulary)
# ----------------------------------------------------------------------------------------------
_KNIGHT_DELTAS = {(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)}


def vocab_tables():
    """Per vocabulary index: from-square, to-square, and whether the geometry is a knight jump."""
    amd, _, rev = prep()
    V = len(amd)
    fr = np.zeros(V, int)
    to = np.zeros(V, int)
    kj = np.zeros(V, bool)
    for i in range(V):
        m = chess.Move.from_uci(rev[i])
        fr[i], to[i] = m.from_square, m.to_square
        d = (chess.square_file(m.to_square) - chess.square_file(m.from_square),
             chess.square_rank(m.to_square) - chess.square_rank(m.from_square))
        kj[i] = d in _KNIGHT_DELTAS and m.promotion is None
    return fr, to, kj


def knight_move_mask(boards):
    """(N,V) bool: vocabulary move whose from-square holds a mover knight (channel 1)."""
    fr, _, _ = vocab_tables()
    kn = boards[:, 1].reshape(boards.size(0), 64).bool()     # mover knights, mover frame
    return kn[:, torch.as_tensor(fr, device=boards.device)]


# ----------------------------------------------------------------------------------------------
# Concept labels (computed on the mover-frame board, so "mover" = White there)
# ----------------------------------------------------------------------------------------------
def concepts(fen: str) -> dict:
    b = mover_board(fen)
    me, opp = chess.WHITE, chess.BLACK
    mat = sum(PIECE_VAL[p.piece_type] * (1 if p.color == me else -1) for p in b.piece_map().values())

    def hanging(color):
        n = 0
        for sq, p in b.piece_map().items():
            if p.color != color or p.piece_type == chess.KING:
                continue
            if b.attackers(not color, sq) and not b.attackers(color, sq):
                n += 1
        return n

    ksq = b.king(me)
    zone = [s for s in chess.SQUARES if chess.square_distance(s, ksq) <= 1]
    katt = sum(len(b.attackers(opp, s)) for s in zone)
    oksq = b.king(opp)
    ozone = [s for s in chess.SQUARES if chess.square_distance(s, oksq) <= 1]
    okatt = sum(len(b.attackers(me, s)) for s in ozone)
    return {"material": mat, "hang_mover": hanging(me), "hang_opp": hanging(opp),
            "king_att_mover": katt, "king_att_opp": okatt}


def board_key(fen: str) -> str:
    """Position identity without move counters (for repeated-position leakage control)."""
    return " ".join(fen.split(" ")[:4])


def game_bootstrap(df, stat, group="game_id", n=1000, seed=SEED):
    """Percentile bootstrap over whole games. stat(sub_df) -> float or array."""
    rng = np.random.default_rng(seed)
    gids = df[group].unique()
    idx = df.groupby(group).indices
    res = []
    for _ in range(n):
        g = rng.choice(gids, size=len(gids), replace=True)
        rows = np.concatenate([idx[x] for x in g])
        res.append(stat(df.iloc[rows]))
    res = np.asarray(res)
    return np.percentile(res, 2.5, axis=0), np.percentile(res, 97.5, axis=0)


def load_moves(with_maia=True):
    m = pd.read_parquet(MOVES_FILE)
    if with_maia:
        if not MAIA_FILE.exists():
            raise FileNotFoundError(f"{MAIA_FILE} missing: run python ai-phase1/run_maia.py first")
        mm = pd.read_parquet(MAIA_FILE, columns=["game_id", "ply", "maia_move", "maia_p_top1",
                                                 "maia_p_true", "maia_rank_true", "maia_correct"])
        m = m.merge(mm, on=["game_id", "ply"], how="left", validate="one_to_one")
    return m
