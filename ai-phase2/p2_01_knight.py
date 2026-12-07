"""Analysis 1: does Maia-2 over-predict knight moves in the opening, relative to human choices?

Positions: all non-forced positions with ply 0..23 from the Phase I dataset (10,000 Lichess games,
June 2024). Each game is scored with the checkpoint matching its time control, as in Phase I.
Run: .venv/Scripts/python.exe ai-phase2/p2_01_knight.py
Outputs: results/knight_positions.parquet, results/knight_*.csv, figures/fig1_knight_excess_by_ply.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import chess
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import common as C

B = 1000
rng = np.random.default_rng(C.SEED)
amd, ed, rev = C.prep()
fr, to, kj = C.vocab_tables()

m = C.load_moves(with_maia=True)
op = m[(m["ply"] <= 23) & (~m["forced"])].reset_index(drop=True)
print("opening non-forced positions:", len(op), "games:", op["game_id"].nunique())

cache = C.OUT / "knight_positions.parquet"
if cache.exists():
    op = pd.read_parquet(cache)
else:
    parts = []
    for tc in ("blitz", "rapid"):
        net = C.load_net(tc)
        sub = op[op["time_control_type"] == tc].reset_index(drop=True)
        true_idx = np.array([amd[C.mover_move(mv, f)] for mv, f in zip(sub["move"], sub["fen"])])

        def extra(pr, logits, lg, sl):
            bd = None
            # knight moves: legal moves whose from-square holds a mover knight
            fens = sub["fen"].iloc[sl]
            kn = torch.zeros_like(lg)
            for i, f in enumerate(fens):
                b = C.mover_board(f)
                for mv in b.legal_moves:
                    if b.piece_type_at(mv.from_square) == chess.KNIGHT:
                        kn[i, amd[mv.uci()]] = True
            t = torch.as_tensor(true_idx[sl], device=pr.device)
            return {"knight_mass": (pr * kn).sum(1).cpu().numpy(),
                    "n_legal_knight": kn.sum(1).cpu().numpy(),
                    "top_is_knight": kn.gather(1, pr.argmax(1, keepdim=True)).squeeze(1).cpu().numpy(),
                    "p_human": pr.gather(1, t[:, None]).squeeze(1).cpu().numpy()}

        r = C.batched_policy(net, sub, extra=extra)
        sub["p2_top_move"] = [C.mover_move(rev[i], f) for i, f in zip(r["top_idx"], sub["fen"])]  # mirror back
        for k in ("knight_mass", "n_legal_knight", "top_is_knight", "p_human"):
            sub[k] = r[k]
        sub["p_top"] = r["p_top"]
        parts.append(sub)
    op = pd.concat(parts, ignore_index=True)
    op["human_knight"] = op["piece"].eq("N")
    op["knight_legal"] = op["n_legal_knight"] > 0
    op["correct"] = op["p2_top_move"].eq(op["move"])
    op.to_parquet(cache, index=False)

agree = float((op["p2_top_move"] == op["maia_move"]).mean())
print("agreement of this pass with Phase I maia_move:", agree)

op["ply_band"] = pd.cut(op["ply"], [-1, 0, 9, 23], labels=["0", "1-9", "10-23"]).astype(str)
elo_edges = [0, 1200, 1400, 1600, 1800, 2000, 9999]
elo_lab = ["<1200", "1200-1399", "1400-1599", "1600-1799", "1800-1999", ">=2000"]
op["elo_grp"] = pd.cut(op["elo_self"], elo_edges, right=False, labels=elo_lab).astype(str)

# ---------------------------------------------------------------------------------------------
# Game-cluster bootstrap for ratio statistics: per-game sums, multinomial game weights.
# ---------------------------------------------------------------------------------------------
gid_codes, gids = pd.factorize(op["game_id"])
G = len(gids)
W = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(np.float32)   # (B, G)


def gsum(mask, col):
    v = np.where(mask, op[col].to_numpy(dtype=float) if col else 1.0, 0.0)
    return np.bincount(gid_codes, weights=v, minlength=G)


def ratio(mask, num, den=None):
    n, d = gsum(mask, num), gsum(mask, den)
    est = n.sum() / d.sum()
    bs = (W @ n) / (W @ d)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), bs


def summarize(mask, label):
    mk = mask & op["knight_legal"].to_numpy()
    n_opp = int(mk.sum())
    out = {"cohort": label, "n_positions": int(mask.sum()), "n_opportunities": n_opp,
           "n_games": int(op.loc[mk, "game_id"].nunique()),
           "human_knight_count": int(op.loc[mk, "human_knight"].sum()),
           "maia_top1_knight_count": int(op.loc[mk, "top_is_knight"].sum())}
    for name, col in [("human_knight_rate", "human_knight"), ("maia_top1_knight_rate", "top_is_knight"),
                      ("maia_knight_mass", "knight_mass"), ("top1_accuracy", "correct")]:
        e, lo, hi, _ = ratio(mk, col)
        out[name], out[name + "_lo"], out[name + "_hi"] = e, lo, hi
    op["_d1"] = op["top_is_knight"].astype(float) - op["human_knight"].astype(float)
    op["_d2"] = op["knight_mass"] - op["human_knight"].astype(float)
    for name, col in [("excess_top1_pp", "_d1"), ("excess_mass_pp", "_d2")]:
        e, lo, hi, _ = ratio(mk, col)
        out[name], out[name + "_lo"], out[name + "_hi"] = 100 * e, 100 * lo, 100 * hi
    return out


rows = []
for tc in ("all", "blitz", "rapid"):
    tcm = np.ones(len(op), bool) if tc == "all" else (op["time_control_type"] == tc).to_numpy()
    for band in ("0", "1-9", "10-23"):
        rows.append({"tc": tc, **summarize(tcm & (op["ply_band"] == band).to_numpy(), f"ply {band}")})
    rows.append({"tc": tc, **summarize(tcm & (op["ply"] >= 1).to_numpy(), "ply 1-23 (ply 0 excluded)")})
    rows.append({"tc": tc, **summarize(tcm & (op["ply"] >= 2).to_numpy(), "ply 2-23 (plies 0-1 excluded)")})
    rows.append({"tc": tc, **summarize(tcm & (op["ply"] >= 4).to_numpy(), "ply 4-23 (plies 0-3 excluded)")})
    rows.append({"tc": tc, **summarize(tcm & (op["ply"] >= 10).to_numpy(), "ply 10-23 (plies 0-9 excluded)")})
main = pd.DataFrame(rows)
main.to_csv(C.OUT / "knight_by_plyband.csv", index=False)
print(main[["tc", "cohort", "n_opportunities", "human_knight_rate", "maia_top1_knight_rate",
            "maia_knight_mass", "excess_top1_pp", "excess_top1_pp_lo", "excess_top1_pp_hi",
            "excess_mass_pp", "excess_mass_pp_lo", "excess_mass_pp_hi", "top1_accuracy"]].round(3).to_string())

# rating control: per Elo group x ply band, plus Elo-standardised excess per ply band
rows = []
for band in ("0", "1-9", "10-23"):
    for eg in elo_lab:
        mk = ((op["ply_band"] == band) & (op["elo_grp"] == eg)).to_numpy()
        if mk.sum() < 50:
            continue
        rows.append({"ply_band": band, "elo_grp": eg, **summarize(mk, f"{band}/{eg}")})
elo_t = pd.DataFrame(rows)
elo_t.to_csv(C.OUT / "knight_by_plyband_elo.csv", index=False)

# Elo-standardised excess: weight each Elo group's excess by the pooled share of opportunities
w_elo = op[op["knight_legal"]]["elo_grp"].value_counts(normalize=True)
std_rows = []
for band in ("0", "1-9", "10-23"):
    est, bs = 0.0, np.zeros(B)
    for eg in elo_lab:
        mk = ((op["ply_band"] == band) & (op["elo_grp"] == eg) & op["knight_legal"]).to_numpy()
        e, _, _, b = ratio(mk, "_d1")
        est += w_elo[eg] * e
        bs += w_elo[eg] * b
    std_rows.append({"ply_band": band, "elo_std_excess_top1_pp": 100 * est,
                     "lo": 100 * np.percentile(bs, 2.5), "hi": 100 * np.percentile(bs, 97.5)})
std_t = pd.DataFrame(std_rows)
std_t.to_csv(C.OUT / "knight_elo_standardised.csv", index=False)
print(std_t.round(2).to_string())

# per-ply curve
rows = []
for tc in ("blitz", "rapid"):
    for p in range(24):
        mk = ((op["ply"] == p) & (op["time_control_type"] == tc) & op["knight_legal"]).to_numpy()
        e1, l1, h1, _ = ratio(mk, "_d1")
        e2, l2, h2, _ = ratio(mk, "_d2")
        rows.append({"tc": tc, "ply": p, "n": int(mk.sum()), "excess_top1_pp": 100 * e1, "lo1": 100 * l1,
                     "hi1": 100 * h1, "excess_mass_pp": 100 * e2, "lo2": 100 * l2, "hi2": 100 * h2,
                     "human_knight_rate": op.loc[mk, "human_knight"].mean(),
                     "maia_top1_knight_rate": op.loc[mk, "top_is_knight"].mean()})
ply_t = pd.DataFrame(rows)
ply_t.to_csv(C.OUT / "knight_by_ply.csv", index=False)

# miss composition: among misses, how often Maia says knight and the human played a non-knight?
mis = op[~op["correct"] & op["knight_legal"]]
comp = (mis.assign(kind=np.select([mis["top_is_knight"] & ~mis["human_knight"],
                                   ~mis["top_is_knight"] & mis["human_knight"]],
                                  ["maia N / human non-N", "maia non-N / human N"], "other"))
        .groupby(["ply_band", "kind"]).size().unstack(fill_value=0))
comp.to_csv(C.OUT / "knight_miss_composition.csv")
print(comp)
first = op[op["ply"] == 0].groupby("elo_grp").agg(n=("move", "size"), human_e4=("move", lambda s: (s == "e2e4").mean()),
                                                  human_Nf3=("move", lambda s: (s == "g1f3").mean()),
                                                  maia_Nf3=("p2_top_move", lambda s: (s == "g1f3").mean()),
                                                  p_human_mean=("p_human", "mean"))
first.to_csv(C.OUT / "knight_ply0_by_elo.csv")
print(first)

# ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, tc in zip(axes, ("blitz", "rapid")):
    d = ply_t[ply_t["tc"] == tc]
    ax.axhline(0, color="#888", lw=0.8)
    ax.axvspan(-0.5, 9.5, color="#f2e6d9", alpha=0.6, lw=0, label="plies 0-9: skipped by published training config")
    ax.text(4.5, ax.get_ylim()[1] if False else 0, "", ha="center")
    ax.errorbar(d["ply"], d["excess_top1_pp"], yerr=[d["excess_top1_pp"] - d["lo1"], d["hi1"] - d["excess_top1_pp"]],
                fmt="o-", ms=3.5, lw=1.2, capsize=2, color="#1f5aa6", label="top-1 knight rate minus human")
    ax.errorbar(d["ply"] + 0.15, d["excess_mass_pp"], yerr=[d["excess_mass_pp"] - d["lo2"], d["hi2"] - d["excess_mass_pp"]],
                fmt="s--", ms=3, lw=1, capsize=2, color="#c25b14", label="knight probability mass minus human")
    ax.set_title(f"{tc} checkpoint on {tc} games")
    ax.set_xlabel("ply (0 = White's first move)")
    ax.set_xticks(range(0, 24, 2))
axes[0].set_ylabel("knight-move excess (percentage points)")
axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle("Maia-2 over-predicts knight moves relative to humans in the opening (95% game-bootstrap CIs)", fontsize=10)
fig.tight_layout()
fig.savefig(C.FIG / "fig1_knight_excess_by_ply.png", dpi=150)

(C.OUT / "knight_meta.json").write_text(json.dumps({
    "n_positions": len(op), "n_games": int(op["game_id"].nunique()), "bootstrap_reps": B, "seed": C.SEED,
    "agreement_with_phase1_maia_move": agree}, indent=1))
print("done")
