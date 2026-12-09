"""Analysis 3: board-square attribution (integrated gradients) for matched hit vs miss groups,
plus an activation-perturbation diagnostic for the Nf3 vs e4 preference.

Target for every example: the pre-softmax logit of that example's fixed top legal move (Maia-2's
argmax at the real input). Elo inputs are held fixed. IG baseline (primary): the same input with all
12 piece planes zeroed, keeping the side-to-move / castling / en-passant planes. Reason: in the
mover frame the side-to-move plane is constant (always 1), so an all-zero baseline assigns most
attribution to a constant plane; the all-zero baseline is kept as a sensitivity check.
128 trapezoid steps. With one-hot inputs and a piece-free baseline, attribution is non-zero only on occupied squares (+ en-passant and the
board-wide meta planes), so the maps answer "which pieces drive this logit", not "which empty
squares matter".
All maps are in the mover frame (Black-to-move positions mirrored): rank 1 = mover's back rank.
Run: .venv/Scripts/python.exe ai-phase2/p2_03_attribution.py [cap_per_group]
"""
import json
import sys
import warnings

import chess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import common as C

warnings.filterwarnings("ignore")
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 800
STEPS = 128
BASE = "meta_kept"   # primary baseline: same position with all 12 piece planes zeroed
dev = C.device()
rng = np.random.default_rng(C.SEED)
amd, ed, rev = C.prep()
net = C.load_net("blitz", dev)

op = pd.read_parquet(C.OUT / "knight_positions.parquet")
op = op[(op["time_control_type"] == "blitz") & (op["ply"] >= 1)].reset_index(drop=True)
op["band"] = np.where(op["ply"] <= 9, "1-9", "10-23")
op["elo_grp"] = pd.cut(op["elo_self"], [0, 1200, 1400, 1600, 1800, 2000, 9999], right=False).astype(str)
op["top_cls"] = np.where(op["top_is_knight"], "knight", "non-knight")


# ------------------------------------------------------------------------- matched cohorts
def matched(d, cap):
    """Equal hit/miss counts within strata of exact ply x Elo group (side is fixed by ply parity)."""
    keep = []
    strata = list(d.groupby(["ply", "elo_grp"]))
    tot = sum(min(g["correct"].sum(), (~g["correct"]).sum()) for _, g in strata)
    frac = min(1.0, cap / max(tot, 1))
    for _, g in strata:
        h, m = g[g["correct"]], g[~g["correct"]]
        k = int(np.floor(min(len(h), len(m)) * frac + rng.random()))
        if k:
            keep += list(h.sample(k, random_state=C.SEED).index) + list(m.sample(k, random_state=C.SEED).index)
    return d.loc[keep]


coh = []
for band in ("1-9", "10-23"):
    for cls, cap in (("knight", CAP), ("non-knight", CAP // 2)):
        d = matched(op[(op["band"] == band) & (op["top_cls"] == cls)], cap)
        d = d.assign(cohort=f"{cls} top-1, ply {band}")
        coh.append(d)
coh = pd.concat(coh).reset_index(drop=True)
coh["group"] = np.where(coh["correct"], "hit", "miss")
print(coh.groupby(["cohort", "group"]).size())

# --------------------------------------------------------------------------- IG
def ig(model, boards, es, eo, tgt, base=None, steps=STEPS):
    base = torch.zeros_like(boards) if base is None else base
    alphas = torch.linspace(0, 1, steps + 1, device=dev)
    w = torch.ones(steps + 1, device=dev)
    w[0] = w[-1] = 0.5
    w = w / steps
    total = torch.zeros_like(boards)
    for a, wa in zip(alphas, w):
        x = (base + a * (boards - base)).requires_grad_(True)
        lg, _, _ = C.forward_instrumented(model, x, es, eo)
        g, = torch.autograd.grad(lg.gather(1, tgt[:, None]).sum(), x)
        total += wa * g
    attr = (boards - base) * total
    with torch.no_grad():
        f_x = C.forward_instrumented(model, boards, es, eo)[0].gather(1, tgt[:, None]).squeeze(1)
        f_b = C.forward_instrumented(model, base, es, eo)[0].gather(1, tgt[:, None]).squeeze(1)
    return attr, f_x, f_b


def run_ig(df, model, base_mode=BASE, bs=128):
    sq_maps, meta, comp_err, fx_all, tgts = [], [], [], [], []
    for a in range(0, len(df), bs):
        d = df.iloc[a:a + bs]
        bd, es, eo, lg = [x.to(dev) for x in C.encode(d["fen"], d["elo_self"], d["elo_oppo"])]
        with torch.no_grad():
            pr = C.masked_probs(C.forward_instrumented(model, bd, es, eo)[0], lg)
        tgt = pr.argmax(1)       # fixed top legal move of *this* model at the real input
        base = None
        if base_mode == "meta_kept":
            base = bd.clone()
            base[:, :12] = 0
        attr, fx, fb = ig(model, bd, es, eo, tgt, base)
        sq = attr[:, :12].sum(1) + attr[:, 17]                 # pieces + en passant, (B,8,8)
        mt = attr[:, 12:17].sum((1, 2, 3))                     # turn + castling planes
        comp_err.append(((attr.sum((1, 2, 3)) - (fx - fb)).abs() / (fx - fb).abs().clamp_min(1e-3)).cpu().numpy())
        sq_maps.append(sq.reshape(len(d), 64).detach().cpu().numpy())
        meta.append(mt.detach().cpu().numpy())
        fx_all.append(fx.cpu().numpy())
        tgts.append(tgt.cpu().numpy())
    return (np.concatenate(sq_maps), np.concatenate(meta), np.concatenate(comp_err),
            np.concatenate(fx_all), np.concatenate(tgts))


maps, meta, cerr, fx, tgt = run_ig(coh, net)
fr, to, kj = C.vocab_tables()
coh["tgt_uci_mover"] = [rev[i] for i in tgt]
coh["tgt_matches_cached_top"] = [rev[i] == C.mover_move(m, f) for i, m, f in zip(tgt, coh["p2_top_move"], coh["fen"])]
coh["completeness_rel_err"] = cerr
print("target == cached top move:", coh["tgt_matches_cached_top"].mean(),
      "| completeness rel. error median / 95th pct:", np.median(cerr), np.percentile(cerr, 95))

# per-position region shares
bds = C.encode(coh["fen"], coh["elo_self"], coh["elo_oppo"])[0].numpy()
mover_occ = bds[:, :6].reshape(len(coh), 6, 64).sum(1) > 0
opp_occ = bds[:, 6:12].reshape(len(coh), 6, 64).sum(1) > 0
absm = np.abs(maps)
tot = absm.sum(1) + np.abs(meta)
fsq = fr[tgt]
tsq = to[tgt]
idx = np.arange(len(coh))
coh["share_moving_piece"] = absm[idx, fsq] / tot
coh["share_other_mover"] = (absm * mover_occ).sum(1) / tot - coh["share_moving_piece"]
coh["share_opponent"] = (absm * opp_occ).sum(1) / tot
coh["share_meta"] = np.abs(meta) / tot
near = np.array([[chess.square_distance(s, t) <= 2 for s in range(64)] for t in tsq])
coh["share_near_target"] = (absm * near).sum(1) / tot
coh["signed_moving_piece_norm"] = maps[idx, fsq] / tot
coh["logit_top"] = fx
coh["p_top"] = coh["p_top"].astype(float)

# hit - miss differences with game bootstrap
metrics = ["share_moving_piece", "share_other_mover", "share_opponent", "share_meta", "share_near_target",
           "signed_moving_piece_norm", "logit_top", "p_top"]
rows = []
for c, d in coh.groupby("cohort"):
    codes, gids = pd.factorize(d["game_id"])
    byg = [np.where(codes == g)[0] for g in range(len(gids))]
    H = d["correct"].to_numpy()
    for mt_ in metrics:
        v = d[mt_].to_numpy()
        est = v[H].mean() - v[~H].mean()
        bs = []
        for _ in range(1000):
            ix = np.concatenate([byg[g] for g in rng.integers(0, len(gids), len(gids))])
            hh = H[ix]
            bs.append(v[ix][hh].mean() - v[ix][~hh].mean())
        rows.append({"cohort": c, "metric": mt_, "hit_mean": v[H].mean(), "miss_mean": v[~H].mean(),
                     "hit_minus_miss": est, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                     "n_hit": int(H.sum()), "n_miss": int((~H).sum()), "n_games": len(gids)})
diff = pd.DataFrame(rows)
diff.to_csv(C.OUT / "ig_hit_vs_miss_matched.csv", index=False)
print(diff.round(4).to_string())

# --------------------------------------------------------------------------- sanity checks
san = {"n_examples": len(coh), "steps": STEPS,
       "completeness_rel_err_median": float(np.median(cerr)), "completeness_rel_err_p95": float(np.percentile(cerr, 95)),
       "target_equals_cached_top_move": float(coh["tgt_matches_cached_top"].mean())}
sub = coh.sample(min(300, len(coh)), random_state=C.SEED)
# (a) model randomisation: same examples, randomly initialised network
from maia2.main import MAIA2Model
torch.manual_seed(C.SEED)
rnd = MAIA2Model(len(amd), ed, net.cfg).to(dev).eval()
m_r = run_ig(sub, rnd)[0]
m_t = maps[sub.index.to_numpy()]
occ = (mover_occ | opp_occ)[sub.index.to_numpy()]
rho = [spearmanr(np.abs(a[o]), np.abs(b[o]))[0] for a, b, o in zip(m_t, m_r, occ)]
san["randomised_model_spearman_abs_attr_median"] = float(np.nanmedian(rho))
# (b) baseline sensitivity: all-zero baseline (also removes side/castling planes)
m_b, meta_b, cerr_b, _, _ = run_ig(sub, net, base_mode="zero")
rho_b = [spearmanr(np.abs(a[o]), np.abs(b[o]))[0] for a, b, o in zip(m_t, m_b, occ)]
san["zero_baseline_spearman_abs_attr_median"] = float(np.nanmedian(rho_b))
san["zero_baseline_meta_share_median"] = float(np.median(np.abs(meta_b) / (np.abs(m_b).sum(1) + np.abs(meta_b))))
san["zero_baseline_completeness_rel_err_median"] = float(np.median(cerr_b))
# (c) orientation: the moving piece's from-square (mover frame) holds a mover piece in every example
san["from_square_holds_mover_piece"] = float(mover_occ[idx, fsq].mean())
# (d) black-to-move examples: moving piece is still the top-attributed square as often as for white
coh["moving_piece_is_top_sq"] = absm.argmax(1) == fsq
san["moving_piece_top_square_rate_white_to_move"] = float(coh.loc[coh["side"] == "white", "moving_piece_is_top_sq"].mean())
san["moving_piece_top_square_rate_black_to_move"] = float(coh.loc[coh["side"] == "black", "moving_piece_is_top_sq"].mean())
print(json.dumps(san, indent=1))

# --------------------------------------------------------------------------- figure: group maps
def norm_maps(mask):
    return (maps[mask] / tot[mask][:, None])


fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
for r, band in enumerate(("1-9", "10-23")):
    c = f"knight top-1, ply {band}"
    mh = (coh["cohort"] == c).to_numpy() & coh["correct"].to_numpy()
    mm = (coh["cohort"] == c).to_numpy() & ~coh["correct"].to_numpy()
    A, Bm = norm_maps(mh).mean(0), norm_maps(mm).mean(0)
    vmax = max(np.abs(A).max(), np.abs(Bm).max())
    for k, (M, title) in enumerate([(A, f"hits (n={mh.sum()})"), (Bm, f"misses (n={mm.sum()})"), (A - Bm, "hits minus misses")]):
        ax = axes[r, k]
        vm = vmax if k < 2 else np.abs(A - Bm).max()
        im = ax.imshow(M.reshape(8, 8), origin="lower", cmap="RdBu_r", vmin=-vm, vmax=vm)
        ax.set_xticks(range(8)); ax.set_xticklabels("abcdefgh", fontsize=7)
        ax.set_yticks(range(8)); ax.set_yticklabels(range(1, 9), fontsize=7)
        ax.set_title(f"ply {band}: {title}", fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("Integrated gradients (piece-free baseline) on the top-move logit, Maia-2 top-1 = knight move (blitz)\n"
             "mean signed attribution / total |attribution|; mover frame (rank 1 = side to move); matched on ply x Elo",
             fontsize=9.5)
fig.tight_layout()
fig.savefig(C.FIG / "fig3_ig_knight_hit_vs_miss.png", dpi=150)

# region-share bar chart
fig, ax = plt.subplots(figsize=(9, 3.6))
sel = diff[diff["metric"].isin(["share_moving_piece", "share_other_mover", "share_opponent", "share_near_target"])]
cohorts = sorted(sel["cohort"].unique())
xs = np.arange(4)
for i, c in enumerate(cohorts):
    d = sel[sel["cohort"] == c].set_index("metric").loc[["share_moving_piece", "share_other_mover", "share_opponent", "share_near_target"]]
    ax.errorbar(xs + (i - 1.5) * 0.17, 100 * d["hit_minus_miss"], yerr=[100 * (d["hit_minus_miss"] - d["lo"]), 100 * (d["hi"] - d["hit_minus_miss"])],
                fmt="o", capsize=3, label=c)
ax.axhline(0, color="#888", lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels(["moving piece", "other own pieces", "opponent pieces", "pieces within 2 sq. of target"])
ax.set_ylabel("hit minus miss\n(pp of total |attribution|)")
ax.legend(fontsize=7, ncol=2)
ax.set_title("Where the top-move logit's attribution sits: hits vs matched misses (95% game-bootstrap CIs)", fontsize=9.5)
fig.tight_layout()
fig.savefig(C.FIG / "fig3b_ig_region_shares.png", dpi=150)

# --------------------------------------------------------------------------- example cases
GLYPH = {1: "P", 2: "N", 3: "B", 4: "R", 5: "Q", 6: "K"}


def draw_case(ax, fen, elo_s, elo_o, title):
    d = pd.DataFrame({"fen": [fen], "elo_self": [elo_s], "elo_oppo": [elo_o]})
    mp, mt, _, fxv, tg = run_ig(d, net)
    b = C.mover_board(fen)
    M = mp[0] / (np.abs(mp[0]).sum() + abs(mt[0]))
    vm = np.abs(M).max()
    ax.imshow(M.reshape(8, 8), origin="lower", cmap="RdBu_r", vmin=-vm, vmax=vm)
    for sq, p in b.piece_map().items():
        g = GLYPH[p.piece_type]
        ax.text(sq % 8, sq // 8, g if p.color else g.lower(), ha="center", va="center", fontsize=9,
                fontweight="bold" if p.color else "normal")
    mv = chess.Move.from_uci(rev[tg[0]])
    ax.annotate("", xy=(mv.to_square % 8, mv.to_square // 8), xytext=(mv.from_square % 8, mv.from_square // 8),
                arrowprops=dict(arrowstyle="->", color="k", lw=1.5))
    ax.set_xticks(range(8)); ax.set_xticklabels("abcdefgh", fontsize=7)
    ax.set_yticks(range(8)); ax.set_yticklabels(range(1, 9), fontsize=7)
    ax.set_title(title + f"\nMaia top-1 (mover frame) {rev[tg[0]]}", fontsize=8)
    return M


cases = [(chess.STARTING_FEN, 1500, 1500, "ply 0, start position, Elo 1500")]
for c, grp in [("knight top-1, ply 1-9", False), ("knight top-1, ply 10-23", False), ("knight top-1, ply 10-23", True)]:
    d = coh[(coh["cohort"] == c) & (coh["correct"] == grp)].sort_values("p_top", ascending=False).iloc[0]
    cases.append((d["fen"], d["elo_self"], d["elo_oppo"],
                  f"{c.split(', ')[1]}, {'hit' if grp else 'miss'}: human played {C.mover_move(d['move'], d['fen'])}"))
fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
case_rows = []
for ax, (f, a, b_, t) in zip(axes, cases):
    draw_case(ax, f, a, b_, t)
    case_rows.append({"fen": f, "elo_self": a, "elo_oppo": b_, "title": t})
fig.suptitle("Example IG maps (uppercase = side to move, mover frame; red = raises top-move logit, blue = lowers)", fontsize=9.5)
fig.tight_layout()
fig.savefig(C.FIG / "fig3c_ig_cases.png", dpi=150)
pd.DataFrame(case_rows).to_csv(C.OUT / "ig_cases.csv", index=False)

# ===========================================================================================
# Perturbation diagnostic: Nf3 vs e4 logit gap under activation ablation at chosen squares
# ===========================================================================================
G1, F3, B1, C3, E2, E4 = (chess.parse_square(x) for x in ("g1", "f3", "b1", "c3", "e2", "e4"))
i_nf3, i_e4 = amd["g1f3"], amd["e2e4"]

# positions: start position for each Elo category, plus early (ply 0-9) blitz positions where
# both g1f3 and e2e4 are legal in the mover frame
pos = op[op["ply"] <= 9].copy()          # plies 1-9 (op excludes ply 0)
ok = []
for f in pos["fen"]:
    b = C.mover_board(f)
    lm = {m.uci() for m in b.legal_moves}
    ok.append("g1f3" in lm and "e2e4" in lm)
pos = pos[np.array(ok)]
pos = pos.groupby("game_id", group_keys=False).apply(lambda d: d.sample(1, random_state=C.SEED))
pos = pos.sample(min(1500, len(pos)), random_state=C.SEED).reset_index(drop=True)
print("perturbation positions (ply 1-9):", len(pos), "games:", pos["game_id"].nunique())
bd, es, eo, _ = [x.to(dev) for x in C.encode(pos["fen"], pos["elo_self"], pos["elo_oppo"])]
# start position once per Elo category (self = opponent), reported separately
elos_start = [1000, 1150, 1250, 1350, 1450, 1550, 1650, 1750, 1850, 1950, 2100]
sbd, ses, seo, _ = [x.to(dev) for x in C.encode([chess.STARTING_FEN] * 11, elos_start, elos_start)]


def gap(edit=None, start=False):
    with torch.no_grad():
        if start:
            lg = C.forward_instrumented(net, sbd, ses, seo, edit=edit)[0]
        else:
            lg = C.forward_instrumented(net, bd, es, eo, edit=edit)[0]
    return (lg[:, i_nf3] - lg[:, i_e4]).cpu().numpy()


def ablate(layer, squares, mode="zero"):
    rows_, cols_ = [s // 8 for s in squares], [s % 8 for s in squares]

    def fn(t):
        t = t.clone()
        if mode == "zero":
            t[:, :, rows_, cols_] = 0
        else:  # replace by the mean over the other squares of the same position and channel
            mask = torch.ones(8, 8, dtype=torch.bool, device=t.device)
            mask[rows_, cols_] = False
            mu = t[:, :, mask].mean(-1)
            for r_, c_ in zip(rows_, cols_):
                t[:, :, r_, c_] = mu
        return t
    return {layer: fn}


g0 = gap()
others = [s for s in range(64) if s not in (G1, F3, E2, E4)]
named = {"g1": [G1], "f3": [F3], "g1+f3": [G1, F3], "b1": [B1], "c3": [C3], "b1+c3": [B1, C3],
         "e2": [E2], "e4": [E4], "e2+e4": [E2, E4]}
codes, gids = pd.factorize(pos["game_id"])
pert_rows = []
for layer in ("cnn_block3", "cnn_block5", "cnn_out"):
    for mode in ("zero", "spatial_mean"):
        null_pairs = []
        prs = [tuple(rng.choice(others, 2, replace=False)) for _ in range(150)]
        for p_ in prs:
            null_pairs.append((gap(ablate(layer, list(p_), mode)) - g0).mean())
        null_single = [(gap(ablate(layer, [s], mode)) - g0).mean() for s in others]
        for nm, sqs in named.items():
            dlt = gap(ablate(layer, sqs, mode)) - g0
            bs = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(1000)]
            null = null_pairs if len(sqs) == 2 else null_single
            ds = gap(ablate(layer, sqs, mode), start=True) - gap(start=True)
            pert_rows.append({"layer": layer, "mode": mode, "squares": nm, "delta_gap_mean": dlt.mean(),
                              "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                              "frac_positions_gap_decreased": float((dlt < 0).mean()),
                              "null_mean": float(np.mean(null)), "null_p2.5": float(np.percentile(null, 2.5)),
                              "null_p97.5": float(np.percentile(null, 97.5)),
                              "null_kind": "150 random square pairs" if len(sqs) == 2 else "60 single squares",
                              "baseline_gap_mean": float(g0.mean()), "n_positions": len(pos),
                              "start_pos_delta_gap_mean_11elo": float(ds.mean()),
                              "start_pos_baseline_gap_mean_11elo": float(gap(start=True).mean())})
pert = pd.DataFrame(pert_rows)
pert.to_csv(C.OUT / "perturb_nf3_e4_gap.csv", index=False)
print(pert[["layer", "mode", "squares", "delta_gap_mean", "lo", "hi", "null_p2.5", "null_p97.5", "start_pos_delta_gap_mean_11elo"]].round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
for ax, layer in zip(axes, ("cnn_block3", "cnn_block5", "cnn_out")):
    d = pert[(pert["layer"] == layer) & (pert["mode"] == "zero")].set_index("squares").loc[list(named)]
    cols = ["#c25b14"] * 3 + ["#888888"] * 3 + ["#1f5aa6"] * 3
    ax.bar(range(len(d)), d["delta_gap_mean"], color=cols,
           yerr=[d["delta_gap_mean"] - d["lo"], d["hi"] - d["delta_gap_mean"]], capsize=2)
    ax.axhspan(d["null_p2.5"].iloc[2], d["null_p97.5"].iloc[2], color="#999", alpha=0.25, lw=0, label="random pairs, 95% range")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(d))); ax.set_xticklabels(list(named), rotation=45, fontsize=8)
    ax.set_title(f"zero-ablate {layer} at squares", fontsize=9)
axes[0].set_ylabel("change in logit(Nf3) - logit(e4)")
axes[0].legend(fontsize=7)
fig.suptitle(f"Perturbation evidence: ablating CNN activations at g1/f3 vs control squares (n={len(pos)} ply 1-9 positions, one per game; mean gap {g0.mean():.2f})",
             fontsize=9.5)
fig.tight_layout()
fig.savefig(C.FIG / "fig4_perturb_nf3_e4.png", dpi=150)

san["perturb_n_positions"] = len(pos)
san["perturb_baseline_gap_mean"] = float(g0.mean())
(C.OUT / "ig_sanity.json").write_text(json.dumps(san, indent=1))
coh.drop(columns=[c for c in coh.columns if c.startswith("pred__")]).to_parquet(C.OUT / "ig_cohort.parquet", index=False)
print("done")
