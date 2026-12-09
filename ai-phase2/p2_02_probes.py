"""Analysis 2: layer-wise linear probes for chess concepts inside Maia-2.

Model: shipped blitz checkpoint on blitz-game positions (66% of the Phase I data). A randomly
initialised network with the same architecture is probed as a control.
Split: whole games -> train 60% / val 20% / test 20% (seeded). Positions whose board key
(placement, side, castling, en passant) appears in train are removed from val/test, and each
key is kept once per split, to limit repeated-position leakage (mostly early-opening positions).
Probe: ridge regression (closed form, float64 Cholesky) on standardised activations; lambda
(relative to the mean Gram diagonal, grid 1e-3..1e2) chosen on val.
Metrics on test: R^2 for continuous targets, ROC AUC for binary targets; 95% CIs from a
bootstrap over test games.
Run: .venv/Scripts/python.exe ai-phase2/p2_02_probes.py [positions_per_game]
"""
import json
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import common as C

warnings.filterwarnings("ignore")
PPG = int(sys.argv[1]) if len(sys.argv) > 1 else 4
NBOOT = 500
dev = C.device()
rng = np.random.default_rng(C.SEED)
torch.manual_seed(C.SEED)

# ---------------------------------------------------------------------------- sample + labels
m = C.load_moves(with_maia=True)
m = m[(m["time_control_type"] == "blitz") & (~m["forced"])]
games = m["game_id"].unique()
perm = rng.permutation(games)
n_g = len(perm)
split_of = {g: ("train" if i < 0.6 * n_g else "val" if i < 0.8 * n_g else "test") for i, g in enumerate(perm)}
s = m.groupby("game_id", group_keys=False).apply(lambda d: d.sample(min(PPG, len(d)), random_state=C.SEED))
s = s.reset_index(drop=True)
s["split"] = s["game_id"].map(split_of)
s["key"] = s["fen"].map(C.board_key)
n_before = len(s)
train_keys = set(s.loc[s["split"] == "train", "key"])
s = s[(s["split"] == "train") | (~s["key"].isin(train_keys))]
s = s.drop_duplicates(["split", "key"]).reset_index(drop=True)
print(f"positions {n_before} -> {len(s)} after leakage filter; games {s['game_id'].nunique()}")

lab = pd.DataFrame([C.concepts(f) for f in s["fen"]])
s = pd.concat([s, lab], axis=1)
s["hang_mover_any"] = (s["hang_mover"] > 0).astype(float)
s["hang_opp_any"] = (s["hang_opp"] > 0).astype(float)
TARGETS = {"material": "r2", "hang_mover_any": "auc", "hang_opp_any": "auc", "king_att_mover": "r2"}
TNAME = {"material": "material balance (mover - opp.)", "hang_mover_any": "mover has hanging piece",
         "hang_opp_any": "opponent has hanging piece", "king_att_mover": "opp. attacks on mover king zone"}

# shuffled-label control: permute labels within the train and val splits separately
for t in list(TARGETS):
    sh = s[t].to_numpy().copy()
    for sp in ("train", "val"):
        ix = np.where(s["split"] == sp)[0]
        sh[ix] = rng.permutation(sh[ix])
    s[t + "__shuf"] = sh

# simple engineered baseline: 12 piece counts + number of legal moves + ply
bd_all, es_all, eo_all, lg_all = C.encode(s["fen"], s["elo_self"], s["elo_oppo"])
eng = torch.cat([bd_all[:, :12].sum((2, 3)), lg_all.sum(1, keepdim=True).float(),
                 torch.as_tensor(s["ply"].to_numpy(), dtype=torch.float32)[:, None]], 1)
split = s["split"].to_numpy()
tr, va, te = (np.where(split == x)[0] for x in ("train", "val", "test"))
print({k: len(v) for k, v in zip(("train", "val", "test"), (tr, va, te))})
print("label prevalence/mean on test:", s.iloc[te][list(TARGETS)].mean().round(3).to_dict())


# ---------------------------------------------------------------------------- probe machinery
def ridge_fit_predict(X, Y, lams):
    """X: (N,d) float32 on GPU (standardised in place); Y: (N,k).
    Ridge via float64 Cholesky per lambda (primal if d <= n_train, dual otherwise).
    Returns {lam: predictions (N,k)} for all rows."""
    Xtr = X[tr]
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    del Xtr
    X.sub_(mu).div_(sd)
    Ztr = X[tr]
    ym = Y[tr].mean(0)
    Yc = Y[tr] - ym
    n, d = Ztr.shape
    if d <= n:
        M = (Ztr.T @ Ztr).double()
        RHS = (Ztr.T @ Yc).double()
        P = X
    else:
        M = (Ztr @ Ztr.T).double()
        RHS = Yc.double()
        P = X @ Ztr.T
    del Ztr
    eye = torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
    scale = float(torch.diagonal(M).mean())       # lambdas are relative to the mean Gram diagonal
    preds = {}
    for c in lams:
        try:
            L = torch.linalg.cholesky(M + c * scale * eye)
        except torch._C._LinAlgError:
            continue                              # numerically not PD at this (tiny) lambda: skip
        sol = torch.cholesky_solve(RHS, L).float()
        del L
        preds[c] = P @ sol + ym
    del M, eye, P
    return preds


def metric(kind, y, p):
    if kind == "r2":
        return 1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)


te_games = s.iloc[te]["game_id"].to_numpy()
te_gcodes, te_gids = pd.factorize(te_games)
te_idx_by_game = [np.where(te_gcodes == g)[0] for g in range(len(te_gids))]
BOOT = [np.concatenate([te_idx_by_game[g] for g in rng.integers(0, len(te_gids), len(te_gids))]) for _ in range(NBOOT)]


def evaluate(X, label):
    cols = list(TARGETS) + [t + "__shuf" for t in TARGETS]
    Y = torch.as_tensor(s[cols].to_numpy(dtype=np.float32), device=dev)
    lams = [10.0 ** k for k in range(-3, 3)]       # relative to mean Gram diagonal
    preds = ridge_fit_predict(X, Y, lams)
    lams = list(preds)
    rows = []
    for j, c in enumerate(cols):
        base = c.replace("__shuf", "")
        kind = TARGETS[base]
        yv = s[base].to_numpy()[va] if "__shuf" not in c else s[c].to_numpy()[va]
        best = max(lams, key=lambda l: np.nan_to_num(metric(kind, yv, preds[l][va, j].cpu().numpy()), nan=-9))
        p = preds[best][te, j].cpu().numpy()
        y = s[base].to_numpy()[te]         # always evaluate against the true test labels
        est = metric(kind, y, p)
        bs = np.array([metric(kind, y[b], p[b]) for b in BOOT])
        rows.append({"layer": label, "target": base, "control": "shuffled" if "__shuf" in c else "real",
                     "metric": kind, "value": est, "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5),
                     "lambda": best, "dim": X.shape[1]})
        if "__shuf" not in c:
            s.loc[s.index[te], f"pred__{label}__{base}"] = p
    return rows


def acts_for(net, layers):
    out = {l: [] for l in layers}
    with torch.no_grad():
        for a in range(0, len(s), 2048):
            sl = slice(a, a + 2048)
            _, _, acts = C.forward_instrumented(net, bd_all[sl].to(dev), es_all[sl].to(dev), eo_all[sl].to(dev),
                                                capture=layers)
            for l in layers:
                out[l].append(acts[l].reshape(acts[l].shape[0], -1).float())
    return {l: torch.cat(v) for l, v in out.items()}


# ---------------------------------------------------------------------------- run
results = []
t0 = time.time()
results += evaluate(eng.to(dev), "engineered(14)")
print("engineered done", round(time.time() - t0, 1))
nets = {"trained": C.load_net("blitz", dev)}
from maia2.main import MAIA2Model
rnd = MAIA2Model(len(C.prep()[0]), C.prep()[1], nets["trained"].cfg).to(dev).eval()
nets["random-init"] = rnd
probe_layers = [l for l in C.LAYERS]
for nm, net in nets.items():
    for l in probe_layers:
        if nm == "random-init" and l == "input":
            continue
        A = acts_for(net, [l])[l]
        results += evaluate(A, l if nm == "trained" else f"{l} [random-init]")
        del A
        torch.cuda.empty_cache()
        print(nm, l, round(time.time() - t0, 1), flush=True)

res = pd.DataFrame(results)
res.to_csv(C.OUT / "probe_results.csv", index=False)
print(res[res["control"] == "real"].pivot(index="layer", columns="target", values="value").round(3).to_string())

# ---------------------------------------------------------------------------- hit vs miss
# Probe error on test positions where Maia's top-1 matched the human move (hit) vs not (miss),
# in strata matched on ply bin x Elo group x side (equal hit/miss counts per stratum).
tst = s.iloc[te].copy()
tst["hit"] = tst["maia_correct"].astype(bool)
tst["ply_bin"] = pd.cut(tst["ply"], [-1, 9, 23, 40, 60, 999]).astype(str)
tst["elo_grp"] = pd.cut(tst["elo_self"], [0, 1200, 1400, 1600, 1800, 2000, 9999], right=False).astype(str)
strata = tst.groupby(["ply_bin", "elo_grp", "side"])
keep = []
for _, d in strata:
    h, mi = d[d["hit"]], d[~d["hit"]]
    k = min(len(h), len(mi))
    if k:
        keep += list(h.sample(k, random_state=C.SEED).index) + list(mi.sample(k, random_state=C.SEED).index)
mt = tst.loc[keep]
gm_codes, gm_ids = pd.factorize(mt["game_id"])
gm_by = [np.where(gm_codes == g)[0] for g in range(len(gm_ids))]
hm_rows = []
for l in ["input", "cnn_block1", "cnn_block3", "cnn_block5", "cnn_out", "vit_layer2", "pooled"]:
    for t, kind in TARGETS.items():
        col = f"pred__{l}__{t}"
        y, p, h = mt[t].to_numpy(), mt[col].to_numpy(), mt["hit"].to_numpy()

        def diff(ix):
            return metric(kind, y[ix][h[ix]], p[ix][h[ix]]) - metric(kind, y[ix][~h[ix]], p[ix][~h[ix]])
        est = diff(np.arange(len(mt)))
        bs = [diff(np.concatenate([gm_by[g] for g in rng.integers(0, len(gm_ids), len(gm_ids))])) for _ in range(300)]
        hm_rows.append({"layer": l, "target": t, "metric": kind, "hit_minus_miss": est,
                        "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5),
                        "n_hit": int(h.sum()), "n_miss": int((~h).sum()),
                        "label_mean_hit": float(y[h].mean()), "label_mean_miss": float(y[~h].mean())})
hm = pd.DataFrame(hm_rows)
hm.to_csv(C.OUT / "probe_hit_vs_miss_matched.csv", index=False)
print(hm.round(3).to_string())

# ---------------------------------------------------------------------------- figure
order = C.LAYERS
fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
for ax, (t, kind) in zip(axes, TARGETS.items()):
    for ctl, style, col, lab_ in [("trained", "o-", "#1f5aa6", "trained Maia-2"),
                                   ("random", "s--", "#999999", "random-init network"),
                                   ("shuf", "x:", "#c25b14", "trained, shuffled labels")]:
        if ctl == "trained":
            d = res[(res.control == "real") & (res.target == t) & res.layer.isin(order)].set_index("layer").loc[order]
        elif ctl == "random":
            d = res[(res.control == "real") & (res.target == t) & res.layer.str.endswith("[random-init]")].copy()
            d["layer"] = d["layer"].str.replace(" [random-init]", "", regex=False)
            d = d.set_index("layer").reindex(order)
        else:
            d = res[(res.control == "shuffled") & (res.target == t) & res.layer.isin(order)].set_index("layer").loc[order]
        x = np.arange(len(order))
        ax.errorbar(x, d["value"], yerr=[d["value"] - d["lo"], d["hi"] - d["value"]], fmt=style, ms=3.5,
                    color=col, capsize=2, lw=1, label=lab_)
    e = res[(res.layer == "engineered(14)") & (res.target == t) & (res.control == "real")].iloc[0]
    ax.axhspan(e["lo"], e["hi"], color="#2e8b57", alpha=0.25, lw=0)
    ax.axhline(e["value"], color="#2e8b57", lw=1, label="engineered features (14)")
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=70, fontsize=7)
    ax.set_title(TNAME[t], fontsize=9)
    ax.set_ylabel("test R²" if kind == "r2" else "test ROC AUC", fontsize=8)
    if kind == "auc":
        ax.set_ylim(0.4, 1.0)
    else:
        ax.set_ylim(-0.1, 1.02)
axes[0].legend(fontsize=7, loc="lower left")
fig.suptitle(f"Linear probes by layer (blitz checkpoint; held-out games, n_test={len(te)} positions; 95% game-bootstrap CIs)",
             fontsize=10)
fig.tight_layout()
fig.savefig(C.FIG / "fig2_probes_by_layer.png", dpi=150)

(C.OUT / "probe_meta.json").write_text(json.dumps({
    "positions_per_game": PPG, "n_positions_before_filter": n_before, "n_positions": len(s),
    "n_train": len(tr), "n_val": len(va), "n_test": len(te),
    "n_games": {k: int(s[s.split == k]["game_id"].nunique()) for k in ("train", "val", "test")},
    "seed": C.SEED, "bootstrap_reps": NBOOT,
    "test_label_means": s.iloc[te][list(TARGETS)].mean().to_dict()}, indent=1))
print("done", round(time.time() - t0, 1))
