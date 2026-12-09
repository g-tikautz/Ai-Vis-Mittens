# Phase II: Maia-2's opening knight preference

Our AI-aided pair followed up on the Phase I opening misses. Maia-2 predicts the move a player will choose, not the strongest chess move.

- **Start here:** [Team handoff and results](TEAM_HANDOFF.md).
- **Core reproducibility:** [Core methods and commands](README.md#how-to-reproduce) and [findings notebook](maia2_phase2_findings.ipynb).
- **Follow-up experiments:** [Reproduction directory](followups/README.md).
- **Presentation files:** [Desktop explorer, narration, slides, and recording assets](presentation/README.md).
- **Both knights edited at once (final deck):** [measured result and reproducer](joint_knight_edit/README.md).

The original experiment logs and results are kept separate from later follow-ups. For the latest refit comparison use the jointly unseen e4+d4 boards; do not compare the older e4-only baseline figures with the joint result.


Phase I hypothesis, kept unchanged: **Maia-2 favors knight moves too often in the opening.**
Phase I found that Maia-2 misses many opening moves, also after the first move. The best-known example is predicting `Nf3` when the human plays `e4`.
Phase II checks where in the opening this bias actually lives, and what the network does inside when it predicts the human move correctly (hit) or not (miss).

"Correct" always means: the top legal Maia-2 move equals the move the human played. It says nothing about chess quality.

Contents: [Data and model provenance](#data-and-model-provenance) · [How to reproduce](#how-to-reproduce) · [Methods](#methods) · [Findings](#findings) · [Caveats](#caveats) · [Candidate slide visuals](#candidate-slide-visuals) · [Files](#files)

## Data and model provenance

| | |
|---|---|
| Code base | Branch `ai-phase2-maia2-interp`, starting from commit `f2c2db9` (`main`). Phase II code is in this folder. Phase I code is reused unchanged. |
| Model | `maia2==0.11.0` (pip). Shipped checkpoints `blitz_model.pt` (sha256 `5090d5d0…44b2`) and `rapid_model.pt` (sha256 `65aae846…e997`), downloaded and checked by `maia2.model.from_pretrained`. |
| Architecture | 18-plane 8×8 input → CNN (stem + 5 residual blocks, 256 channels) → `conv_last` with **8 output channels** → each channel's whole 8×8 map becomes one of 8 transformer tokens → 2 Elo-aware attention layers → mean pool → policy head. The attention therefore works over 8 CNN feature maps, **not over squares**. Raw attention weights are never shown as square importance here. |
| Data | Phase I dataset: `non-ai-phase1/data/moves_2024-06.parquet`. That is 10,000 Lichess games from June 2024 (first games with engine evaluations, ≥ 20 plies, both ratings 600-2800, blitz or rapid) and 676,579 positions. Forced positions (only one legal move) are excluded everywhere. |
| Phase I predictions | Regenerated with the unchanged `python ai-phase1/run_maia.py` (blitz checkpoint for blitz games, rapid checkpoint for rapid games). Top-1 accuracy on non-forced positions is 49.77 %, the same as the 49.8 % reported in Phase I. |
| Encoding | Identical to Phase I. The board is mirrored so the side to move is White, encoded with `maia2.utils.board_to_tensor`, Elo with `map_to_category`, and the softmax runs over legal moves only. |
| Seeds | `SEED = 20261206` for every split, sample and bootstrap (`common.py`). |
| Environment | Windows 11, RTX 5070 Ti, Python 3.12, `torch 2.8.0+cu128`, project-local `.venv` (git-ignored). |

**Verification of the instrumented model** (`p2_00_smoke.py`, results in `results/smoke.json`). The step-by-step forward pass that we use to read and edit activations was compared with the untouched `net(...)` call. The test used 2,000 positions per checkpoint from about 400 random games.

| Check | Result |
|---|---|
| Max absolute difference in logits, values and probabilities | 0.0 |
| Top legal move agreement | 100 % |
| Top move is legal | 100 % |
| Agreement with the official `maia2.inference.inference_each` (25 positions per checkpoint) | 25 / 25 |
| Agreement with the Phase I prediction file | 100 % (max difference in p(top-1) is 2.6e-6) |
| Board orientation | Assertions passed: mover's knights on b1/g1 in row 0; after `1.e4` with Black to move, White's e4 pawn appears as an opponent pawn on e5 |

The full opening pass for Analysis 1 agrees with the Phase I top-1 move in 239,455 of 239,456 positions. The one difference is a near-tie.

## How to reproduce

Run from the worktree root. All scripts write to `ai-phase2/results/` and `ai-phase2/figures/`.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe maia2==0.11.0 chess pandas pyarrow scikit-learn scipy matplotlib tqdm
uv pip install --python .venv/Scripts/python.exe "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128 --reinstall-package torch
```

The second torch install is needed because `maia2` pulls in the CPU build of torch.

```powershell
.venv/Scripts/python.exe ai-phase1/run_maia.py
```

This is the unchanged Phase I script. It writes `ai-phase1/data/moves_maia_2024-06.parquet` (about 2 minutes on the GPU).

```powershell
cd ai-phase2
../.venv/Scripts/python.exe p2_00_smoke.py 2000
../.venv/Scripts/python.exe p2_01_knight.py
../.venv/Scripts/python.exe p2_02_probes.py 6
../.venv/Scripts/python.exe p2_03_attribution.py 800
```

| Script | What it does | Time on the RTX 5070 Ti |
|---|---|---|
| `p2_00_smoke.py 2000` | Smoke tests | 1 min |
| `p2_01_knight.py` | Analysis 1 | 3 min |
| `p2_02_probes.py 6` | Analysis 2, 6 positions per game | 9 min |
| `p2_03_attribution.py 800` | Analysis 3 (IG and perturbation) | 6 min |

If the checkpoint download fails with a TLS certificate error, run the script once with `import truststore; truststore.inject_into_ssl()` (package `truststore`). That makes Python use the operating system's certificate store for the download.

## Methods

### 1. Knight overprediction (`p2_01_knight.py`)

**Positions.** All 239,456 non-forced positions with ply 0-23 from all 10,000 games. Ply 0 is White's first move. Each game is scored with the checkpoint that matches its time control.

**Opportunity.** A position counts as an opportunity when at least one legal knight move exists. Rates are computed over opportunities only, which is the legal-availability control.

**What we compare with the human knight-move rate:**

- (a) the top-1 knight rate: how often Maia-2's argmax move is a knight move;
- (b) the knight probability mass: Maia-2's total policy probability on legal knight moves.

The top-1 rate measures what Maia-2 predicts. The mass is the calibrated comparison, because if Maia-2 matched humans, its mass would equal the human rate.

**Splits.**

- Ply 0, ply 1-9 and ply 10-23. The published training config skips the first 10 plies (`first_n_moves: 10` in `maia2-training-{rapid,blitz}.yaml`).
- Exclusion cohorts: plies 2-23, 4-23 and 10-23.
- Elo groups (`<1200` … `≥2000`, mover's rating), plus an Elo-standardised excess per ply band, weighted by the pooled Elo mix.
- Time control (each checkpoint on its own games).

**Uncertainty.** 95 % percentile bootstrap over whole games, 1,000 replicates.

### 2. Layer-wise linear probes (`p2_02_probes.py`)

**Model and positions.** Blitz checkpoint on blitz games. Up to 6 random non-forced positions per game.

**Splits.** Whole games are split 60/20/20 into train, validation and test. Leakage control: any test or validation position whose board key (piece placement, side, castling, en passant) also appears in train is removed, and each key is kept only once per split.

**Concepts.** All are measured from the point of view of the side to move:

- **Material balance:** P=1, N=B=3, R=5, Q=9, mover minus opponent. Regression, R².
- **Hanging pieces:** a non-king piece is hanging if it is attacked by at least one enemy piece and defended by none. This uses python-chess attack maps, so pins and x-rays are ignored. Two binary targets, ROC AUC: "the mover has ≥ 1 hanging piece" and "the opponent has ≥ 1 hanging piece".
- **King-safety proxy:** the number of (opponent piece, square) attack pairs on the mover's king square and its up to 8 neighbours. Regression, R².

**Layers.** Input planes; CNN stem; CNN blocks 1-5; `cnn_out` (the 8 token maps); token embedding; transformer layers 1 and 2; pooled vector.

**Probe.** Ridge regression on standardised activations (closed form, float64 Cholesky). Lambda is picked on the validation set from a grid relative to the mean Gram diagonal, then the probe is evaluated once on test.

**Controls:**

- an engineered baseline (12 piece counts, number of legal moves, ply);
- the input planes themselves (a linear probe on the raw input);
- shuffled training and validation labels, evaluated against the real test labels;
- a randomly initialised network with the same architecture.

**Uncertainty.** Bootstrap over test games, 500 replicates.

**Hits vs misses.** Probe accuracy on matched test positions: equal numbers of hits and misses within each stratum of ply bin × Elo group × side.

### 3. Attribution and perturbation (`p2_03_attribution.py`)

**Cohorts.** Blitz games, plies 1-9 and 10-23. Positions are grouped by whether Maia-2's top-1 move is a knight move, then split into hit vs miss. Each hit/miss pair is matched exactly on ply (and therefore side) and on Elo group. This gives 800 hit/miss pairs per knight cohort and about 400 per non-knight cohort: 4,812 positions in total.

**Target.** The pre-softmax logit of each example's own top legal move, fixed at the real input. Elo inputs are held fixed.

**Method.** Integrated gradients, 128 steps. The baseline is the same position with all pieces removed; side-to-move, castling and en-passant planes are kept. Reason: in the mover frame the side-to-move plane is constant. With an all-zero baseline, a median 66 % of the attribution lands on that constant plane, so the all-zero baseline is reported only as a sensitivity check.

**Square score.** The sum over piece and en-passant planes. Shown in the mover frame: rank 1 is the back rank of the side to move.

**Sanity checks:**

- completeness;
- randomising the model;
- swapping the baseline;
- orientation (the moving piece's square, in the mover frame, must hold a mover piece, and white-to-move and black-to-move examples should behave alike).

**Perturbation diagnostic (Nf3 vs e4).**

- Positions: 1,500 positions from plies 1-9 of blitz games (one per game) where both `g1f3` and `e2e4` are legal in the mover frame, plus the start position at all 11 Elo categories.
- Intervention: activations at chosen squares are zeroed, or replaced by the position's spatial mean, after CNN block 3, after block 5, or at `cnn_out` (that is, before attention).
- Measured: the change in the fixed logit gap logit(`g1f3`) − logit(`e2e4`).
- Squares: g1, f3, g1+f3; mirror-image controls b1, c3, b1+c3; the e4 move's squares e2, e4, e2+e4.
- Null distributions: all 60 other single squares, and 150 random pairs of squares.

## Findings

### F1. The knight bias is real, but it lives in the first few plies, which training skipped

All time controls, rates over positions with at least one legal knight move. Brackets are 95 % game-bootstrap intervals. Source: `results/knight_by_plyband.csv`.

| Plies | Opportunities | Human knight rate | Maia top-1 knight | Maia knight mass | Top-1 excess (pp) | Mass excess (pp) | Top-1 accuracy |
|---|---|---|---|---|---|---|---|
| 0 | 10,000 | 3.8 % | 100 % | 65.0 % | **+96.2** [95.8, 96.5] | **+61.2** [60.8, 61.6] | 3.5 % |
| 1-9 | 89,760 | 29.2 % | 41.7 % | 31.2 % | **+12.5** [12.2, 12.8] | +2.0 [1.7, 2.2] | 38.7 % |
| 10-23 | 134,837 | 23.7 % | 23.9 % | 23.0 % | +0.3 [0.0, 0.5] | −0.6 [−0.8, −0.5] | 50.6 % |
| 2-23 (without plies 0-1) | 214,597 | 26.5 % | 27.8 % | 24.8 % | +1.3 [1.1, 1.5] | −1.8 [−1.9, −1.6] | 47.5 % |
| 4-23 (without plies 0-3) | 194,597 | 25.1 % | 25.6 % | 23.8 % | +0.5 [0.3, 0.7] | −1.2 [−1.4, −1.1] | 49.3 % |

- **Where the bias sits.** Maia-2 predicts a knight move as top-1 in 100 % of ply-0 and ply-1 positions, for every Elo group and both checkpoints. Humans play a knight there only 4 % and 12 % of the time (`results/knight_by_ply.csv`, figure `fig1`). After ply 3 the top-1 excess drops below about 1 percentage point. From ply 10 on, the probability mass on knight moves is slightly *below* the human rate.
- **Rating control.** Elo-standardised top-1 excess per band: +96.1, +12.5 and +0.3 pp (`knight_elo_standardised.csv`). In plies 1-9 the excess grows with rating, from +8.4 pp (`<1200`) to +13.5-14.1 pp (`≥1600`). In plies 10-23 it is between −0.1 and +0.7 pp in every Elo group.
- **Both checkpoints.** The blitz and rapid checkpoints behave the same way.
- **Where the misses go.** In plies 1-9, misses where Maia-2 says knight and the human played something else outnumber the reverse case 2.1 to 1 (21,561 vs 10,335). In plies 10-23 the two cases are balanced (12,108 vs 11,749).
- **What this means for the hypothesis.** The Phase I hypothesis holds strongly, but only in the earliest opening, roughly plies 0-3. That is the range the published training recipe did not train on. Beyond it, "Maia-2 favors knights" does not survive. Part of the top-1 excess in plies 1-9 is an argmax effect: the knight move is often the single most likely option even when the mass is only 2 pp too high.

### F2. Concepts are decodable inside the network, but decodability is not use

**Sample.** Blitz checkpoint. 39,360 sampled positions drop to 33,732 after the leakage filter. Train: 20,379 positions from 3,936 games. Validation: 6,664 from 1,312 games. Test: **6,689 positions from 1,312 held-out games**. Source: `results/probe_results.csv`, figure `fig2`. Brackets are 95 % test-game bootstrap intervals.

| Layer | Material R² | Mover hanging, AUC | Opponent hanging, AUC | King-zone attacks R² |
|---|---|---|---|---|
| Engineered features (14) | 1.000 | 0.651 [0.637, 0.668] | 0.646 [0.630, 0.663] | 0.347 [0.321, 0.374] |
| Input planes (linear) | 1.000 | 0.723 [0.708, 0.736] | 0.738 [0.723, 0.753] | 0.570 [0.542, 0.594] |
| CNN block 3 | 0.987 | 0.934 [0.928, 0.940] | 0.947 [0.940, 0.954] | **0.838** [0.827, 0.849] |
| CNN block 4 | 0.974 | **0.946** [0.940, 0.951] | 0.968 [0.964, 0.972] | 0.781 [0.769, 0.795] |
| CNN block 5 | 0.959 | 0.936 [0.930, 0.943] | **0.972** [0.968, 0.976] | 0.758 [0.745, 0.773] |
| `cnn_out` (8 token maps) | 0.920 | 0.868 [0.858, 0.877] | 0.910 [0.902, 0.918] | 0.597 [0.576, 0.620] |
| Transformer layer 1 | 0.946 | 0.910 [0.903, 0.918] | 0.960 [0.955, 0.964] | 0.683 [0.664, 0.699] |
| Pooled vector | 0.881 | 0.896 [0.888, 0.905] | 0.942 [0.936, 0.948] | 0.644 [0.628, 0.662] |
| Random-init network, block 5 | 0.867 | 0.740 [0.726, 0.753] | 0.738 [0.723, 0.753] | 0.555 [0.531, 0.580] |
| Shuffled labels, any layer (range) | −0.007 to 0.001 | 0.38 to 0.51 | 0.41 to 0.52 | 0.00 to 0.01 |

- **Hanging pieces and king-zone attacks.** These are non-linear functions of the board. The trained network makes them far more linearly decodable than the input, the engineered features or a random network with the same architecture:
  - hanging pieces: AUC up to 0.95-0.97, against 0.72-0.74 from the input and about 0.74 from the random network;
  - king-zone attacks: R² 0.84, against 0.57 from the input.
- **Where they peak.** Decodability peaks in CNN blocks 3-5. It drops at the 8-channel `cnn_out` bottleneck, partly recovers in the transformer, and falls again after pooling.
- **Material balance.** It is linear in the input (R² = 1.00 there), so it is merely *kept*, not computed. It fades with depth, but stays at R² ≥ 0.88. The random network also keeps it in the CNN (R² about 0.87) and loses most of it at the bottleneck.
- **Shuffled labels.** They give no signal. The slightly below-chance AUCs come from fitting noise with a held-out intercept; they do not mean real anti-correlation.
- **Hits vs misses.** In matched test positions (3,062 hits and 3,062 misses; strata ply × Elo × side), probe quality is almost the same. All differences are |ΔAUC| ≤ 0.03 and |ΔR²| ≤ 0.03. The largest is slightly *worse* decodability of "mover has a hanging piece" in misses at `cnn_out` (ΔAUC +0.030 [0.011, 0.049] in favour of hits). Source: `results/probe_hit_vs_miss_matched.csv`.
- **What this means.** Maia-2 builds tactical and king-safety features in its middle CNN blocks, and misses do not come from these features being absent. The probes say nothing about whether the policy *uses* these directions. The only causal evidence in this work is the perturbation in F4.

### F3. Attribution does not tell knight hits apart from knight misses; confidence does

Matched cohorts, blitz checkpoint. Source: `results/ig_hit_vs_miss_matched.csv`, figures `fig3`, `fig3b` and `fig3c`.

**Sanity checks passed** (`results/ig_sanity.json`):

- completeness error: median 0.27 %, 95th percentile 0.92 %;
- with a randomly initialised model, the attribution ranking is unrelated to the trained one (median Spearman 0.01);
- the moving piece is the top-attributed square in 99.8 % of white-to-move and 99.8 % of black-to-move examples, so orientation is consistent.

**Where the attribution sits.** On average, about half of the absolute attribution sits on the piece that moves:

- 47-51 % for knight top-1 moves;
- 41-44 % for other top-1 moves;
- 70-74 % of it lies on pieces within two squares of the target square.

**Hits vs misses.** The differences are small:

- **Opponent pieces:** hits put 1.3 to 3.0 pp more attribution on opponent pieces (for example +1.7 pp [1.1, 2.4] for knight top-1 moves in plies 1-9).
- **The moving piece:** hits put about 1 pp less on it.
- **Not knight-specific:** non-knight cohorts show the same direction and size.

The clear difference is confidence. Hits have higher top-move logits (+0.5 to +1.6) and higher top-move probability (+7 to +21 pp). The attribution maps do not reveal a separate "knight-miss mechanism".

### F4. Perturbation: the Nf3-over-e4 gap is carried by the activations at the moving pieces' own squares

Source: `results/perturb_nf3_e4_gap.csv`, figure `fig4`.

The mean gap logit(Nf3) − logit(e4) is 3.04 on the 1,500 positions and 3.80 at the start position.

| Ablated squares | Effect on the gap |
|---|---|
| g1 (knight's square) | Gap drops by 6.0 logits after block 3 or block 5, and by 6.3 at `cnn_out`, in 100 % of positions. Single-square null range: about [−1.1, +0.3]. This is enough to reverse the preference. |
| f3 (knight's target) | Only −0.3 to −0.4 in the CNN blocks; −1.3 at `cnn_out`, where the 3×3 `conv_last` already mixes in g1's neighbourhood. |
| b1 / c3 (mirror controls) | −0.2 to −0.8, inside or near the null range. |
| e2 (pawn's square) | Gap rises by 3.3 to 5.8. |
| Start position, 11 Elo categories | Same pattern: g1 −6.2, e2 +6.4 after block 3. |
| Spatial-mean ablation instead of zeros | Same conclusions. |

What this shows:

- The Nf3-over-e4 preference depends causally on CNN features located at the origin squares of the two competing moves (g1 and e2). It does not depend on a destination feature at f3, or on knight-related features elsewhere.
- This is intervention evidence about *where* the decision is computed. It does not tell us *why* the g1 evidence outweighs the e2 evidence. That lies in the learned weights downstream, and in the fact that the first ten plies were never trained.

## Caveats

- **Representation vs importance vs causation.**
  - The probes (F2) show only that a concept can be linearly read out (representation).
  - IG (F3) shows how the top logit depends on the input along one path (importance, which depends on the baseline: with the all-zero baseline, the median rank correlation of square maps is 0.19).
  - Only the ablations (F4) are interventions, and they are off-distribution (zeroed or mean-replaced activations).
- **No attention maps.** Attention weights are not square attention in this model and were not used as evidence.
- **Training history is inferred.** The claim that plies 0-9 were skipped comes from the published `maia2` training configs. The rapid config is the published recipe. The blitz config in the package is a maintained preset, and it does not prove how the shipped blitz weights were trained. Both checkpoints show the same pattern.
- **Confounds.**
  - Hits and misses differ in confidence, position type and, in the opening, the move chosen. We match on ply, side and Elo group, but not on opening line or position complexity.
  - Opening positions repeat across games: ply 0 is one position, and ply 1 is a few positions. Analysis 1 counts them per game on purpose, because it measures behaviour on the real human distribution.
- **Concept definitions are simple proxies.**
  - "Hanging" ignores pins, x-rays and exchanges.
  - The king-safety proxy counts attacks, not real danger.
- **Sample.** One month (June 2024) of Lichess games that had engine analysis, as in Phase I.
- **Uncertainty is within-sample.** The intervals are game-bootstrap intervals: they cover sampling of games, not model or data-month variation.
- **Figure 2 axis cut-off.** The y-axis of `fig2` starts at 0.4 for the AUC panels, so a few shuffled-label points (as low as 0.38) fall below it. The exact values are in `results/probe_results.csv`.
- **Old smoke logs.** `logs/probes_smoke.log` and `logs/attr_smoke.log` come from earlier code versions: the eigendecomposition solver, and the 64-step zero-baseline IG. The full-run logs match the code as it is now.
- **Not verified by the team yet.** All code and texts in this folder were produced with Claude Code (see `../ai-interactions/2026-12-06_ai-phase2_claude-code_interpretability-run.md`) and still need a human review by the pair.

## Candidate slide visuals

1. **`figures/fig1_knight_excess_by_ply.png`**. Caption: *"Maia-2 predicts a knight move in 100 % of first and second moves, against 4-12 % of humans. From ply 4 on, the excess is gone: the knight bias lives in the plies that published training skipped."*
2. **`figures/fig4_perturb_nf3_e4.png`**. Caption: *"Intervening inside the CNN: removing the activations at g1 flips Nf3 vs e4 (−6 logits). Removing them at the target square f3 or at the mirror squares b1/c3 barely matters. The decision is made at the pieces' own squares."*
3. **`figures/fig3_ig_knight_hit_vs_miss.png`** (or `fig3c_ig_cases.png` for single boards). Caption: *"Integrated gradients for matched knight hits vs misses look almost the same: the moving knight dominates both. Misses are not explained by different board evidence, but by lower confidence."*

## Files

```
common.py                encoding, instrumented forward pass, concept labels, bootstrap helpers
p2_00_smoke.py           smoke tests      -> results/smoke.json
p2_01_knight.py          Analysis 1       -> results/knight_*.csv, figures/fig1_*
p2_02_probes.py          Analysis 2       -> results/probe_*.csv/json, figures/fig2_*
p2_03_attribution.py     Analysis 3       -> results/ig_*, results/perturb_*, figures/fig3*, fig4_*
phase2-status.md         current state of this work
logs/                    console logs of the runs reported here
```

`results/knight_positions.parquet` (17 MB) caches the per-position Analysis 1 outputs. It is git-ignored and can be regenerated.
