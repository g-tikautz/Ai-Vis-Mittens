# GenAI interaction record: Phase II, AI-aided pair

| | |
|---|---|
| Date | 2026-12-06 |
| Tool | Claude Code (desktop app, model Claude Opus 5.5), running locally on the pair's Windows PC with the local GPU |
| Scope | All code, runs, figures and texts under `ai-phase2/` on the local branch `ai-phase2-maia2-interp` |
| Human verification | **Not yet done.** Nobody on the team has reviewed these outputs yet. Everything below is the AI's own record and still needs checking by the pair. |

## The prompt

One long task prompt from the pair started the whole run. In short, it asked for:

- **Setup:** build the Maia-2 Phase II analysis in an isolated branch and worktree, starting from the project commit. No push, merge, submission, remote agents, paid credits, or credential changes. Use only the coursework repo and public inputs.
- **Hypothesis:** keep the Phase I hypothesis that Maia-2 favors knight moves too often in the opening. Do not shrink it to one example (Nf3 vs e4) or turn it into a leaderboard.
- **Three analyses:**
  1. Reproduce the knight overprediction with legal-availability and rating controls, split by ply 0 / 1-9 / 10-23, with intervals.
  2. Layer-wise linear probes for material, hanging pieces and a king-safety proxy, with whole-game held-out evaluation, input/engineered and shuffled-label controls, and uncertainty.
  3. Board attribution (integrated gradients) on the fixed top-move logit for matched hit/miss groups, with sanity checks. Optionally, an activation-perturbation test at g1/f3 against control squares.
- **Rigor:** verify that the instrumented model matches untouched inference. Split train/validation/test by whole game. Separate representation, importance and causation.
- **Deliverables:** reproducible commands, plots, methods, findings kept apart from caveats, a status file, this interaction note, and 2-3 candidate slide visuals.

## Consequential decisions and corrections during the run

| # | What happened | Decision / correction | Effect |
|---|---|---|---|
| 1 | The project checkout was clean and equal to `origin/main` (`f2c2db9`). A new remote branch from the other pair existed. | Branched from `f2c2db9` into a separate worktree and did not read the other pair's branch, so the two investigations stay independent. | Original checkout and other pair's work untouched. |
| 2 | `pip install maia2` replaced the CUDA torch build with a CPU build (maia2 pins `torch==2.8.0`). | Reinstalled `torch==2.8.0+cu128` in the project-local `.venv` only. | GPU runs possible; no global environment changed. |
| 3 | Downloading the public checkpoints failed with a TLS certificate error (local certificate chain). | Used the `truststore` package, which makes Python use the operating system's certificate store for this one download. No settings were changed. Both checkpoints match the sha256 values shipped in `maia2`. | Exact shipped weights are used. |
| 4 | **Bug found in the AI's own code:** the knight test compared the piece type with `3`, which is a bishop in python-chess (knight is `2`). The first table showed "0 knight opportunities at ply 0", which is impossible. | Fixed the test to use `chess.KNIGHT`, deleted the cache and reran. | All Analysis 1 numbers come from the corrected run. |
| 5 | The per-ply plot showed the excess is concentrated in plies 0, 1 and 3, not spread over the whole of plies 1-9. | Added the exclusion cohorts "plies 2-23" and "plies 4-23" next to the requested 0 / 1-9 / 10-23 split. | The claim narrowed: the knight bias is an earliest-opening effect. |
| 6 | The first full probe run was very slow and close to the GPU memory limit, because predictions were computed on a float64 copy of the activations. | Stopped it. Replaced the eigendecomposition with one float64 Cholesky solve per lambda, made standardisation in-place, and computed predictions in float32. The first Cholesky smoke run failed at the smallest lambda (float32 round-off in the Gram matrix), so the lambda grid was made relative to the mean Gram diagonal (1e-3 to 1e2). | Same ridge estimator, bounded memory, full run in 9 minutes. |
| 7 | In the IG smoke run, about 65 % of the attribution went to the side-to-move and castling planes. In the mover frame the side-to-move plane is always 1, so that attribution means nothing. | Main baseline changed to "same position with all pieces removed" (side, castling and en-passant planes kept). The all-zero baseline is kept as a sensitivity check. Steps raised from 64 to 128 to reduce the completeness error. | Attribution maps are about pieces. Baseline dependence is reported. |
| 8 | The first perturbation set mixed in the start position from many games, which would count one position many times. | The data set is now plies 1-9, one position per game. The start position is reported separately, once per Elo category. | No repeated-position inflation. |

## What the AI did not do

- It did not access Moodle, any account, or files outside the project. Course constraints come only from the prompt.
- It did not push, merge or submit anything.
- It did not write the team's GenAI reflection. That reflection belongs to the team.

## Limitations of this record

- This file is written by the AI that did the work. It is not an independent log, and the human verification column is still empty.
- Exploratory reasoning between tool calls is summarised, not logged verbatim. The full session transcript stays in the local Claude Code app and is not exported here.
