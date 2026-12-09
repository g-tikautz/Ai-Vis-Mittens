# Phase II (AI-aided pair) status

**State: COMPLETE** (2026-12-06). All three analyses ran on the full planned samples. Nothing has been reviewed by the team yet.

- **Worktree:** `D:\JKU\Ai-Vis-Mittens-ai-phase2`, local branch `ai-phase2-maia2-interp`, base `f2c2db9` (= `origin/main` at start). Not committed, not pushed, not merged. The original checkout `D:\JKU\Ai-Vis-Mittens` is untouched.
- **Model:** `maia2==0.11.0`, shipped blitz and rapid checkpoints (sha256 verified). Python environment in `.venv` (git-ignored).

## Checks

| Check | Result | Where |
|---|---|---|
| Smoke test: instrumented vs untouched model | Identical (difference 0.0), 2,000 positions per checkpoint; 100 % agreement with the Phase I file; 25/25 with the official `inference_each` | `results/smoke.json` |
| Phase I reproduction | Top-1 accuracy 49.77 % (Phase I reported 49.8 %) | |

## Runs

| Analysis | Sample | Main outputs |
|---|---|---|
| 1. Knight bias | 239,456 opening positions, 10,000 games | `results/knight_*.csv`, `figures/fig1_*` |
| 2. Probes | 33,732 positions; test set 6,689 positions from 1,312 held-out games | `results/probe_*`, `figures/fig2_*` |
| 3. IG and perturbation | IG on 4,812 matched positions; perturbation on 1,500 positions plus the start position at 11 Elo levels | `results/ig_*`, `results/perturb_*`, `figures/fig3*`, `figures/fig4_*` |

## Open items for the team

- [ ] Review the code and numbers. See `README.md` (findings and caveats) and `../ai-interactions/2026-12-06_ai-phase2_claude-code_interpretability-run.md`.
- [ ] Decide whether to commit the branch. Nothing is committed yet.
- [ ] Write the team's GenAI reflection. The AI did not write it.

## Not run

- [ ] Probes on the rapid checkpoint.
- [ ] IG on rapid games.
- [ ] A second data month.
- [ ] Causal tests of the probe directions (for example, ablating along a probe direction).
