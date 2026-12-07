# Phase II: My AI interaction and decision log

**Date:** 6 December 2026
**Scope:** Our AI-aided pair’s Maia-2 analysis. The Phase I files and the other pair’s work are out of scope.

I kept our Phase I hypothesis: **Maia-2 predicts knight moves too often in the opening.** Phase I told us what the model predicted. In Phase II, I wanted to see what the model encodes and whether it uses different board information when its prediction matches the player versus when it doesn’t. I used ChatGPT to prepare and check the instructions and Claude Code (Opus 5.5) on my Windows PC to implement and run the analysis. This is a record of what I asked the tools to do and how I scoped the work, not a claim that I ran every command or independently checked every result.

## Decisions and assumptions

| I chose | Why or what it assumes |
| --- | --- |
| Keep the same checkpoint, preprocessing, Elo inputs and game data where possible. | Differences between phases should not come from silently swapping models or datasets. Any mismatch needs to be recorded. |
| Separate ply 0, plies 1–9 and plies 10–23. | Dropping only the starting position does not isolate the first ten plies that the published rapid training excluded. The blitz config is not proof of how the shipped blitz checkpoint was trained. |
| Compare top-ranked knight moves with actual human moves only where a knight move was legal, and check probability mass separately. | Picking a knight as the top move and assigning too much probability to knight moves are different claims. Comparing like-for-like Elo ranges reduces one source of confounding. |
| Probe material, hanging pieces and a simple king-safety proxy layer by layer. | A linear probe shows whether information can be read from a layer, not whether Maia uses it to pick a move. The king-safety label is a proxy, not a complete chess evaluation. |
| Compare matched groups of hits and misses using the same attribution target. | A hit means agreement with the player, not a good chess move. Rating, ply and side can explain differences between unmatched groups. Paths through the board encoding must preserve square orientation. |
| Drop the raw attention heatmap as a square-level explanation. | This Maia-2 architecture attends across CNN feature maps, not individual squares. A local perturbation before attention can test effects on the Nf3/e4 score gap, but that example is optional and not the whole analysis. |
| Split by whole games and preserve a separate local branch and worktree. | Positions from one game aren't independent examples. The isolated worktree also keeps the other pair’s work and Phase I untouched. |

Sources for the two methodological corrections: [Maia-2 paper, appendix](https://www.cs.toronto.edu/~ashton/pubs/maia2-neurips2024.pdf#page=17), [blitz training config](https://github.com/CSSLab/maia2/blob/main/maia2/configs/maia2-training-blitz.yaml), and [model implementation](https://github.com/CSSLab/maia2/blob/main/maia2/main.py#L362-L486).

## What the outputs show so far

I checked the generated result files for this entry. This is a snapshot while the wider run is still being documented; it is not an independent rerun or a final review of the code.

- The opening analysis covers **239,456 positions from 10,000 games**. Among positions with a legal knight option, Maia’s top move was a knight **12.51 percentage points** more often than the players at plies 1–9 (95% game-bootstrap interval **12.18 to 12.82**). At plies 10–23 that difference was **0.27 points** (95% interval **0.03 to 0.50**), while total knight probability was **0.65 points lower** than the observed human frequency. The stronger claim is about the very early opening, not all opening positions.
- The inference smoke test checks board orientation and agreement between the instrumented and untouched model. The probe metadata records **1,248 held-out games**, with one retained position per game. Neither check by itself tells us which concepts cause a prediction.
- The matched early-knight attribution comparison has **62 hits and 62 misses**. The moving-piece attribution difference spans zero in its interval. I would not use that contrast to claim the model consistently looks harder at the moving knight when it gets the move right.

Outputs: [opening results](../ai-phase2/results/knight_by_plyband.csv), [smoke test](../ai-phase2/results/smoke.json), [probe split](../ai-phase2/results/probe_meta.json), and [matched attribution](../ai-phase2/results/ig_hit_vs_miss_matched.csv).

## Prompt I sent to Claude Code

<details>
<summary>Full implementation prompt</summary>

> Implement and run the Maia-2 Phase II analysis for JKU AI & Visualization, AI-aided pair only, on this Windows PC. Repo g-tikautz/Ai-Vis-Mittens. Start from the intended existing project commit after checking local/remote state. Create an isolated local branch and separate worktree, preserving the original checkout, all Phase I and the other pair's work, including any uncommitted changes. No push, merge, submission, new paid credits, remote agents, or changes to credentials/settings. Use only coursework repo and public inputs; don't access Moodle, account secrets, unrelated local files, or export private course material. If the original drive is unavailable, use a fresh local clone under the user folder without touching the old checkout. Work through reversible issues, run actual experiments, and don't stop at a plan.
>
> Keep the Phase I hypothesis: Maia-2 favors knight moves too often in the opening. Phase I found an opening miss rate beyond the first move and Nf3 vs e4 as one example. Phase II opens the black box: layer-wise concept probes plus matched board saliency on correct vs incorrect predictions. Do not turn this into only one move example or a performance leaderboard. Reuse Phase I checkpoint, preprocessing, Elo inputs and game data when possible. Record exact code/checkpoint, dataset/filter provenance, sample counts, seeds and deviations. Verify instrumented legal-move outputs match untouched inference on a smoke sample. Group train/validation/test splits by whole game, avoid repeated-position leakage where practical, and add held-out uncertainty by game. Define correct as top legal prediction matching the human move, not chess quality. Compare matched ply/rating/side cohorts, document confounds and distinguish model representation, importance, and causation.
>
> 1. Reproduce opening knight overprediction relative to human choices, with legal availability and rating controls and opportunities/counts. Split ply 0, 1–9, and 10–23; published rapid training skipped the first 10 plies, and the blitz config is not proof of the shipped weights' history. Show intervals and what survives exclusion of the earliest positions.
> 2. Fit simple layer-wise linear probes for side-to-move material balance, hanging non-king pieces (define attacked/undefended and whose pieces), and king-safety proxy (define precisely, e.g. opposing attacks near king). Use whole-game held-out evaluation, simple engineered/input and shuffled-label controls, and report layer results with uncertainty. Decodability alone does not establish model use.
> 3. Compare board-square attribution for matched hit/miss groups, with integrated gradients or a justified alternative on the same target: pre-softmax score of each example's fixed top legal move. Verify board orientation, baseline and attribution sanity; aggregate across positions plus a few interpretable cases. Maia-2 attention operates over CNN feature maps, so do not present raw attention as square attention. Optional Nf3/e4 diagnostic: perturb CNN activations at g1/f3 before attention against matched control squares and report the change in the fixed Nf3–e4 logit gap. Distinguish perturbation evidence from attention visualization.
>
> Course constraints checked in Moodle: Phase II investigates internal causes of behaviors identified in Phase I and compares groups rather than merely showing isolated saliency maps. Pairs investigate separately on the same model/task. Final due Wed 9 Dec at 23:59 Vienna; group needs both pairs' complete code, AI interaction records for both phases, updated GenAI reflection, and a 10-minute recording plus slides telling the story across both phases and pairs. Your scope is only our Phase II analysis and handoff, not other pair's content or publishing. Save compact, readable English under a clearly named Phase II AI-aided directory: reproducible commands, key plots, methods and concise findings separated from caveats; add a short root README pointer only if safe. Add a separate Phase II AI interaction note under ai-interactions/ with the actual consequential prompts, decisions, corrections, human-verification status and limitations, with no secrets or personal identifiers; don't fabricate the team's reflection. Supply 2–3 candidate visuals and short captions for slides, not a finished presentation.
>
> Run smoke tests then a feasible held-out run using the local GPU if available, keeping resource use bounded. Report exact worktree/branch, tests and commands, computed sample sizes/results and plot paths, blockers or unrun checks. As soon as you identify the worktree, report its absolute path in chat. Write a small local phase2-status.md in your Phase II directory with current state and update it to COMPLETE or BLOCKED at the end so James can verify. Leave files local for Gregor to review.

</details>
