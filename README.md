# Team Mittens: Why does Maia-2 miss the human move?

AI and Visualization · JKU · Winter 2026 · Vis4AI

We studied where Maia-2 disagrees with human chess players, whether those disagreements are actually bad moves, and what happens when we intervene on the model’s opening-knight preference.

## Start here

| Item | What it shows |
|---|---|
| [Final recording (10:00)](https://drive.google.com/file/d/1jmWeaTY1ZMttWphX14RH4yomO3ahr75k/view?usp=sharing) | The two-phase investigation, with the original visualizations and the joint-knight experiment. |
| [Live HTML deck](presentation/final/Mittens_Maia2_Both_Knights_Deck.html) · [PDF](presentation/final/Mittens_Maia2_Both_Knights_Deck.pdf) | Download the HTML for the interactive talk; use the PDF as the static backup. |
| [Knight Explorer](presentation/final/Knight_Explorer_v6_Both_Knights.html) | Compare edits to internal activations and see how move scores and rankings change. |
| [Speaking cues](presentation/final/Speaking_Cues_10min.md) · [Presentation guide](presentation/final/README.md) | Timed narration, keyboard controls, and the distinctions to keep clear in the demo. |

## Task, model and data

- **Task:** Predict what a human will play. A *miss* is a mismatch with the recorded human move, not necessarily poor chess.
- **Model:** [Maia-2](https://github.com/CSSLab/maia2), with pretrained Blitz and Rapid checkpoints. It uses the board and both players’ rating buckets to score legal moves; it does not see the clock or move history.
- **Data:** 10,000 rated standard Blitz/Rapid games from the [June 2024 Lichess database](https://database.lichess.org/), selected from games with engine evaluations. This gives 676,579 positions, including 669,759 with more than one legal move. Both ratings are 600–2800, and games have at least 20 half-moves. Stockfish at depth 12 evaluated the top, human and Maia moves on a stratified sample of 24,000 positions. Selection limits generalization, and positions in the same game are not independent.
- **Approach:** Phase I looked at inputs and predictions. Phase II used saliency, activation probes and controlled edits to test which explanations the evidence supports. The pairs swapped AI-aided and human-only roles.

## Evidence by phase and pair

| Phase and pair | Entry point | What it contains |
|---|---|---|
| I · AI-aided · Pavao and Gergely | [Failure Atlas](ai-phase1/ai_phase1_out/maia2_failure_atlas.html) · [Analysis notebooks and scripts](ai-phase1/) | Explore when Maia misses, then use Stockfish and positional sharpness to distinguish mistakes from good alternatives. |
| I · Human-only · Gregor and Romeo | [Phase I notebook](non-ai-phase1/code-phase1.ipynb) · [Figures and tables](non-ai-phase1/) | Compare failure rates by game phase and time pressure, and use square heatmaps to locate the opening pattern. |
| II · AI-aided · Gregor and Romeo | [Methods and results](ai-phase2/README.md) · [Findings notebook](ai-phase2/maia2_phase2_findings.ipynb) | Trace opening knight preference, test what layers encode, and edit square activations to measure changes in move rankings. |
| II · Human-only · Pavao and Gergely | [Q1: opening preference and saliency](non-ai-phase2/q1_nf3.ipynb) · [Q2: poor-move probes](non-ai-phase2/Phase2-Q2-v2.ipynb) | Compare the opening preference by recorded rating, then test whether internal signals distinguish poor human and Maia moves. |

## What we found

- **Disagreement is not the same as bad chess.** In the Phase I Stockfish sample, 40% of Maia misses were equally good alternatives; 17% were misses where Maia’s move was poor and the human move was sound.
- **The opening preference is visible before any intervention.** On the same starting board across recorded ratings, Maia ranked the right knight first while people usually pushed the center pawn. In the 128 early Blitz boards, the unedited right knight outranked the left on 97 boards, but was first among *all* legal moves on 57.
- **Changing the model’s internal values changes its choices.** Editing both knight squares together yields a 62–66 head-to-head split; neither knight ranks first overall on any of the 128 boards. This shows sensitivity to the specified edit, not why the checkpoint learned the preference.

## Reproduce or inspect further

| File or directory | What it contains |
|---|---|
| [Phase I inference script](ai-phase1/run_maia.py) | Regenerates shared Maia-2 predictions; the large predictions file is not tracked. |
| [Phase II analysis](ai-phase2/README.md) | Setup, provenance, method and results for the AI-aided analysis. |
| [Joint-knight run](ai-phase2/joint_knight_edit/README.md) | Exact intervention, cohort, result tables and prerequisites for the original run. |
| [Measured joint-knight results](ai-phase2/joint_knight_edit/Mittens_Maia2_Joint_Knight_Edit_Results.json) · [Reproducer](ai-phase2/joint_knight_edit/Mittens_Maia2_Joint_Knight_Edit.py) | Original measured outputs and the script that generated them; neither was regenerated for packaging. |
| [Intermediate experiments](ai-phase2/followups/README.md) | Opening controls, refits, alternative explanations and results that informed the final story. |
| [Human-only Phase II findings](non-ai-phase2/FINDINGS.md) · [Process notes](non-ai-phase2/process_notes.md) | Interpretation of the notebooks and the checks that changed the analysis. |

## Team and AI documentation

| File | What it contains |
|---|---|
| [Team info](team-info.json) | Course team roster. |
| [Phase II workload](workload.json) | Four equal shares of 25% each, confirmed by Gregor for Phase II. |
| [AI interaction index](ai-interactions/README.md) | Separate Phase I and II records of AI uses, problems and human checks. |
| [Phase I midpoint reflection](ai_reflection_midpoint.md) | The original AI-aided pair’s account of their process and conclusions. |
| [Phase II and final reflection](ai_reflection_final.md) | How the two pairs worked across phases and where human verification mattered. |
| [Handoff](FINAL_SUBMISSION_STATUS.md) · [Validation](presentation/final/VALIDATION.md) | Exact source commits, checks run, and the few points still needing team confirmation. |

<details>
<summary>Phase I archive: progress video, findings and setup</summary>

[Phase I progress-update video (4:22)](https://drive.google.com/file/d/10iCEhxn686TU112FLxBlrJO6P4LKW_je/view?usp=sharing)

## Phase I results in short

Overall: top-1 accuracy 49.8 %, top-3 78.0 %, top-5 87.8 % on non-forced positions.

**Human-only pair** (phase, time pressure, board geometry)

- Failure depends on the game phase: opening 55 %, middlegame 49 %, endgame 45 %.
- Time pressure has almost no effect in the middlegame and endgame: 48 % with more than a minute left, 46 % with 30 to 60 s, 47 % with under 30 s.
- The per-square heatmaps show where the disagreement sits. In the opening Maia-2 sends pieces to f3 far more often than humans do, while humans push the central pawns to c4, d4, e4 and f4.
- The single most common opening failure is Maia-2 predicting `Nf3` where the human plays `e4` (6,266 cases, 4.7 % of all opening failures). Maia-2 gives the human move only 2.5 % there.

**AI-aided pair** (what kind of failure, and is it an error?)

- Failure types: 28.3 % near misses (human move ranked 2 or 3), 19.0 % far misses, 2.9 % confident misses (Maia at least 60 % sure and the human move outside the top 3). The extra opening failures are far misses.
- Maia-2 is slightly overconfident in every Elo group (ECE 0.037 to 0.053), most in the opening (0.055) and for players rated 2000 and above.
- Maia-2 fails on 44 % of good human moves but on 77 % of blunders. It models typical play much better than human error.
- Stockfish check on 24,000 positions: only **17 % of misses are real Maia errors**. 40 % are equally good alternatives, 25 % are human errors where Maia's move was sound, 18 % are cases where both moves are inaccurate.
- Maia-2 cannot see the clock or the move history. Recaptures fail in only 8 to 15 % of cases, other moves in 47 to 59 %. Maia's uncertainty tracks human think-time only weakly (Spearman 0.13 to 0.29 outside the opening).
- Style bias over all positions: in the opening Maia-2 plays 8.9 percentage points more knight moves and 10.3 points fewer pawn moves than humans. It predicts captures 3.6 to 6.4 points too often in every phase.
- Failure is partly predictable from the situation alone: AUC 0.70 from position, player and clock features, 0.77 when Maia's own confidence is added.

**What we took into Phase II.** Maia-2 fails on 95 % of first moves, because it prefers `Nf3` in the starting position while 61 % of our games start with `e4`. The predictions match the official `maia2` inference function on a 2,000-position sample, so this looks like model behaviour, but we still want to rule out an input-encoding problem before we build on it. Without the first move the opening failure rate is 54 % instead of 55 %.

```bash
pip install maia2 chess zstandard pandas pyarrow requests tqdm scikit-learn plotly matplotlib seaborn
python ai-phase1/run_maia.py
```

The Stockfish section of the Phase I hypothesis notebook requires the `stockfish` binary on PATH.

</details>
