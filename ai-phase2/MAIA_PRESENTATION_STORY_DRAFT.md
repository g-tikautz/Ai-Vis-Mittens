# Story draft: from the Phase I clue to what we can conclude (AI-aided pair)

Draft, 2026-12-06. This is our pair's segment of the group video, about 3 to 4 minutes, which is a working assumption. It is not slides, and nobody has reviewed it yet. Every number below was rechecked against the local files cited next to it. `[OTHER PAIR]` marks places where the other pair's work goes. We do not guess their results here.

**Opening question (Phase I):** why does Maia-2 say `Nf3` where people play `e4`?
**Closing answer:** that miss is almost entirely the starting board. It belongs to a knight preference in the first few moves, and in this checkpoint that preference runs through the knights' home squares. We can switch it off and on at those squares. That shows where it can be changed, not why Maia learned it.

## Beats

### 1. The clue from Phase I
- **Takeaway:** Maia's best-known opening miss is mostly one position, the starting board.
- **Visual:** the Phase I f3 heatmap and the failure-pairs table (`non-ai-phase1/maia2_square_diff_failures.png`, `slides_phase_1.html`). Say aloud: 6,266 cases of "Maia `Nf3`, human `e4`" (`non-ai-phase1/maia2_opening_failure_pairs.csv`).
- **New fact for the talk:** 6,078 of those 6,266 (97%) are move one. Maia picks `Nf3` in all 10,000 starting positions, while 60.8% of our games open `e4` (recount from `ai-phase1/data/moves_maia_2024-06.parquet`; the README says 61%).
- `[OTHER PAIR]` The heatmap and table are the human-only pair's Phase I work. Credit them here, or let them introduce it.
- **Transition:** "So the famous miss is one board. Is there a real knight habit behind it, or just a quirk on move one?"

### 2. Narrow it down by ply
- **Takeaway:** the knight preference is real, but it lives in the first few moves.
- **Visual:** Explorer frame 0, the ply bar chart (`ai-phase2/knight_explorer_presentation.html`, blitz rows of `ai-phase2/results/knight_by_ply.csv`). Same figure as `ai-phase2/figures/fig1_knight_excess_by_ply.png`.
- **Numbers (blitz):** Maia's top move is a knight 96 points more often than players at ply 0 and 88 at ply 1. From ply 4 on it is near zero.
- **Numbers (all games):** +12.5 pp [12.2, 12.8] in plies 1 to 9; +0.3 pp [0.0, 0.5] in plies 10 to 23 (`ai-phase2/results/knight_by_plyband.csv`).
- **Training config:** the published config skips the first 10 plies. Say "we infer", because the shipped blitz weights don't prove it (`ai-phase2/README.md`, F1 and caveats).
- **Transition:** "But `e4` vs `Nf3` compares a pawn with a knight. To test a knight preference fairly, we compare two knight moves."

### 3. A fair test: Nf3 vs Nc3
- **Takeaway:** players split evenly between the two knights. Maia leans hard to the kingside one.
- **Visual:** Explorer frame 1, the two matched dot grids for the same 128 positions.
- **Sample:** 128 blitz positions, plies 1 to 9, one per game, both `Nf3` and `Nc3` legal, real ratings (`ai-phase2/p2_04_knight_explorer.py`, `get_cohorts`).
- **Players:** 19 `Nf3`, 19 `Nc3`. **Maia's top move:** 57 `Nf3`, 12 `Nc3`. Comparing only the two moves, Maia scores `Nf3` higher in 97 of 128 (story payload in `ai-phase2/knight_story_layers.html`).
- **Transition:** "So where inside the model can we push on this and actually change what it picks?"

### 4. Where can we perturb the model?
- **Takeaway:** we test where an edit changes the choice, not what the model "looks at".
- **Visual:** model flow. Use the layer row in Explorer frame 2 (board input → Stem, Block 1 to 5, Last CNN map → attention → move scores). Say in one line that attention works over 8 feature maps, not squares, so we don't use attention maps (`ai-phase2/README.md`, Architecture).
- **The edit:** at one square and one layer, we blend that square's activations (all channels) toward the average of the other 63 squares. At 100% they are replaced by that average. So "100%" describes the internal edit, not a 100% drop in probability.
- **Probes and saliency (one sentence, no more):** probes show the middle CNN blocks hold rich board information (hanging pieces readable at AUC up to 0.95 to 0.97, against 0.72 to 0.74 from the raw input). Saliency for misses looks like saliency for hits, apart from lower confidence. Neither tells us what the model uses, so we intervene (`ai-phase2/figures/fig2_probes_by_layer.png`, `fig3_ig_knight_hit_vs_miss.png`; README F2, F3).
- **Transition:** "Let's edit the kingside knight's home square, g1, at Block 3."

### 5. The reveal: edit g1, then the b1 mirror
- **Takeaway:** editing g1 removes `Nf3` as Maia's top move. Editing b1 pushes the other way.
- **Visual:** Explorer frame 2. Click **Edit g1 at Block 3**, then click the **b1** square.

**Edit g1 at Block 3, 100%** (`ai-phase2/results/knight_mixed.json`, matches `knight_counts.json`):

| What we read | Before | After | Change |
|---|---|---|---|
| `Nf3` is Maia's highest-ranked legal move | 57 of 128 (44.5%) | 0 (0.0%) | −44.5 pp |
| `Nf3` scores above `Nc3` (head-to-head) | 97 (75.8%) | 5 (3.9%) | 92 positions switched, 0 the other way |
| Mean score gap `Nf3` − `Nc3` | +0.68 | −4.02 | −4.70, 95% CI −4.86 to −4.55 |

- **Who takes over the top spot:** `Nc3` becomes Maia's top move in only 40 of 128. In the other 88 a different legal move goes to the top. So the edit does not simply swap in `Nc3`.

**b1 (mirror)** (same file):

| What we read | Before | After |
|---|---|---|
| `Nf3` is the top legal move | 57 | 67 |
| `Nf3` above `Nc3` | 97 | 125 (28 switched to `Nf3`) |
| Mean gap change | | +4.32 |

- **Transition:** "So the preference runs through the knights' own home squares. What does that let us claim?"

### 6. What we can conclude, and the answer
- **Takeaway:** we found where the preference can be changed in this model, not why it exists.
- **Visual:** Explorer frame 3 (Limits). Optional backup: `ai-phase2/figures/fig4_perturb_nf3_e4.png`, if someone asks about `e4` directly.
- **What we claim:** sensitivity in this blitz checkpoint, on this cohort, under this edit. It is not why Maia learned the habit, not proof that the training gap caused it, and not a fix: the edit does not make Maia more human, and we never tested that.
- **Answer to the opening question:** Maia says `Nf3` on move one because of a knight preference that lives in the first few plies. Inside the network that preference depends on activity at g1. In the original `e4` test, zeroing g1 cut the `Nf3`-over-`e4` gap by 6.0 logits in all 1,500 positions, and zeroing e2 raised it by 5.8 (`ai-phase2/results/perturb_nf3_e4_gap.csv`, block 3).
- **GenAI reflection, concrete:**
  - In Phase I, GenAI gave us breadth fast, but its code had silent bugs (eval mode) and it produced results faster than we could read them (`ai_reflection_midpoint.md`).
  - In Phase II, Claude Code ran the whole pipeline on our PC with checks we asked for: the instrumented model equals the untouched one (difference 0.0, `ai-phase2/results/smoke.json`).
  - We had to make the key calls ourselves: drop attention maps, switch to `Nf3` vs `Nc3`, insist on counts per position instead of averages, and fix how "50%/100%" is worded.
  - Its own checks found a near-tie where one count shifts by one position with GPU batch size. That is documented (`ai-phase2/knight_explorer_presentation-status.md`).
  - `[Confirm before recording: which of these we checked by hand.]`
- `[OTHER PAIR]` Their Phase II question, visuals and finding, and how the two pairs' approaches compare. Add only from their own material.

## Rehearsal script (about 3:30, our pair only)

> **[Phase I heatmap]** In Phase I the clearest miss was this: Maia says knight to f3 where people play e4, more than six thousand times. When we looked again, almost all of those are the very first move. Maia plays Nf3 on every starting board, and most of our players open e4.
>
> **[Frame 0, ply chart]** So is there a real knight habit, or just move one? By ply, Maia picks a knight about ninety points more often than players on the first two moves, and from ply four on the gap is basically gone. The habit sits in the first few moves. The published training setup seems to skip exactly those, though we can't prove that for this checkpoint.
>
> **[Frame 1, dot grids]** e4 against Nf3 is a pawn against a knight, so for a fair test we take two knight moves. These are 128 early blitz positions where both Nf3 and Nc3 were legal. Players chose each one 19 times. Maia's top move is Nf3 57 times and Nc3 only 12.
>
> **[Frame 2, layer row]** So where inside the model can we change that? Maia runs the board through a stack of CNN layers before attention, and attention works on feature maps, not squares, so attention maps can't show us squares. Instead we edit one square at one layer. At 100% we replace that square's activations with the average of the other squares. That's an edit inside the network, not "100% less likely". Our probes and saliency maps told us the middle layers hold a lot of board information, but not what Maia actually uses. That's why we intervene.
>
> **[Click "Edit g1 at Block 3"]** We edit g1, where the kingside knight starts, at Block 3. Before, Nf3 is Maia's highest-ranked legal move in 57 of 128 positions. After, in none. Separately, in the head-to-head, Nf3 beat Nc3 in 97 positions and now in only 5. And Nc3 doesn't just take over: it becomes the top move in 40, and other moves take the rest.
>
> **[Click b1]** Now the mirror. Edit b1, the queenside knight's square, and it goes the other way: Nf3 now wins the head-to-head in 125 of 128.
>
> **[Frame 3, Limits]** So what can we say? In this model the early Nf3 habit runs through the knights' home squares, and we can move it there. That's a place where the preference can be changed. It doesn't say why Maia learned it, and it doesn't make Maia more human. And our opening question has an answer: the famous Nf3-for-e4 miss is the first move, part of an early knight habit that this network carries at g1.
>
> On AI: it built and ran far more than we could have in the time. The decisions that made the story honest were ours: dropping attention maps, picking the fair two-knight test, and asking for real counts instead of averages.
>
> `[OTHER PAIR handover line]`

## Decisions for the talk

- **Live step:** the b1 mirror. It is a built-in control: an edit at the other knight's square pushes the opposite way, so we are not just breaking the model.
- **Backup instead of live: one strength change.** After the g1 preset, click 50 under Block 3: top move 57 → 3, head-to-head 97 → 23, gap change −1.76. At 25%: 57 → 45 and 97 → 88.

## Move to backup (keep it out of the 3 to 4 minutes)

- Strength changes and mixed presets. All seven layers at 100% give 97 → 1 and a gap change of −5.56, only a little more than Block 3 alone, so the effect levels off.
- The starting-board case (one board, a result, not a rate).
- The `e4` ablation figure `fig4` (g1 −6.0, e2 +5.8, f3 and mirror squares near the null range).
- Full probe curves (`fig2`) and the IG panels (`fig3`, `fig3b`, `fig3c`).
- Confidence intervals and the all-games vs blitz split. The near-tie note.
- Method details (cohort selection, 2,863 measured settings, "Not measured" mixes).

## Before recording

- [ ] A team review of numbers and code. Nothing in Phase II is reviewed yet (`ai-phase2/phase2-status.md`).
- [ ] Agree with the other pair on who presents the Phase I heatmap, and fill in the `[OTHER PAIR]` slots.
- [ ] A static model-flow graphic doesn't exist yet. The Explorer's layer row stands in for it.
- [ ] Time the script out loud. Cut beat 4's probe sentence first if we run over.
