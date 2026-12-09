# Maia-2 Phase II: What the model sees and why it keeps picking the knight

This is our pair’s part of the AI & Visualization project. We started with a Phase I observation: Maia-2 often predicted **Nf3** where a human played **e4**. In Phase II, we looked at when the pattern appeared, what chess concepts were readable in the model, and what happened when we changed its internal activations or refit its move-scoring layer.

**Takeaway:** The mismatch is concentrated at the start of the game. Maia’s deeper layers make some chess concepts easier to read, but that doesn’t guarantee good move predictions on those early positions. Adding opening examples improved the top prediction without necessarily changing which knight ranked higher.

## What we found

| Question | Result |
| --- | --- |
| Where did the Phase I mismatch come from? | **6,078 of 6,266** Nf3-for-e4 misses (97%) were on White’s first move. Maia picked 1.Nf3 in all 10,000 starting-board evaluations at the recorded ratings. |
| Was it just the starting board or the opening mix? | On Black’s first reply, Maia’s top move was **Nf6 in 9,965/10,000 games**, versus **1,003/10,000** human choices. Giving common opening lines equal weight barely changed the excess. It shrank sharply after the first reply and could reverse in specific lines. |
| What can we read from the layers? | On **6,689 positions from 1,312 held-out games**, a linear probe for an opposing hanging piece went from **0.738 AUC at the input to 0.972 at Block 5**. The rule was a non-king piece attacked and undefended. The probe for the mover’s own hanging pieces improved too (**0.723 → 0.936**). Material balance was already easy to read at the input; a rough king-safety proxy improved (**R² 0.570 → 0.758**). |
| Does changing a layer affect the prediction? | On **128 early Blitz positions** where both knight moves were legal, replacing the g1 activation at Block 3 with the average over the other squares dropped Nf3 from **57 top picks to 0**. Its head-to-head wins over Nc3 dropped from **97 to 5**. Editing b1 pushed the head-to-head ranking the opposite way (**97 → 125**). In this experiment we show squares from the mover’s perspective, so Black’s Nf6 and Nc6 are displayed as Nf3 and Nc3. |
| Does early training coverage matter? | The [Maia-2 paper, Appendix B](https://proceedings.neurips.cc/paper_files/paper/2024/file/250190819ff1dda47cd23cecc0c5a69b-Paper-Conference.pdf#page=17) documents that Rapid training skipped the first ten half-moves. We froze the backbone and refit only the move-scoring layer, comparing equally sized training sets with early replies or later positions from the same games. Neither arm saw the board after **1.e4**. With early examples, the share of top Nf6 predictions on that held-out board went from **100% in the original model to 0%** in both checkpoints. Human-move agreement rose from about **2% to 38% (Blitz) and 44% (Rapid)**. Nf6 still outranked Nc6: other moves moved ahead of both. The training history of the released Blitz checkpoint was not verified. |

### What the controls ruled out

- **A fixed bonus for Nf6 isn’t enough to explain it.** Equalizing the original output bias barely changed the ranking. After resetting the two knight scores to a tie and refitting with equally weighted knight labels, later positions brought the preference back on the unseen 1.e4 board (**100% Blitz / 90% Rapid**). Including early positions reduced it (**49% / 82%**).
- **It’s not a preference for every kingside move.** After 1.e4, both checkpoints favored Nh6 over Na6 but a6 over h6. Blitz favored f5 over c5; Rapid did the opposite. Opening context mattered, but rating, castling-right flags, and Stockfish move strength did not explain the pattern on their own.
- **The edit depends on where it is applied.** The same activation change at g1 and b1 moved the knight scores in opposite directions; f3 and c3 controls barely changed them. Swapping the knight features or changing ReLU did not yield a simple explanation. Effects from multiple layers were not additive.
- **The diagnostics are not fixes.** A strong g1 edit reduced the unwanted choice but worsened human-move prediction overall. Attribution maps for correct and incorrect early knight predictions looked broadly similar. Here “incorrect” means Maia predicted a different move from the human, not that it played bad chess.

## How we’d tell the story

Budget **about 3½–4 minutes** for our segment. Keep the sequence simple: **notice → zoom in → read → intervene → explain**.

1. **Notice:** Open with the Phase I Nf3-versus-e4 miss. Reveal that 97% of those misses came on the first move.
2. **Zoom in:** Compare Maia and humans on Black’s first reply, then show how quickly the gap shrinks. Say **“top pick,” not “99.7% probability.”**
3. **Read:** Show the hanging-piece probe by layer, with material as the control. “We can read this from the model. That doesn’t tell us whether it uses it.”
4. **Intervene:** In the Knight Explorer, select Block 3 and g1, then switch to b1. Use the **57 → 0** top-pick counter for the reveal. Make clear that zero Nf3 picks does not mean every position now gets Nc3.
5. **Explain:** Close with the early-vs-later refit. Early examples changed which move won overall, but didn’t erase the ranking between the knights. This points to a training-coverage explanation for the top-pick failure; it doesn’t prove the origin of the knight preference.

## Follow-up: Does reading the hanging-piece signal tell us how Maia decides?

We trained a new square-level probe and tested it on 600 held-out games per checkpoint. On these positions, each with a legal capture of a defended and an undefended piece, the probe ranked the undefended square higher in over 99% of cases.

Strengthening the Block 5 signal at the undefended piece’s square raised the capture’s mean probability from **44.9% to 45.4% in Blitz** and **43.6% to 44.6% in Rapid** at the main edit strength; weakening it moved probabilities the other way. A stronger edit gave a larger change. But editing the destination of a defended capture or an ordinary non-capture pushed those move scores too. And the undefended-capture effect only exceeded equally sized random edits in Rapid, not Blitz. The edit can nudge scores for moves to a square; it is **not specific to hanging pieces**. We’d show this as a short control result, not claim we found a hanging-piece mechanism.

## Completed stress tests

- **Ratings and opening moves:** We crossed all 20 legal first moves with all 121 pairs of rating categories, using 2,420 inputs per checkpoint. Nf6 was the top reply in 100% of Blitz and 94.3% of Rapid inputs. Changing castling-right flags and the notation-only en-passant field did not remove the pattern.
- **Unseen openings:** We held out e4, d4, c4, Nf3, and e4+d4 together in separate tests. Early examples improved human-move agreement in 9 of 10 checkpoint/holdout comparisons and log loss in all 10, versus equally sized later-only refits. With e4 and d4 both held out, agreement rose **10.2% → 37.6% in Blitz** and **10.3% → 43.3% in Rapid**, averaged over two game splits. Nf6 still outranked Nc6. The exception on top-move agreement was Blitz after c4; the simple early move-frequency baseline was competitive on that line.
- **Layer controls:** The same change at g1 and b1 pushed the knight ranking in opposite directions in all five convolution blocks of both tested checkpoints on the early-position sample. In a separate, stricter hanging-piece test, we matched capturer and target piece types and verified legal recapture. The probe still separated the target pairs in 99.1%–100% of the selected cases, but the edit also moved scores for defended captures and quiet moves.

## Recording handoff: White’s first move → Black’s first reply

The [human-only pair’s notebook](https://github.com/g-tikautz/Ai-Vis-Mittens/blob/b16f7f8f74f9f0c55a14103c041893d2e0615901/non-ai-phase2/q1_nf3.ipynb) isolates ratings on the same starting board. On its 10,000 game rows, Maia ranked Nf3 first every time; humans picked Nf3 in 3.54% of games. Maia’s average probability for Nf3 was about 38% below 1100 and 56% at 2000 and above. This is the other pair’s result, not a second independent sample. Confirm the figure and the rest of their segment with them before recording.

**Transition for solo narration:** “On the starting board, changing the rating moved Maia’s confidence, but not its first pick. What happens when we change the board? We looked at Black’s first reply and found the kingside knight was still Maia’s top move almost every time.”

Use the direct Nf3 numbers. The notebook’s e4 chart counts e4 as zero whenever it falls outside the saved top five, so it is not the true mean e4 probability. Use the joint e4+d4 refit chart for the ending rather than the older e4-only graphic.

**Companion files:** [presentation showcase](presentation/Maia2_Presentation_Showcase.html), [findings notebook](maia2_phase2_findings.ipynb), and [stress-test reproducibility snapshot](followups/Maia_PhaseII_Stress_Tests).
