# Maia-2 Phase II: What held up after the stress tests

**Main finding:** Maia-2 repeatedly ranks the kingside knight first in very early positions. That is not the same as giving it nearly all the probability. Showing the frozen model early examples makes its top choices more human-like, but does not erase the ranking between the two knights.

## 1. The first-reply mismatch is broad, not universal

On the 10,000 observed Phase I first replies, Maia picked Nf6 9,965 times versus 1,003 human choices. On a separate synthetic grid of every legal White first move × every pair of 11 rating categories, the original checkpoint put Nf6 first in **100.0% of Blitz** and **94.3% of Rapid** inputs (2,420 per checkpoint). Neither castling-right flags nor the notation-only en-passant field removed the pattern. Ratings and flags can still change individual scores.

## 2. Early-training results generalize, with limits

We held out e4, d4, c4, Nf3, and e4+d4 together, on both checkpoints and two overlapping game splits. Neither training arm saw the exact held-out board(s). The early-examples refit improved the probability assigned to actual human moves (lower log loss) in **10/10** comparisons and improved top-move agreement in **9/10** compared with a size- and game-matched later-only refit. The simple baseline that predicts from early move counts without looking at the board was still competitive: the early refit beat it in **9/10** on log loss and **8/10** on top choice.

| Held-out first move | Blitz: later only → with early examples | Rapid: later only → with early examples |
| --- | ---: | ---: |
| e4 | 3.0% → 38.1% | 1.6% → 44.0% |
| d4 | 26.3% → 42.7% | 31.0% → 41.6% |
| c4 | 17.6% → 13.8% | 20.5% → 26.0% |
| Nf3 | 29.9% → 32.3% | 12.0% → 24.0% |
| e4+d4 | 10.2% → 37.6% | 10.3% → 43.3% |

Numbers are agreement with the actual human move, averaged across two splits; c4 and Nf3 have the smallest samples. c4 is a useful counterexample: early exposure worsened Blitz top-move agreement but improved log loss. **Nf6 still outranked Nc6 on all held-out sets in the early-examples refit.** This is evidence for an opening-data coverage issue in top-pick behavior, not a reconstruction of how the original model learned the preference.

## 3. What we can read is not necessarily what the model uses

- **Knights:** Applying the same activation change at g1 and b1 pushed the two moves in opposite directions in **10/10 block/checkpoint combinations** on early positions. Earlier destination-square controls were much smaller. This supports a spatial effect, not a claim that Block 3 is the only layer responsible.
- **Hanging pieces:** On a stricter game-held-out test (350 cases per checkpoint, equal types for both capturer and target, checked legal recapture), the square-level probe distinguished the two targets in **99.1%–100.0%** of selected pairs across all five tested convolution blocks. Editing the direction shifted scores for undefended captures, defended captures and quiet moves. We did not isolate a hanging-piece-specific mechanism. This selected pair test is distinct from the original board-level probe, whose improvement across layers is still useful to show.

## What goes in the video

Open with the by-ply cliff, use the board-level hanging-piece curve to show what becomes more readable, and demonstrate the knight-square edit live. Close with the two paired results: **early examples improve agreement with human moves; the knight ranking can survive.** Keep detailed rating, metadata, random-direction and low-sample controls as backup.
