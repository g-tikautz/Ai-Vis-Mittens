# Is Maia’s knight preference just the openings it sees?

**No for Black’s first reply. After that, the opening line matters much more.**

## The first reply dominates

I reran both official Maia-2 checkpoints on all 27,666 Phase I positions after White’s first move through Black’s second move where both knight moves of interest were legal. I compared Maia’s top legal move with what the player actually played on the **same position**, using their actual ratings.

In the 10,000 first replies, Maia’s top prediction was **Nf6 in 9,965**, versus **1,003** human Nf6 choices. Maia chose Nc6 in 35 compared with 160 for humans. For common White openings, the excess holds after giving each exact line equal weight. Removing 1.e4 entirely still leaves a first-reply model-minus-human gap of **+78.4 pp (Blitz)** and **+75.1 pp (Rapid)**.

Define the gap as **[(Maia top kingside knight − Maia top queenside knight) − (human kingside knight − human queenside knight)]**, where each term is a rate over *all* eligible positions, not just moves by one of the knights. The Black analogs are Nf6 and Nc6. Positive is excess kingside skew in top picks relative to players. This is not the head-to-head rank comparison or total knight probability.

| Checkpoint | Turn | Eligible positions | Observed gap | Equal-weight common lines (95% interval) | Common lines with positive gap |
|---|---|---:|---:|---:|---:|
| Blitz | Black’s first reply | 6,560 | +90.9 pp | +89.7 pp [+87.5, +91.9] | 8/8 |
| Blitz | White’s next move | 6,273 | +10.3 pp | +23.0 pp [+19.7, +26.2] | 13/20 |
| Blitz | Black’s next move | 5,293 | +3.7 pp | +5.9 pp [+2.5, +9.2] | 12/19 |
| Rapid | Black’s first reply | 3,440 | +90.8 pp | +87.2 pp [+83.6, +90.7] | 4/4 |
| Rapid | White’s next move | 3,318 | +7.5 pp | +13.2 pp [+10.0, +16.4] | 6/9 |
| Rapid | Black’s next move | 2,782 | -8.5 pp | +5.2 pp [-0.5, +11.1] | 4/10 |

The first-reply spike is not an artifact of having lots of e4 games. After that reply, the observed aggregate excess is only **+7.3 pp in Blitz and +0.2 pp in Rapid**. The first reply strongly influences the pooled result; later lines can have either sign.

## Like-for-like examples after Black’s first reply

- **1.e4 e5:** in Blitz, Maia’s excess kingside margin is **−42.4 pp** over 1,510 positions. The top legal predictions are *less* kingside-skewed than the players at this exact line, even though a fixed-rating head-to-head can still rank Nf3 higher.
- **1.e4 d5:** in Blitz, **+0.7 pp** over 292 positions, close to the observed human margin.
- **1.d4 Nf6:** in Blitz, **+82.8 pp** over 465 positions. The preference remains strong relative to humans.
- **Controlled legal sweep, both ratings 1500:** after 1.d4 the model ranks Nf3 above Nc3 in **12/12 Blitz and 11/12 Rapid** pawn replies. After 1.c4 it does so in **0/12 in both**. This sweep measures head-to-head ranking, not top picks against all legal moves.

A useful check: the pooled **probability** gap for the two moves relative to humans is only +3.9 pp in Blitz and −3.8 pp in Rapid. Maia can rank a move first too often without assigning it overwhelming probability.

## Method and limitations

All eligible observations from the existing 10,000 analyzed June 2024 Phase I games, plies 1–3 (zero-indexed, where ply 0 is White’s opening move). Both knights must remain on their home squares with both candidate moves legal. Exact lines are sequences of preceding played moves, not ECO names assigned later. The same models score the same board positions in eval mode, with native legality and recorded Elo buckets. Common-line reweighting gives each exact prefix with ≥50 eligible positions per checkpoint equal weight within a turn; it is not the global opening distribution. The intervals are 1,200 paired game bootstrap resamples with fixed target weights on the selected common lines; unadjusted descriptive comparisons. No new games were collected, and no claim is made about training causes or the model’s accuracy in other openings.

**For the talk:** “It was not just the mix of openings. Maia reached for the kingside knight on almost every first reply; one move later, which line we were in mattered a lot more.” Use this right before the internal g1/b1 experiment if it fits.

[Phase I dataset](https://github.com/g-tikautz/Ai-Vis-Mittens#dataset) · [Official Maia-2 implementation](https://github.com/CSSLab/maia2). Mac Apple Silicon MPS, Maia-2 0.11.0. Archive includes the scripts, exact-line aggregates, and visual source; no original game rows or model weights. Put the Phase I position file at positions.parquet and run within_opening.py, summarize_within_opening.py, then draw_within_opening.py using Python 3.12 with Maia-2 and PyArrow. The controlled-opening CSVs are included under context_followup.
