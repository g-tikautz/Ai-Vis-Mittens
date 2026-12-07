# Hanging-piece follow-up: Does changing the probe signal change Maia’s move choice?

We tested the direction that a new square-level probe reads from Block 5. It is related to, but not the same as, the earlier board-level hanging-piece probe. No model weights changed.

**Setup.** For each checkpoint, we fit on 1,500 games and tested on 600 different games, using one position per game (half-moves 24–100). Every selected position offered both a legal capture of an undefended opposing piece and a legal capture of a defended opposing piece. The probe learned to rank the undefended destination over the defended one using the two activation vectors. We measured the same legal moves before and after independently adding or subtracting the learned direction at one square. The main dose was one training-set standard deviation of the activation projected onto that direction; we also tested three standard deviations. Six random directions, each orthogonal to the probe direction, used the same edit norm.

## Results: capture of an undefended piece

| Checkpoint | Probe picks the undefended square | Weaken signal (1 SD) | Original model | Strengthen signal (1 SD) | Weaken / strengthen (3 SD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blitz | 99.67% | 44.39% | 44.92% | 45.44% | 43.26% / 46.44% |
| Rapid | 99.17% | 42.61% | 43.62% | 44.58% | 40.45% / 46.39% |

The move columns are **mean probability for the chosen capture**, not frequency with which it became the top move. Changing the probe direction moved the output probabilities while the aggregate rate of top picks moved little.

## Controls: it is not specific to hanging targets

The table uses the signed change in natural-log move probability, measured as half the difference between the positive and negative 1-SD edits. These effects compare moves with very different starting probabilities; do not read them as percentage points or relative changes in top-move accuracy. Brackets give percentile bootstrap intervals across the 600 games, conditional on the fitted direction and the fixed six random controls.

| Checkpoint | Undefended capture | Defended capture | Quiet move to an edited empty destination | Undefended vs mean absolute random response |
| --- | ---: | ---: | ---: | ---: |
| Blitz | +0.033 [+0.030, +0.036] | +0.118 [+0.113, +0.122] | +0.105 [+0.101, +0.109] | -0.004 [-0.005, -0.002] |
| Rapid | +0.059 [+0.054, +0.064] | +0.198 [+0.193, +0.204] | +0.192 [+0.187, +0.197] | +0.031 [+0.028, +0.034] |

Editing an unrelated empty square barely shifted the undefended capture. Editing the defended capture’s destination boosted that capture too. The defended capture had a lower original probability, which helps explain why its relative log-probability change can look larger. In a separate control we edited the destination of a legal quiet move and measured that quiet move itself. For the random comparison, the last column subtracts the mean absolute response over six equally sized random directions from the absolute response along the probe direction.

**Presentation takeaway:** We can read whether a capturable piece is undefended from Block 5. When we edit that signal at a square, we can move the corresponding move scores, but the edit is not exclusive to hanging pieces. It is not proof that Maia makes the same conceptual calculation a human does.

**Scope:** These are selected non-check positions with both types of captures, not all games or a measure of chess quality. “Defended” uses a board-attack rule, not a full exchange calculation. A direction fitted to distinguish these examples may also encode piece, occupancy, and tactical features. A broader replication should control material trade and repeat across independently fitted directions.
