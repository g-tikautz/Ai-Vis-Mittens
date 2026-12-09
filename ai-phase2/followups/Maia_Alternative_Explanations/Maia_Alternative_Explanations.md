# Maia-2: What else might explain the knight preference?

## 1. Is it a single fixed bonus for Nf6, or can the model relearn the preference?

Keep the Maia-2 backbone frozen. Use the same game splits, sample counts and Black-to-move positions as the earlier matched-head test. For each training game, one later position is shared. In the comparison arms, we add either an opening example after a first move other than 1.e4, or one more later example from the very same game. Neither arm sees the board after 1.e4. Each run uses 12 epochs, with the original head or a deliberately reset head as specified below. Three 80/20 game splits have overlapping test sets; ranges describe repeatability, not confidence intervals.

For the two-knight reset, we replace the two scores with their per-position mean before training. Only those two output rows can change; every other score is left untouched. For the balanced arm, we weight the two knight labels to equal total weight when both moves are legal. We do not change other labels. This changes their marginal training weight, not whether they are equally common in every board context. The full reset gives every move a fresh zero-initialized linear output, using the same frozen features.

### Held-out reply to 1.e4

The pair rank asks only whether Nf6 is scored above Nc6. Top Nf6 asks whether Nf6 beats every legal move. Move agreement compares the top legal prediction with the move the human actually played.

| Checkpoint | Test | Nf6 over Nc6 (range across splits) | Top Nf6 | Human move agreement | Later move agreement |
|---|---|---:|---:|---:|---:|
| Blitz | Original Maia-2 | 100.0% | 100.0% | 2.0% | 54.0% |
| Blitz | Adjust original move scores, later data only | 100.0% | 53.4% | 5.9% | 51.9% |
| Blitz | Adjust original move scores, opening data included | 100.0% | 0.0% | 37.0% | 52.3% |
| Blitz | Adjust only one constant per move | 100.0% | 100.0% | 2.0% | 53.9% |
| Blitz | Reset knight scores to a tie, natural labels incl. openings | 100.0% | 0.0% | 3.0% | 52.1% |
| Blitz | Reset knight scores to a tie, balanced labels incl. openings | 49.3% (44.7%–53.7%) | 0.0% | 3.0% | 51.5% |
| Blitz | Reset knight scores to a tie, balanced labels, later only | 100.0% | 100.0% | 2.0% | 52.6% |
| Blitz | Rebuild entire move head, opening data included | 90.7% (85.7%–98.6%) | 0.0% | 35.5% | 44.9% |
| Blitz | Rebuild entire move head, later data only | 100.0% | 0.0% | 6.9% | 46.0% |
| Rapid | Original Maia-2 | 100.0% | 100.0% | 1.7% | 49.4% |
| Rapid | Adjust original move scores, later data only | 87.8% (76.3%–100.0%) | 87.8% | 1.6% | 47.4% |
| Rapid | Adjust original move scores, opening data included | 100.0% | 0.0% | 44.1% | 47.5% |
| Rapid | Adjust only one constant per move | 100.0% | 100.0% | 1.7% | 49.3% |
| Rapid | Reset knight scores to a tie, natural labels incl. openings | 100.0% | 71.8% | 2.8% | 46.9% |
| Rapid | Reset knight scores to a tie, balanced labels incl. openings | 81.5% (77.0%–84.2%) | 34.7% | 15.9% | 47.2% |
| Rapid | Reset knight scores to a tie, balanced labels, later only | 89.9% (81.1%–100.0%) | 89.9% | 1.4% | 47.3% |
| Rapid | Rebuild entire move head, opening data included | 100.0% | 5.3% | 39.7% | 39.0% |
| Rapid | Rebuild entire move head, later data only | 95.9% (87.6%–100.0%) | 67.3% | 5.7% | 39.0% |

## 2. Does Maia prefer every move on the kingside?

No. On the exact board after 1.e4, both checkpoints prefer the kingside knight for both knight destinations but prefer the queenside rook pawn one-square push. For the mirrored f/c pawn pair, the two checkpoints disagree sharply. Keeping lower-ranked moves separate from top choice matters: none of these pawn moves was the top prediction after 1.e4.

| Black’s candidate pair after 1.e4 | Blitz: kingside scores higher | Rapid: kingside scores higher |
|---|---:|---:|
| Nf6 vs Nc6 | 100.0% | 100.0% |
| Nh6 vs Na6 | 100.0% | 100.0% |
| h6 vs a6 | 0.0% | 0.0% |
| g5 vs b5 | 100.0% | 100.0% |
| f5 vs c5 | 100.0% | 0.0% |
| e5 vs d5 | 43.5% | 99.4% |

Same board, ratings drawn from the actual Phase I games: Blitz n=3,913, Rapid n=2,165. The output CSV also includes the full first-reply cohort (n=10,000), the initial board and White’s next turn. Repeated boards are treated as game observations with their recorded rating inputs, not as thousands of distinct positions.

## What this does not establish

These are interventions on frozen, already-trained models, not counterfactual retraining of Maia-2. They test what can be fixed or relearned at the move head. They cannot cleanly divide the original tendency among training data, learned backbone features, and their interaction. Reweighting the reply labels is a diagnostic, not a recommended correction.
