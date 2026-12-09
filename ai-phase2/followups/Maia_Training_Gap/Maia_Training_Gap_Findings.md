# Why might Maia overpick the kingside knight?

**The leading explanation for the first-reply overpick is a gap in its opening training coverage. It is not a complete explanation for the two-knight ranking.**

The [Maia-2 paper, Appendix B](https://proceedings.neurips.cc/paper_files/paper/2024/file/250190819ff1dda47cd23cecc0c5a69b-Paper-Conference.pdf#page=17) documents excluding the first ten half-moves in the described Rapid training procedure. Both maintained presets ([Rapid](https://github.com/CSSLab/maia2/blob/main/maia2/configs/maia2-training-rapid.yaml), [Blitz](https://github.com/CSSLab/maia2/blob/main/maia2/configs/maia2-training-blitz.yaml)) also skip positions 0–9 in the current training code. This is not a complete training log for the shipped Blitz checkpoint. Later examples could still contain a transposed or repeated board, and the model has no direct move-number input.

## New matched Mac experiment

I froze the model and adjusted only its final move-prediction layer. Both training arms got the same common later positions, the same number of additional examples from the same games, the same optimization schedule and the same original start weights. The only difference was whether those additional examples were **Black’s first replies after openings other than 1.e4** or **more positions from plies 11–23**. Every test game was held out. The exact board after 1.e4 was absent from both training arms, including the later positions. Each result is a mean over three game splits; test sets can overlap, so they are not independent replications.

| Checkpoint | Training condition | After 1.e4: Nf6 top | After 1.e4: Nf6 above Nc6 | After 1.e4: human move matched | After 1.e4: log loss ↓ | Later: human move matched | Later: log loss ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Blitz | Original | 100.0% | 100.0% | 2.0% | 3.88 | 54.0% | 1.42 |
| Blitz | More later positions | 89.7% | 100.0% | 2.7% | 4.18 | 52.3% | 1.45 |
| Blitz | Add first replies | 0.0% | 100.0% | 37.8% | 2.13 | 53.0% | 1.45 |
| Rapid | Original | 100.0% | 100.0% | 1.7% | 3.22 | 49.4% | 1.54 |
| Rapid | More later positions | 94.4% | 94.4% | 1.7% | 3.41 | 48.7% | 1.58 |
| Rapid | Add first replies | 0.0% | 100.0% | 44.1% | 2.01 | 48.7% | 1.58 |

The opening-trained head did **not** make Maia rank Nc6 above Nf6 after e4. It made Maia rank **other legal replies** higher. That separates two questions: why a knight outranks the other knight, and why that knight wins against every legal move. On held-out games across *all* first replies, the opening-trained head improved top-1 human matching from **10.7% to 39.2% (Blitz)** and **10.2% to 42.9% (Rapid)**. Later performance was roughly stable relative to the matched later-only head, but both fitted heads slightly worsened late log loss relative to the original. This is an explanatory test, not a recommended checkpoint.

## What we can rule out

- **Just the mix of opening lines:** the first-reply spike persisted with equal-weight common lines and with all e4 games excluded.
- **A fixed bonus in the final bias term:** setting the two move offsets equal barely changed their relative scores or win rate. This does not rule out a learned preference expressed by the final layer’s weights interacting with its inputs.
- **The activation function alone:** a small ReLU variant preserved the preference; a larger swap gave opposite changes in the two checkpoints and hurt prediction in both. The new positive result requires no activation-function change at all.
- **Simply “Nf6 is the objectively better move”:** the model’s ranking and Stockfish’s sometimes disagree, and Maia’s documented task is to predict a human move, not the best move.
- **Direct access to an opening label or move number:** the official inference inputs are the board, castling/en-passant state, and Elo categories. The board can still indirectly reveal opening context.

**What is still unknown:** missing early training is a supported explanation for the extreme over-selection at top 1, but this experiment does not identify what originally caused the shipped weights to acquire their Nf6-vs-Nc6 ordering. An original-cause test would train otherwise matched models from scratch, toggling only early exposure, while holding the architecture, training-game distribution, auxiliary objectives and compute fixed.

## Reproduce

Python 3.12, Maia-2 0.11.0, PyArrow, official model weights, Phase I position parquet as positions.parquet. Run training_gap_verified.py on Mac MPS (CPU fallback available if MPS is unavailable). Six epochs of Adam at 0.0003; the main network stays frozen and we optimize an additive update to its policy head with a small weight penalty. The archive has the script, aggregate metrics, and chart source, not raw game rows, trained parameters or model weights. Existing project artifacts and the presentation are unchanged.
