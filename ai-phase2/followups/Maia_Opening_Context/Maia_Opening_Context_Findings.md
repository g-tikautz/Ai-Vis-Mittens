# What changes Maia’s preference across openings?

**It is a context-sensitive tendency, not a rule that Maia always prefers Nf3.** The home-square mechanism from the previous test tells us how a change inside the model can shift the ranking. This follow-up tests what can shift it on the board, without editing the model.

## One legal pawn reply can flip the result

We evaluated 120 legal two-ply openings at 1500/1500 with official Blitz and Rapid weights. In each comparison, White’s first move stays fixed, and we change only Black’s reply.

| Position after two half-moves | Blitz: Nf3 minus Nc3 | Rapid: Nf3 minus Nc3 | Stockfish gap (centipawns) |
|---|---:|---:|---:|
| 1.e4 e5 | +0.29 | +0.80 | +18 |
| 1.e4 d5 | −1.38 | −2.18 | -67 |
| 1.d4 e5 | +1.69 | +1.09 | -48 |
| 1.d4 d5 | +0.58 | −0.07 | +22 |

The edit to the position is causal for the measured model response: same rating inputs, same legal knight pair, one different pawn reply. It changes the rest of the board and available alternatives, so it does not isolate a particular chess concept. The results are selected examples from the sweep, not claims about average effects. Maia’s gap is in logits, and Stockfish’s is a different scale measuring chess strength, not human choice. The two can agree (e4 e5 vs e4 d5) or diverge (d4 e5).

## Does the pattern mostly track the better chess move?

I compared the two moves with [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19), searching each root move separately at 300,000 nodes, on 1,500 early Phase I positions (160 different normalized board states across both cohorts). Each board state counts equally within its cohort below, so recurring early positions cannot dominate. Within a board state I average Maia’s rate over that position’s game-specific rating inputs.

| Checkpoint | Approximate engine comparison | Different boards | Maia ranks Nf3 above Nc3 |
|---|---|---:|---:|
| Blitz | Nc3 +20 cp | 20 | 55.0% |
| Blitz | Within 20 cp | 54 | 63.0% |
| Blitz | Nf3 +20 cp | 48 | 86.3% |
| Rapid | Nc3 +20 cp | 23 | 43.5% |
| Rapid | Within 20 cp | 46 | 69.4% |
| Rapid | Nf3 +20 cp | 37 | 75.0% |

Maia’s preference tracks some differences in engine evaluation, but it does not simply reproduce them. Shallow results were unstable, which is why the table uses the deeper searches. On sampled states evaluated at both 60k and 300k nodes, the game-weighted sign agreement was 95–96%; threshold membership can still change. The four showcase positions were also searched at two million nodes per candidate. This is a comparator, not ground truth or Maia’s training objective.

## Is it mainly the castling flag or a fixed side?

- **Castling-right flags don’t explain it away.** On the same early positions, turning off all four flags leaves Nf3 ahead on 87.2% of Blitz and 85.1% of Rapid boards, versus 77.7% and 75.5% originally; these flag edits make human-move log loss substantially worse. All four rights are present on virtually all early boards here, so changes are a stress test, not a natural opening distribution.
- **File reflection is checkpoint-dependent and out of distribution.** With rights off in both conditions and legal move sets verified to mirror exactly, the fixed g-file move still leads in 91.7% of the reflected Blitz boards (87.2% unreflected), but only 44.0% in Rapid (85.1% unreflected). The mirrored early board has the king and queen on unusual files, and human-move matching is poor with castling rights removed. This is not a clean proof that one checkpoint learned a fixed coordinate rule.

**For the talk:** keep the same-activation/different-square visual for the internal mechanism. Use the pawn-reply example as a short follow-up if it fits: “Where the knight starts matters, but the rest of the board can still flip the model’s preference.” No changes were made to the Explorer or script.

### Reproduce

Use the [Phase I dataset](https://github.com/g-tikautz/Ai-Vis-Mittens#dataset) and [official Maia-2 implementation](https://github.com/CSSLab/maia2), with Python 3.12, Maia-2 0.11.0, PyArrow, and official Stockfish 19 for Apple Silicon. The archive has the scripts, the legal-branch score CSVs, the chart SVG, and aggregate results, but no raw records or model weights. Put the Phase I position file at positions.parquet and the engine at stockfish-test/stockfish/stockfish-macos-universal. Run context_followup.py, stockfish_context.py, stockfish_context_300k.py, stockfish_context_examples.py, summarize_opening.py, and draw_opening_context.py. The model tests were done on Apple Silicon MPS; the engine passes used the Mac CPU.
