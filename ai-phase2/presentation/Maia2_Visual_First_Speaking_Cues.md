# Maia-2 segment: speaking cues

Slides 1–11 ≈ 4½ min. Press N in the deck to see these on screen. Bracketed parts are yours to fill in.

## 1. Problem: input → output (0:00–0:25)

For centuries, people have searched for the best chess move. Maia-2 does something else: it guesses what a person will actually play. It learned from rated games on Lichess and is a neural network combining a convolutional part with attention. Input: a board plus both players' ratings. Output: every legal move, ranked. On the opening board, its number one is this knight move.

*Technical note:* Maia-2: CNN + attention, conditioned on both players' ratings; trained on rated Lichess games (Blitz and Rapid variants). 20 legal moves in the starting position. Ranks 2–20 are shown generically on purpose: only rank 1 is used later.

## 2. The knight's L-jump (0:25–0:45)

That piece is the knight, the horse. It moves in an L: two squares forward, one sideways. And it can jump: here, over its own pawn. Keep this move in mind.

*Technical note:* g1–f3. Click the board or press R to replay.

## 3. Phase I mismatch (0:45–1:05)

In Phase I we compared Maia's top guess with the move people really played. One mismatch kept coming back: on move one, most people push a centre pawn, in blue. Maia's top guess is the right knight, in orange.

*Technical note:* Phase I attributes: board, both ratings, Maia's rank-1 move, the move actually played. Blue: e2–e4 (d2–d4 also common). Orange: g1–f3.

## 4. How often (1:05–1:35)

How often? In ten thousand rated games, all starting from the same board, Maia put the knight first every time. People played it 354 times, about one game in 28. That counts top picks, not Maia's confidence. The other pair changed the skill levels Maia is told: its confidence moved, its top pick didn't. They reused the same games, so that's a robustness check, not an independent replication.

*Technical note:* 3.54% human frequency vs 100% rank-1 frequency. Confidence varied across rating pairs; rank 1 stayed the same.

## 5. When it happens (1:35–2:00)

It repeats one move later on Black's side: Maia picks Black's matching knight in 9,965 of ten thousand games; people did it in about a thousand. A few moves later the gap is much smaller. So the mismatch lives at the start, and that set our Phase II question: what inside Maia drives it?

*Technical note:* Black's equivalent knight: g8–f6. White's first move varies across games; the board shown is one example.

## 6. Inside: one square (2:00–2:25)

Maia doesn't see a picture. Inside its convolutional layers, every board square keeps its own signal. [Click] We zoom into one square, the right knight's starting square, and look at its signal inside one processing block. If we change only that, does the guess change?

*Technical note:* Spatial CNN activation: one vector per square at a given block. The grid shading is illustrative, not real values.

## 7. The square edit (2:25–3:00)

Left: the original. Right: the edit. Same board, same legal moves; the knight's jump is still allowed. We changed one internal signal: at one block, the knight square's activation becomes the average of the other 63 squares. Over 128 early positions, the right knight was the top pick among all legal moves 57 times before, and zero times after. So this signal matters for the guess now. It doesn't show why Maia learned it, or that the edit would predict people better.

*Technical note:* Mean-ablation of the g1 activation at one block (mean over the other 63 squares). Metric: right knight rank 1 among ALL legal moves, 57/128 → 0/128. The separate right-vs-left comparison (97 / 5 / 125 of 128) is Backup A; don't merge the two.

## 8. Training clue (3:00–3:15)

Why would Maia learn this? A clue: the published training recipe for the Rapid version skipped the first ten half-moves of every game. The games were still used, just not their openings.

*Technical note:* Ten plies = five moves per player.

## 9. Refit test (3:15–3:50)

We tested the clue. We froze all internal layers and refit only the final move scorer, twice, with equal amounts of data: A, extra later-game examples; B, early examples from other openings. Neither saw the two test boards. Top guesses matching people went from about one in ten to about four in ten, for both Blitz and Rapid. B still ranks the right knight above the left one; other human moves just passed it. So early examples help, but that doesn't prove how the habit formed.

*Technical note:* Held-out boards: after 1.e4 and after 1.d4, unseen by both refits. Top-1 human-move match, later-only vs early-example refit: Blitz 10.2% → 37.6%, Rapid 10.3% → 43.3%. The relative right-over-left knight preference was not removed.

## 10. Zoom back out (3:50–4:10)

Zooming back out: across whole games, one guess kept missing on move one. It's strongest at the very start. One internal square signal carries it right now. Missing opening examples are a supported reason, not a proven one, and they didn't remove the knight preference itself.

*Technical note:* Expectations: opening-specific confirmed; square signal matters confirmed (causal now, not origin); early examples help supported; removal of the right-over-left preference contradicted.

## 11. AI reflection + handoff (4:10–4:35)

On working with AI: it was fast at exploring interventions and drafting visual alternatives. It also suggested a square-by-square attention map, but that attention runs over feature channels, not squares, so the map would have been mislabelled. We switched to spatial CNN activations and controlled edits. The human work was deciding what to compare, what each metric means, and what the evidence can claim. [Optional: one sentence, in your own words, on how your workflow changed between phases.] Over to [other pair].

*Technical note:* Keep the handover to the other pair's own words; don't summarise their conclusions.

## Backup A (if asked)

Comparing only the two knights: the right one outscores the left in 97 of 128 positions. Editing the right knight's square drops that to 5; editing the left knight's square raises it to 125.

*Technical note:* Pairwise right > left metric, not the rank-among-all-moves metric behind 57 → 0.

## Backup B (if asked)

The other pair's rating comparison: other skill levels changed Maia's confidence but not its top pick. Same games, so it's a robustness check, not an independent replication.

*Technical note:* Same 10,000-game sample, different rating pair.

## Backup C (if asked)

A simple reader can find attacked, undefended pieces inside Maia much better than from the raw board. But a related edit also changed other moves, so readable doesn't mean used.

*Technical note:* Linear probe on held-out games: AUC 0.972 at block 5 vs 0.738 on the raw board encoding.
