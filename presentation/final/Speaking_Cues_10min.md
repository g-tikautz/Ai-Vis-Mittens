# Mittens: 10:00 speaking cues (both-knights version)

Corrected recording cue at about 8:16: unedited Nf3 outranks Nc3 on 97 of 128 boards, never 97%. After the simultaneous edit, 62/66 is head-to-head; 0/0/128 is top legal Nf3/Nc3/other.

One line per beat; press → for the next beat. N shows these cues on screen, T starts the timer. Times are planned starts.

## 1. Title (0:00–0:15)
- **0:00** We are Mittens. Two phases, two pairs, one question about a chess model that kept making the same guess.
  - _Note:_ Pairs swapped roles: Gregor/Romeo human-only in Phase I, GenAI in Phase II; Pavao/Gergely the reverse.

## 2. Chess for non-players (0:15–0:50)
- **0:15** Chess engines search for the best move. Maia-2 does something else: it predicts the move a person will play.
- **0:24** Meet the knight. It jumps in an L: two squares up, one to the side.
- **0:33** White has two of them. The right one goes to f3, the left one to c3.
- **0:41** Most people open with a centre pawn instead. Maia sees the board and both ratings and scores every legal move.
  - _Note:_ Maia-2 = CNN + attention, conditioned on both ratings, trained on rated Lichess games.

## 3. Phase I: the Failure Atlas (0:50–1:10)
- **0:50** Phase one asked: where does Maia miss the human move? This is the original Failure Atlas from the GenAI pair.
- **1:00** Across 669,759 positions, its top guess misses half the time.
  - _Note:_ Unedited screenshot of ai-phase1/ai_phase1_out/maia2_failure_atlas.html at f2c2db9 (blob 3e4cf61).

## 4. Phase I: is a miss a mistake? (1:10–1:50)
- **1:10** But is a miss a mistake? Stockfish checks both moves. Here by game phase.
- **1:20** Now we switch the condition to position sharpness.
- **1:27** In flat positions, a third of all positions are equally good alternatives.
- **1:40** In sharp positions, almost none. Many misses are fair disagreements, not errors.
  - _Note:_ 33.9% (flat) vs 0.8% (sharp) are shares of ALL sampled positions. The Atlas headline 40% is the share of MISSES. Different denominators.
  - _Note:_ Real dropdown click captured: phase → sharp_bin.

## 5. Phase I: opening pattern (1:50–2:25)
- **1:50** Our human-only heatmap: red where people move, blue where Maia predicts. In the opening one square stands out.
- **2:02** f3. Maia sends a knight there; people push centre pawns.
- **2:12** The top failure pair is Nf3 for e4. 6,078 of those 6,266 misses are move one.
  - _Note:_ Heatmap and failure-pair CSV are original Phase I files (non-ai-phase1).

## 6. Phase II: move one (2:25–2:55)
- **2:25** Phase two started there. Pavao and Gergely took the first move of all 10,000 games: people play e4 61 percent of the time, Nf3 under four.
- **2:37** Maia ranks Nf3 first on every single one.
- **2:46** Across the recorded rating groups its confidence moves, from 0.38 to 0.56, but the top pick never does.
  - _Note:_ Recorded Elo groups from the same games, not an active rating sweep: a robustness check, not a replication.

## 7. Phase II: input check and error probe (2:55–3:35)
- **2:55** Is the input broken? Their gradient saliency says no: Nf3 lights up the knight and its neighbours, e4 lights up e2 and e4. The board is read correctly. It is a clue, not a cause.
- **3:13** Their second technique probed Maia’s activations for poor moves. Above chance, but similar for Maia’s and the human’s poor moves.
- **3:27** So it encodes hard positions, not awareness of its own errors.
  - _Note:_ Blitz block 2, k=128, activations only: poor-Maia-move AUC 0.611, poor-human-move AUC 0.628; permutation nulls centred on 0.50.

## 8. Phase II: narrow by turn (3:35–3:55)
- **3:35** Our side narrowed it by turn. Maia picks a knight 96 points more often than people on White’s first move, 88 on Black’s first reply.
- **3:45** From turn three on, the surplus is close to zero.
  - _Note:_ Any knight move, 6,560 Blitz games. Black’s first reply is its own experiment; we do not merge it with White’s move one.

## 9. Phase II: a fair test (3:55–4:25)
- **3:55** Nf3 against e4 compares a knight with a pawn. So we compare the two knights, on 128 early boards where both are legal. People: 19 and 19.
- **4:05** Maia’s top move: Nf3 57 times, Nc3 12.
- **4:14** Head to head, Maia scores Nf3 above Nc3 on 97 of 128.
  - _Note:_ Two different metrics from here on: first among ALL legal moves (57) vs only the two knights (97).

## 10. Probes: readable by block (4:25–5:05)
- **4:25** What do the blocks make readable? A linear probe, scored on held-out games.
- **4:33** Is an opponent piece hanging? The raw board gives 0.74, and so does the same network with untrained weights.
- **4:45** The trained blocks climb to 0.97 at Block 5.
- **4:56** Readable does not mean used, so next we intervene.
  - _Note:_ 6,689 test positions from 1,312 held-out games. We do not assign a unique meaning to each block.

## 11. The edit (5:05–5:40)
- **5:05** Maia’s flow: board, a convolutional stem, five blocks, a last map, then attention, then move scores.
- **5:14** At one block we take one square, the right knight’s home g1, and its vector across all channels.
- **5:24** We blend it: zero percent leaves it, one hundred percent replaces it with the average of the other 63 squares. Then we rerun the rest of the model.
- **5:32** Why squares? Attention here runs over eight feature maps, not over squares.
  - _Note:_ No square or piece is removed; weights and legal moves are unchanged. Eval mode. One joint forward pass.

## 12. Knight Explorer: the starting board (5:40–6:30)
- **5:40** This is the Knight Explorer, live, on one real starting board. Above the knights are Maia’s scores: Nf3 11.72, Nc3 10.34.
- **5:54** Edit g1 at Block 3 by 25 percent: 11.35 against 10.46. Closer.
- **6:06** Fifty percent: 9.49 against 10.52. The other knight leads.
- **6:18** Full strength: 5.84 against 9.91.
  - _Note:_ Archived logits, no interpolation: 11.71653/10.33721 · 11.35325/10.45677 · 9.49440/10.52099 · 5.83659/9.91264.
  - _Note:_ Any slider mix that was not measured shows dashes and “Not measured”.

## 13. Knight Explorer: 128 boards (6:30–7:00)
- **6:30** Now the 128 early boards. Unedited, Nf3 is first on 57 and beats Nc3 on 97.
- **6:42** The g1 edit: Nf3 is first on none, and wins the knight race on only 5. Nc3 is first on just 40; other moves take the rest.
  - _Note:_ 57→0 is first among ALL legal moves; 97→5 is Nf3 vs Nc3 only. Mean gap +0.68 → −4.02.

## 14. Both knights at once (7:00–7:45)
- **7:00** What if we edit both knights at once, g1 and b1, in the same pass? Do the effects cancel?
- **7:14** They do not cancel. Both scores fall, to 5.60 and 5.23, and move closer together.
- **7:30** And on this board neither knight wins any more: the top move becomes the pawn push d2 to d4.
  - _Note:_ Joint edit: g1 and b1 replaced in one pass, each by the mean of the other 63 squares; both means from the original Block 3 tensor. Not an average of the single g1 and b1 results.
  - _Note:_ Joint run: Nf3 5.599772, Nc3 5.230287, top d4 (same run unedited 11.716556 / 10.337226). Its unedited and g1 logits differ from the Explorer archive by at most 0.003.
  - _Note:_ Only Block 3 at 100% was run jointly: no joint heatmap, no other joint strengths.

## 15. Two different scoreboards (7:45–8:10)
- **7:45** On the 128 boards, first among all legal moves: neither knight, on all 128.
- **7:55** Knight against knight only: 62 to 66. Close to a coin flip.
- **8:03** d4 is the most common new pick, on 42 boards, not all.
  - _Note:_ 62/66 is Nf3 vs Nc3 only; 0 · 0 · 128 is first among ALL legal moves. No ties.
  - _Note:_ Mean gap +0.124655 is slightly positive although fewer boards favour Nf3: a few large gaps pull the mean.
  - _Note:_ d2d4 in mover-relative coordinates, 42/128. Do not claim d4 wins every board, that the edit is better or more human, or that it proves where the habit was learned.

## 16. g1 at all seven CNN sites (8:10–8:30)
- **8:10** Is Block 3 special? Unedited, Nf3 outranks Nc3 on 97 of 128 boards.
- **8:17** At half strength: 11 to 41, depending on the site.
- **8:23** At full strength: 5 or 6 everywhere.
  - _Note:_ Exact measured single-site settings from knight_mixed.json; no additivity assumed. b1-only control (125 at every site) is in the backup.

## 17. Boundary: the refit (8:30–8:52)
- **8:30** Could missing opening data explain it? We refit only the final layer, on Black’s first reply.
- **8:38** Early examples lift agreement from about one in ten to about four in ten.
- **8:45** But Nf6 still beats Nc6 on every held-out set.
  - _Note:_ Held-out 1.e4 and 1.d4. Blitz 10.2%→37.6%, Rapid 10.3%→43.3%; two overlapping splits. Blitz training history is unverified. Different experiment from White’s move one.

## 18. Conclusion (8:52–9:16)
- **8:52** So: why does Maia miss so often on move one?
- **8:58** Phase one: many misses are fair alternatives, and the opening miss is Nf3.
- **9:05** Phase two: the board is read correctly, and edits at the knights’ home squares move the choice.
- **9:11** That is sensitivity in this checkpoint. Not why it was learned, and not a fix.
  - _Note:_ Do not claim improvement or a learned correction.

## 19. GenAI reflection (9:16–9:52)
- **9:16** GenAI made both pairs faster. The checks stayed ours.
- **9:22** In phase one, generated code forgot evaluation mode. Nothing crashed; a sanity cell caught it.
- **9:32** In phase two, the AI drafted a per-square attention map, but attention runs over feature maps, so we edited CNN squares.
- **9:42** Without GenAI, the human-only pairs fit one technique per question and caught their own slips.
  - _Note:_ Sources: ai_reflection_midpoint.md; Gergely’s Claude log; 2026-12-06 interaction records; non-ai-phase2 process notes. Slip example: Elo groups sorted alphabetically.

## 20. Close (9:52–10:00)
- **9:52** Maia predicts people well, except for one knight on move one. Thank you.

## 21. Backup: controls and sensitivity (backup, not timed)
- **backup** Only if asked. b1 alone pushes the other way: 125 to 3. A common other-62 mean gives the same picture: 63 to 65, neither knight first, d4 on the starting board.
  - _Note:_ Common-62 starting board: 5.553401 / 5.180738, top d4. Mean gap +0.126624.

Planned: 600 s in 20 timed slides. Spoken words: 912 (about 91 per minute over 10:00, plus one deliberate pause).
