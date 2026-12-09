# Why does Maia keep picking the same knight?
## Final solo voice-over and edit cues

**About 4½ minutes.** Use the existing offline showcase and the silent 12-second opener. This is the Maia investigation segment, not the full group recording. The other pair’s verified rating comparison is included; leave room for their remaining results and the group reflection.

### 0:00–0:25 | Chess → predicting people → one weird move

**Picture:** Start on the whole board, without a title card. After the first question, cut to the 12-second opener. Put the title up after the contrast, not before.

> For centuries, people have played chess trying to find a better move. But what if an AI tried to guess your move instead?
>
> That’s what Maia does. In ten thousand games, on the very first move, it predicted the same piece every time: the horse on the right. Fewer than four percent of people played that move.

### 0:25–1:04 | One piece → the same board → different players

**Picture:** On the Start chapter, crop to the two knights. Highlight the two forward squares and the one sideways square as you say them. Then show the opposite knight taking the mirror-image route. Keep each arrow on screen just long enough to follow.

> That horse is a knight. It jumps in an L: two squares forward, one sideways. It can hop right over the pawn in front of it. The knight on the other side can make the same jump in the opposite direction.
>
> In Phase One, we saw this mismatch over and over: a person pushed a pawn into the center, but Maia guessed the right knight.
>
> Was it just the kinds of players we looked at? Our teammates kept the board fixed and looked across ratings. Maia got more confident about the knight as the ratings went up, but it never changed its first choice.
>
> So let’s change the board.

### 1:04–1:43 | Different boards → the first two turns

**Picture:** Cut to Pattern. Show the two bars before showing the timeline. Point to the taller bar only when you clarify what it counts.

> White makes a move. Now it’s Black’s turn, and the board isn’t the same anymore. Yet Maia still picks Black’s equivalent knight almost every time. Real players choose it about one time in ten.
>
> Almost every time doesn’t mean Maia thinks that move is almost certain. It just finished first in the model’s ranking.
>
> Then we looked a few turns further, and the gap nearly disappeared. That narrowed it down: not “Maia always likes knights.” Something unusual is happening right at the start.

### 1:43–2:17 | The opening pattern → what’s inside the model

**Picture:** On Read, start with the definition, then reveal both probe bars together. Don’t narrate AUC. Move on when you’ve made the distinction.

> Could we see what the model was picking up? We tried a simple test: can we read whether a piece is under attack and has nobody protecting it?
>
> A small reader did much better on Maia’s fifth processing step than on the raw board. But when we edited that signal, other moves shifted too. We could read the clue, but we couldn’t tell if Maia was using it in the way we expected.
>
> So we went back to the knight. This time, let’s change one square.

### 2:17–3:23 | One processing step → one square → the opposite square

**Picture:** In Edit, start at **No edit**. Choose **Edit right knight (g1)**. Punch in on **57 → 0** and hold for about two seconds. Pull back, click **Edit left knight (b1)**, then punch in on the lower **97 → 125** counter.

> These are 128 early positions where both knight moves were possible. We don’t touch the chessboards. Inside Maia, at one processing step, we replace the signal at the right knight’s starting square with the average from the other squares.
>
> Watch the first counter. Fifty-seven first choices. Now zero.
>
> That doesn’t mean the left knight suddenly wins every time. The model still has the rest of the board.
>
> Now I’ll do the same thing on the left. Watch the lower number. It’s a race between just the two knights, even if another move comes first overall.
>
> The right knight used to win 97 of those races. Now it wins 125. Same edit, opposite result. We can make the preference move, but that still doesn’t tell us why it’s so strong at the start.

### 3:23–4:30 | One clue in training → the answer

**Picture:** Cut to Refit. Show gray bars before green ones if editing in post. On the final line, return briefly to the two colored knight arrows.

> There’s a clue in the training recipe. The published Rapid version skipped the first five moves by each side. So we kept Maia’s internal layers frozen and changed only the last step that scores each move.
>
> Both versions got the same amount of training data. One saw early positions from other openings. Neither saw the exact two boards we used to test them.
>
> With early examples, Maia went from matching people about one time in ten to around four in ten.
>
> But if you only compare the two knights, the right one still wins. Maia didn’t stop preferring that knight. It started putting other moves ahead of it.
>
> We started by asking whether an AI could guess your move. It got better at that when we showed it more of the part of the game it was missing. But getting the first choice right more often and changing its underlying preference turned out to be two different things.

## Keep the funnel in the edit

- Keep bringing the viewer back to the same board and the two colored arrows. Zoom in as the question gets narrower; pull back at the end.
- Let the next visual answer the previous line’s question. Skip slide titles and chapter numbers in the voice-over.
- Keep extra openings, rating bands, and slider combinations for questions. If you need a tighter cut, shorten the probe result, not the knight explanation or the **57 → 0** pause.
