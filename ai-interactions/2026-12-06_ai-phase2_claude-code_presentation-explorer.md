# GenAI interaction record: knight explorer for the presentation

| | |
|---|---|
| Date | 2026-12-06 |
| Tool | Claude Code (desktop app, model Claude Opus 5.5), running locally in the worktree `D:\JKU\Ai-Vis-Mittens-ai-phase2` |
| Output | `ai-phase2/knight_explorer_presentation.html` (built from `knight_explorer_presentation.template.html` by `p2_07_build_presentation.py`); status in `ai-phase2/knight_explorer_presentation-status.md` |
| Human verification | **Not yet done.** I wrote this record myself, and nobody on the team has reviewed the page yet. |

## The prompt

The pair asked me to redesign the Maia-2 knight explorer as a presentation-quality, offline visual story. The request had these parts:

- **Deliverable.** A new canonical file, `knight_explorer_presentation.html`. The older explorers stay as fallbacks.
- **Data.** Reuse the precomputed results and prove the numbers are unchanged. No fake or interpolated outputs, no sums of single-layer edits standing in for joint passes, and no GPU rerun.
- **Story.** Behavior first, then a half-board facing the mover with clean g1→f3 and b1→c3 arrows. Then seven layer toggles with All/Clear, narrated presets and the combined heatmap.
- **Wording and design.** Consistent signs and colors. A plain definition of logits. Honest wording for "50%" (an internal blend toward the other-squares average, not a drop in preference or a win probability). Keyboard access.
- **Process.** Browser checks, a status file for James, and this note.

Two corrections arrived from Gregor while I was working:

1. The page is only for the presentation video and the live talk on PC, so phone layout and phone testing were dropped. The new goal was a check at 1920×1080, with readable labels and no unnecessary scrolling.
2. The desktop flow should snap one chapter at a time like slides, with each chapter a complete frame (headline, key visual, takeaway). The main board and controls must fit without inner scrolling, and optional detail must not make the flow taller. I was to test real mouse-wheel snapping, chapter links, and Page Up/Page Down that does not interfere with the board controls.

## Design decisions

- **Exact data.** I copy the embedded JSON text from `knight_story_layers.html` byte for byte and assert the round trip in the builder. Every number on the page is computed in the browser from that payload, including the preset narrations and the chapter 2 takeaway. If the data did not support the takeaway sentence, the page would show a weaker sentence instead.
- **Behavior chapter.** Two 128-dot grids (players vs Maia's top move) for the same positions. The starting board sits in a separate card labelled "One example, not a sample", so the single fixed board is never mixed with the cohort.
- **Evidence chapter.**
  - The board shows ranks 1 to 4 with coordinates outside the board.
  - Value labels sit in square corners chosen so the arrows never cover a number.
  - The readout shows both logits before and after, the gap change, and a small gap line, all with one teal/orange convention and one color scale (±6.5 logits) on every board.
  - Seven small boards show the same edit at each layer.
- **Experiment chapter.** Each layer is a toggle, and each square is one experiment with the same square edited at every selected layer in one forward pass (taken from the stored joint-pass maps). Three narrated presets lead the demo.
- **Desktop slides.**
  - Each chapter is one screen high with CSS mandatory snap.
  - A small script turns one wheel gesture into one chapter step. Page Up/Page Down and Home/End do the same.
  - The script ignores keys when the strength slider has focus and moves keyboard focus to the new chapter, so board arrow keys never act off screen.
  - Board sizes scale with window height, so each chapter also fits a maximized window with browser bars.
- **Keeping optional detail out of the flow.** I moved the strength slider into the toolbar row, moved All/Clear next to the layer row, gave chapter 3 a compact readout, and replaced the long "Method and data" section with a dialog.

## Corrections during the work

| What happened | What I did |
|---|---|
| The browser pane cannot act on `file://` pages. | I served the folder on `127.0.0.1` only for testing, then stopped the server. |
| Headless Edge screenshots ignored scrolling, so every chapter capture showed the same frame. | For true 1920×1080 frames I used a scratch copy that shows one chapter at a time. The deliverable is not changed by this. |
| Chapter 3 was 36px taller than the 1080 frame, and its toolbar wrapped. | I restructured the controls, widened the content column on large screens and sized boards by window height. |
| The bar measured 53px (border included), so the first snap landed 1px low. | Fixed the bar at exactly 52px. |
| The "Last CNN map" label wrapped onto three lines under its small board. | I stacked the name above the number. |
| With the Method dialog open, the wheel still scrolled the page behind it. | I lock page scrolling while the dialog is open and retested. |
| The builder's own "no em dash" check contained the character. | Replaced it with an escape sequence. |

## Verification

- 43 of 43 numeric checks match values I computed in Python from the original payload.
- Real wheel input at 1920×1080: single notches and 3-notch bursts each moved exactly one chapter down and back up, always aligned to the chapter top.
- Chapter links, Page keys, Home/End, the slider's own Page keys, board arrow keys and the dialog lock all behaved as intended.
- No console messages, no network requests and no horizontal overflow.
- I reviewed true-resolution frames of every chapter.

All tests ran in Chromium on this PC (the app's browser pane and headless Edge), not on the presentation machine. The full list and limitations are in the status file.

## What I did not do

- I did not commit, push, merge or submit anything, and did not access Moodle or any account.
- I did not change Phase I files, the other pair's work, or the older explorers.
- I did not write the team's reflection.

---

## Revision 2 (2026-12-06, about 21:20 WEST): four frames and per-position counts

| | |
|---|---|
| Output | `ai-phase2/knight_explorer_presentation.html` (rebuilt), `ai-phase2/p2_08_knight_counts.py` and `ai-phase2/results/knight_counts.json` (new), `ai-phase2/knight_explorer_presentation_v1_five_chapters.html` (fallback of the previous build) |
| Human verification | **Not yet done.** I wrote this section myself, and nobody on the team has reviewed the revision yet. |

### The prompts

Gregor approved folding the example into the Experiment view and cutting the Evidence view. The pasted brief asked me to:

- leave four snap frames (Question → Behavior → Experiment → Limits) with all numbering and references corrected;
- open the Experiment on the same board used for layer testing, with both arrows and a before/after reveal or a one-click "Edit g1" preset;
- use the 128-position cohort, Block 3 at 100%, baseline +0.68 → −4.02 (change −4.70), and say that what flips is the relative score, not a probability;
- keep the seven toggles and the joint heatmap in that same frame, without turning the removed view into a second dashboard;
- keep the design, the measured payload byte for byte, all fallbacks, offline use and PC snap-scrolling;
- test wheel and Page keys across all four frames at 1920×1080, plus the reveal, the controls, clipping and the console;
- update the status file and this note.

While I was working, Gregor added a second request: show how often the preference actually changes, not only the mean gap.

- Put "Nf3 ranked above Nc3" before → after up front (baseline 97/128).
- Show "Nf3 is Maia's top move among all legal moves" (baseline 57/128) as a quieter second metric, with a legal-move mask.
- Show the paired flips in both directions.
- Count only from per-position logits, never from averages, colors or a sigmoid of the mean.
- Check whether `p2_06_knight_layers.py` already had per-position results. If not, rerun the same local pipeline, at least for the guided g1 presets and a b1 comparator.
- Estimate the runtime first, keep the original payload byte-identical, and add counts as a separate payload.
- Say so explicitly where counts are missing, and treat the starting board as one result, not a rate.

### What I decided

- **Cut Evidence and open on the reveal.** The Experiment frame now starts unedited, with arrows on. The first click, "Edit g1 at Block 3", is the reveal. The b1 comparator is one click on the board instead of a separate view, and the other two presets follow. I did not move the seven small per-layer boards into the frame. The layer toggles already answer the same question, and adding the boards would have made the second dashboard the brief warned against.
- **Counts needed a rerun.** `p2_06` and the story payload store only mean logits per layer subset, so no honest count could be derived from them. I wrote `p2_08_knight_counts.py`:
  - It reuses the same cohorts, checkpoint, Elo, editor and joint passes, and counts five things per setting: Nf3 above Nc3, flips to Nc3, flips to Nf3, Nf3 top, and Nc3 top.
  - "Top" is the arg-max after setting illegal moves to −inf.
  - The `--estimate` run predicted under a minute per cohort, so I ran the full sweep (all 127 layer subsets × 2 strengths × 32 squares) instead of only the guided cases. It took about 0.7 min per cohort on the local GPU.
- **Separate payload.** The counts live in `results/knight_counts.json` and are embedded as their own `count-data` script. The story payload is still copied byte for byte. The builder refuses to build unless the count baselines equal the stored head-to-head and top-move numbers and the flip bookkeeping holds everywhere.
- **Count-first readout.**
  - The big number is "97 → 5 of 128", with "92 switched to Nc3 · 0 switched to Nf3" under it.
  - A smaller line below gives the legal-move top-move count (57 → 0, Nc3 12 → 40), so the audience does not mistake "ranked above Nc3" for "best move".
  - The mean logit table stays underneath as the measured scores.
  - The starting board shows "yes → no" and is labelled as a single result, not a rate.
  - A setting without counts would show an explicit "not evaluated" note. The full sweep means no setting needs it now.
- **Fallback.** I saved the previous five-chapter build as `knight_explorer_presentation_v1_five_chapters.html` and checked that its payload still matches the source.

### Corrections during the work

| What happened | What I did |
|---|---|
| After a preset, the Experiment frame overflowed a 953px-high window by about 80px. | Shortened the lede, moved the readout heading into one "where" line, and added small trims for short windows. |
| Quick Page Down presses during a scroll animation were lost. | Made the presses stack on the animation target. |
| In the final click test, the g1 preset narration stayed on screen after I clicked b1, so the text described a different square from the numbers. | The narration now resets when the square changes away from the preset's square. I rebuilt and retested. |
| The g1 tile sometimes looked uncolored in the hidden pane and in headless captures. | I traced this to the frozen 0.25 s color transition and confirmed the computed color. No page change was needed. |
| One of my own test selectors read the wrong nav link and made the highlight look wrong. | I fixed the selector. The page was correct. |

### Verification

- **Story payload:** byte-identical (410,849 chars).
- **Counts payload:** the embedded JSON equals `results/knight_counts.json`.
- **Baselines:** 97 / 57 / 12 for the 128 positions; 1 / 1 / 0 for the starting board.
- **Guided cases:** for six cases (g1 and b1 at Block 3 100%, g1 at Block 3 50%, g1 early three at 50%, g1 and b1 with all seven at 100%), unbatched passes equal the batched sweep. Means from the count passes match the published layer maps within 0.007.
- **UI vs data:** all 16,384 UI settings render values equal to the payloads.
- **Navigation at 1920×1080:** real wheel input (single notches and bursts) and Page Up/Page Down/Home/End moved exactly one frame per step across all four frames, aligned, with the correct nav highlight. Rechecked after the last rebuild.
- **Controls:** real clicks on the reveal, all three presets, the b1 comparator, single toggles, All seven, No edit, both strengths, both cohorts and the arrow toggle all gave the expected numbers.
- **Layout and console:** no clipping or horizontal overflow, and no console errors from the current build.
- **Limits of the testing:** all tests ran in Chromium on this PC. Details and limitations are in the status file.

### What I did not do

- I did not commit, push, merge or submit anything, did not install dependencies, and used no extra paid credits.
- The GPU work was the one local counts run described above. I did not repeat the original layer sweep.
- I did not change Phase I files, the other pair's work, or the older explorers.
- I did not write the team's reflection.

---

## Revision 3 (2026-12-06, about 22:35 WEST): per-layer strengths

**Human verification: not yet done.** I wrote this section myself.

**Prompt.** The feedback was that two strengths (50/100%) are too few and the weight should be visible under each layer without clicking. The request:
- a directly adjustable strength under each layer (at least 0/25/50/75/100%, 0% = off), with layers allowed to differ;
- before → after counts with % and percentage-point changes, especially Nf3 as the top legal move, kept distinct from Nf3 merely outranking Nc3;
- no interpolation, additivity or substituted settings;
- estimate the cost of the full grid before choosing a design;
- keep four frames, the g1 reveal, b1, the v2 fallback, and local-only work.

**What I decided**
- **Design.** I timed the GPU run first. The full 5^7 grid would take about 9 hours and roughly 100 MB of data, too much for a standalone page. So I measured every setting with 1 to 3 edited layers at any strengths, every layer set at one shared strength, and three mixed presets (2,863 settings, about 16 min).
- **Unmeasured mixes.** They say "Not measured" and show no numbers, instead of being disabled. This keeps the sliders free to move.
- **Two metrics side by side.** I put the top-legal-move count first and the two-move comparison second, each with %, pp and flips.
- **Score sources.** Where the original layer data has the exact setting, I show its scores unchanged. Other settings use the means from the same passes as their counts.
- **Fallback.** I saved v2 byte for byte.

**Corrections**
- One of 20 direct GPU checks differed from the sweep by a single position. I traced it to a near-tie (Nc3 vs Bc4, 0.0005 logits apart) that flips with GPU batch layout. I documented it rather than hiding it, and the builder now allows at most a one-position difference outside the cases shown on the page.
- My parity test first flagged 20 false failures (a floating-point tolerance on values like 31.25%). The page was correct, so I fixed the test.
- In the hidden app pane, smooth scrolling stalled, so `#experiment` links did not land. Page loads now land on the linked frame instantly.
- The starting board's "yes → no" wrapped onto two lines, so I made it smaller.

**Verification.** Story payload byte-identical; mix payload equal to its file; all 254 overlapping settings equal v2; 28,630 rendered settings match the data; known case 97 → 5 and top 57 → 0. Wheel, Page keys, slider keys and clicks were tested at 1080p, the file was opened from `file://`, and no console errors appeared. Details are in the status file.

I did not commit, push, merge or submit anything, and used only the local GPU.
