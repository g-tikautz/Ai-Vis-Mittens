# Knight explorer presentation: status

**State: v3 READY (2026-12-06 22:34 WEST).** Per-layer strengths. Built and browser-checked by the AI; no human has reviewed it yet. Nothing committed.

- **Deliverable:** `knight_explorer_presentation.html` (4,375,751 bytes, standalone, offline; runs from `file://`). Rebuild: `.venv/Scripts/python.exe ai-phase2/p2_07_build_presentation.py`.
- **New data:** `p2_09_knight_mixed.py` → `results/knight_mixed.json` (3,905,572 bytes; log `logs/p2_09_knight_mixed.log`). Same cohorts, blitz checkpoint, real Elo, editor and one joint forward pass per setting as v2.
- **Fallback:** `knight_explorer_presentation_v2_four_frames.html` (byte-identical copy of the verified v2 build). v1 and the older explorers are untouched.

**Scope.** Four snap frames as before. In Experiment, each layer has its own slider with the value shown under it (0/25/50/75/100%; 0% = off). Two metrics side by side: "Nf3 is Maia's top legal move" (illegal moves masked) and "Nf3 merely outranks Nc3", each before → after with % and percentage points, plus flips and Nc3 top. The heatmap stays.

**Measured design.** The full 5^7 grid was estimated at about 7.4 h + 1.3 h of GPU time and about 100 MB of data, so it was not run. Measured (2,863 settings × 32 squares, 16 min):
- any 1 to 3 layers at any strengths;
- any number of layers at one shared strength;
- presets "Ramp 25→100%" and "Block 3 100% + rest 25%" (plus Ramp-out, which is measured but has no button).

Any other mix shows **Not measured**, with no numbers and a hatched board. Nothing is interpolated, added up or substituted.

**Data parity**
- Story payload byte-identical (410,849 chars). Embedded mix payload equals `knight_mixed.json`.
- All 254 shared 50%/100% settings equal the v2 counts, in both cohorts and on all 32 squares (checked in p2_09 and again in the builder).
- Mean logits match the original maps within 0.0078.
- 19 of 20 direct (unbatched) GPU checks equal the sweep, including g1 at Block 3 (97 → 5, top 57 → 0), b1 (97 → 125, top 57 → 67) and all mixed presets.
- One extra check (g1 Block 3 100% + Stem 25%) differs by one position: Nc3 is top in 39 (unbatched) vs 38 (sweep). That position's Nc3 and Bc4 logits are 0.0005 apart, and the two GPU batch layouts differ by up to 0.03 logits. The page shows the sweep value. Counts at such near-ties can shift by ±1 with batch layout.

**Tests (app browser pane, Chromium, 1920×1080)**
- Readout vs payload: 28,630 settings (all 2,863 × 5 squares × 2 cohorts), 0 mismatches. 400 sampled unmeasured mixes all labelled "Not measured" with no numbers.
- Real clicks: g1 reveal, b1, Stem 25 + B3 100 (measured pair), + B2 75 (triple), + B5 50 (correctly not measured), all five presets, starting board.
- Slider keys: arrows, Home and End change the slider. Page Down from a focused slider pages without changing it.
- Wheel: 1 notch, 3-notch burst, 1 notch, and extra at the end, then the same upward; each step moves one frame, aligned. Page keys, Home and End also aligned.
- Fit: tallest Experiment state 997 of 1,028px at 1080, and 864 of 901px at 1920×953. No horizontal overflow.
- No console errors from v3 and no network requests besides the page. `#experiment` links now land directly on the frame.
- 1080p frames reviewed via headless Edge.
- Limits: Chromium only; the pane was hidden, so animations were judged by landing position after waiting.

**Recording:** Question → Behavior → Experiment (before state → **Edit g1 at Block 3** → click **b1** → drag a second layer to 25% → **Ramp 25→100%**) → Limits.

---

**v2 state: READY, four-frame revision with per-position counts (2026-12-06 21:18 WEST).** Built and browser-checked by the AI. No human has reviewed it yet.

This replaces the five-frame READY of earlier on 2026-12-06 (kept below under "Previous revision"). Gregor approved folding the example into the Experiment frame and cutting the Evidence chapter. Gregor then asked for counts of how often the preference actually changes, not only the mean logit gap.

## Files

- **Deliverable:** `ai-phase2/knight_explorer_presentation.html` (696,217 bytes) in the worktree `D:\JKU\Ai-Vis-Mittens-ai-phase2` (branch `ai-phase2-maia2-interp`, nothing committed).
- **Open:** double-click the file. It runs offline in Edge or Chrome, with no CDN, network, server, GPU or install.
- **Target:** PC, for the presentation video and the live talk. Best at 1920×1080 in fullscreen (F11). A maximized window with browser bars (about 1920×953) also fits.
- **Source and rebuild:** `ai-phase2/knight_explorer_presentation.template.html` plus `ai-phase2/p2_07_build_presentation.py`. Rebuild from the worktree root with `.venv/Scripts/python.exe ai-phase2/p2_07_build_presentation.py`.
- **Counts:** `ai-phase2/p2_08_knight_counts.py` (new) wrote `ai-phase2/results/knight_counts.json` (230,006 bytes). The builder embeds it as a separate `count-data` payload.
- **Fallbacks, untouched:**
  - `knight_explorer_presentation_v1_five_chapters.html` is the previous five-chapter build. Its story payload still equals the source.
  - `knight_story_layers.html`, `knight_story.html`, `knight_explorer.html`.

## Recording sequence (about 2 minutes)

One wheel notch or one Page Down moves exactly one frame.

1. **0 Question.** Headline and the knight-excess-by-ply chart.
2. **1 Behavior.** The two dot grids: players 19 Nf3 / 19 Nc3, Maia 57 / 12 as top move. Maia scores Nf3 above Nc3 in 97 of 128 positions.
3. **2 Experiment.** The frame opens in the before state:
   - Board with the g1→f3 and b1→c3 arrows. The readout shows **97** of 128 (Nf3 ranked above Nc3), top move 57 / 12, and gap +0.68.
   - Click **Edit g1 at Block 3**. Readout: **97 → 5**, "92 switched to Nc3 · 0 switched to Nf3", top move 57 → 0 (Nc3 top 12 → 40), mean gap +0.68 → −4.02 (change −4.70, 95% CI −4.86 to −4.55). Say it plainly: what flips is the relative score of the two moves, not a probability, and Nf3 was not always the best legal move to begin with (57 of 128).
   - Optionally click **b1** on the board for the comparator: 97 → 125, 0 / 28 switched, top move 57 → 67, change +4.32.
   - Click **Three early layers at 50%** (97 → 6; Block 3 alone at 50% leaves 23), then **All seven at 100%** (97 → 1; mean change only grows from −4.70 to −5.56).
   - Optional: toggle single layers, **All seven** / **No edit**, the Strength 50% / 100% switch, **Starting board**, **Hide arrows**.
4. **3 Limits.** Read the headline. Open **Method and data** only if someone asks.

## What changed in this revision

- **Four frames:** Question → Behavior → Experiment → Limits. The Evidence chapter and its code are removed. The nav, kickers (1 to 3), the Limits text, the Method dialog wording ("In the experiment...") and the "Earlier views" links are all updated. The page has 0 references to "chapter 2/3" or `#evidence`.
- **Experiment opens on the reveal board.** It starts with no layers edited and arrows on, so the first click is the before/after reveal. The seven toggles, both strengths, both cohorts and the joint heatmap stay in the same frame. There is no second dashboard.
- **Counts first.** The large metric is "Maia ranks Nf3 above Nc3: before → after of 128", with the paired flips in both directions underneath. A quieter second line shows "Nf3 is Maia's top move among all legal moves", where illegal moves are masked out before the arg-max. Mean logits stay in the table below.
- **Starting board** is labelled "one fixed board: a single result, not a rate" and shows yes/no, never a percentage.
- **Missing counts:** if a setting has no counts, the readout says "Counts were not evaluated for this setting. Only the mean scores below are measured." With the current payload every setting has counts, so this message never appears.
- **Narration:** a preset's narration is cleared as soon as you click another square, so the sentence always describes the square shown. This was found and fixed during the final click test.

## Data parity

- **Story payload:** byte-identical to `knight_story_layers.html` (410,849 chars). The builder asserts the round trip on every build.
- **Counts payload:**
  - The embedded `count-data` parses to exactly `results/knight_counts.json` (Python `json.loads` equality: True).
  - It holds counts for 127 layer subsets × 2 strengths × 32 squares in both cohorts, plus the unedited baseline.
  - Every number is counted from per-position logits in joint forward passes. Nothing comes from averaged logits, the color scale or a sigmoid.
- **Rerun:**
  - **Why:** `p2_06_knight_layers.py` kept only mean logits, so the counts had to be rerun.
  - **Same pipeline:** same local CUDA pipeline, blitz checkpoint, real Elo, seed 20261206, 128-position cohort, and the same editor and joint passes. The starting board uses Elo 1500/1500.
  - **Runtime:** about 0.7 min per cohort on the RTX 5070 Ti, measured with `--estimate` first.
- **Builder and p2_08 checks:**
  - Baselines equal the stored `headToHead` and `top`. Early: above 97, Nf3 top 57, Nc3 top 12. Start: 1, 1, 0.
  - Flip bookkeeping `above = base − toNc3 + toNf3` holds in every setting.
  - Mean logits from the count passes match the published layer maps within 6.81e-3 (early) and 2.71e-3 (start).
- **Guided cases.** For each case, an unbatched direct pass is EQUAL to the batched sweep.

| Setting (early, 128) | above | → Nc3 | → Nf3 | Nf3 top | Nc3 top |
|---|---|---|---|---|---|
| Baseline | 97 | 0 | 0 | 57 | 12 |
| g1 Block 3 100% | 5 | 92 | 0 | 0 | 40 |
| b1 Block 3 100% | 125 | 0 | 28 | 67 | 0 |
| g1 Block 3 50% | 23 | 74 | 0 | 3 | 42 |
| g1 Stem + Block 1 + Block 2 50% | 6 | 91 | 0 | 0 | 44 |
| g1 all seven 100% | 1 | 96 | 0 | 0 | 30 |
| b1 all seven 100% | 126 | 0 | 29 | 65 | 0 |

  Starting board (one position): baseline Nf3 above and top. After g1 Block 3 100%, Nc3 is above and is the top legal move.
- **UI vs data:** all 16,384 settings (2 cohorts × 128 masks × 2 strengths × 32 squares) render readout counts, flips, top-move line and logits equal to the payloads, with 0 mismatches.

## Verified (in-app browser pane, Chromium, 1920×1080 emulation, unless noted)

- **Frames:**
  - 4 frames, each 1,028px under the 52px bar.
  - Lowest content edge measured from the frame top: Question 763, Behavior 881, Experiment 964 (worst case, after presets), Limits 845.
  - No inner scrolling and no horizontal overflow (scrollWidth equals clientWidth, 1,905).
  - At 1920×953 the Experiment frame fits (840 of 851px) after the fix described below.
- **Wheel:**
  - Down from Question: 1 notch, a 3-notch burst, 1 notch, then extra notches at the end. Each step moved exactly one frame, and the extra notches stayed on Limits.
  - Up from Limits: the same pattern.
  - Every stop was aligned at 52px, with the correct nav highlight.
  - Rechecked after the final rebuild: 1 notch up from Limits landed on Experiment.
- **Page keys:**
  - Two quick PageDown presses → Experiment, then PageDown → Limits, and PageDown at the end stays there.
  - Two quick PageUp presses → Behavior. End → Limits. Home → Question.
  - After the final rebuild, Home then PageDown×3 landed on Limits.
  - Fast presses stack, so they are no longer lost during an animation.
- **Nav links:** Limits, Behavior and Experiment landed aligned with the correct hash.
- **Reveal and controls (real clicks):**
  - Before state, the Edit g1 preset and the b1 comparator gave the values above.
  - Three early layers at 50% → 97 → 6. All seven at 100% → 97 → 1.
  - All seven at 50% on b1 → 97 → 125, 0 / 28, top 57 → 68, which equals the payload.
  - No edit → back to the baseline with change 0.00.
  - Stem + Block 5 at 50% on f3 → 97 → 95, 2 / 0, change −0.19.
  - Starting board + b1 → "yes → yes" with one-position wording.
  - Hide arrows / Show arrows removes and redraws both arrows.
  - The 50% / 100% switch and the cohort switch work.
- **Console:** no messages from the current build. The only entries were two `ERR_CONNECTION_RESET` from a load before the local test server was ready.
- **Visual review:** true-resolution 1920×1080 frames captured with headless Edge (Behavior, Experiment before / after Edit g1 / all seven / starting board, Limits), using a scratch copy that shows one frame at a time.
- **Text:** 0 em dashes in the HTML, template, `p2_07` and `p2_08`.

## Fixes made during testing

| Problem | Fix |
|---|---|
| After a preset, the Experiment frame was 933px in an 851px frame at 1920×953. | Shortened the lede, folded the readout heading into the "where" line, and added small trims for short windows. |
| Page Down presses during a running animation were dropped. | Presses now stack on the animation target. |
| A preset's narration stayed visible after clicking another square. | The narration resets when the square leaves the preset's square. |
| In the hidden pane and in headless captures, the g1 tile could look uncolored. | Not a page bug: the 0.25 s color transition was frozen. The computed color is correct with the transition off (g1 orange, b1 teal). |

## Limitations

- Checked in Chromium on this PC (app pane and headless Edge), not Firefox or Safari, and not on the presentation machine or projector. Before recording, open the file once there in fullscreen.
- The app pane was hidden during part of the testing, which throttles animations. Results were judged by the landing position after waiting, not by animation timing.
- Counts use a strict ">" between the Nf3 and Nc3 logits. Positions where the two logits tie or nearly tie can flip on tiny numerical differences. In the guided checks, batched and unbatched passes agreed exactly.
- The starting board is one position: a result, not a rate.
- Intervals exist only for one-layer selections in the 128-position set. Counts have no intervals.
- Covers only the AI-aided pair's Phase II analysis. The other pair's results and the team reflection are not included.
- Not reviewed by a human yet.

---

## Previous revision: five-frame READY (2026-12-06, superseded)

That build is kept as `knight_explorer_presentation_v1_five_chapters.html`. It had five chapters, Question → Behavior → Evidence → Experiment → Limits. The Evidence chapter showed g1 at Block 3 (change −4.70), the b1 comparator (+4.32) and seven small per-layer boards. Its checks:

- 43 of 43 numeric checks matched Python.
- Wheel, Page key, Home/End, chapter link, focus and dialog-lock tests passed at 1920×1080.
- At 1920×953 and 1440×900 all chapters fit.
- No console messages or network requests.

It showed mean logit changes only, with no per-position counts.
