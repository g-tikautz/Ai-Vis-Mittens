# What kind of knight preference does Maia-2 have?

**An early spike in top-move selection, on top of a broader preference for moves from the kingside knight’s home square.** The spike isn’t a uniform increase in knight probabilities, and the home-square edit affects more than Nf3.

## 1. Is it a general knight bias or an early ranking effect?

These are Phase I blitz positions where both Nf3 and Nc3 are legal, shown from the mover’s side. Each band has at most one position per game. Differences compare the model at the recorded ratings with the players’ observed rate.

| Ply (one turn) | Positions | Nf3 ranks above Nc3 | Knight as top move minus human knight rate | Total knight probability minus human knight rate |
|---|---:|---:|---:|---:|
| 1–3 | 750 | 77.7% | +29.3 pp [+24.0, +34.7] | +5.8 pp [+2.0, +9.4] |
| 4–9 | 750 | 62.1% | -0.5 pp [-4.1, +3.2] | -8.7 pp [-11.7, -5.7] |
| 10–23 | 750 | 64.0% | +0.4 pp [-3.5, +4.0] | -7.2 pp [-10.1, -4.5] |

In blitz plies 1–3, players chose Nf3 on 21.2% and Nc3 on 11.7% of boards; Maia’s top moves were Nf3 on 54.7% and Nc3 on 7.5%. The overall top-move spike disappears after ply 3 in these blitz samples, but Nf3 still ranks above Nc3 on about 62–64% of eligible later boards. That later rank statistic alone is not evidence that Maia overpredicts knights later. In matched rapid games the first band showed a similar split: +36.7 percentage points in top knight picks, versus +7.9 points in knight probability.

## 2. Is the preference specific to f3?

On the **748** early blitz boards where all four moves are legal, the unedited model also ranks the edge move **Nh3 above Na3** in 84.4% of positions. On these same boards, editing g1 at Block 3 reduces *both* the central and edge ranking gaps. Editing b1 pushes both the other way.

| Square edited at 100% | Change in mean Nf3 − Nc3 score | Change in mean Nh3 − Na3 score |
|---|---:|---:|
| g1 | -5.01 [-5.07, -4.94] | -4.64 [-4.69, -4.58] |
| b1 | +4.43 [+4.39, +4.47] | +4.47 [+4.40, +4.54] |
| f3 | +0.18 [+0.17, +0.20] | +0.37 [+0.35, +0.39] |
| c3 | -0.11 [-0.13, -0.10] | -0.27 [-0.29, -0.26] |
| g2 | +0.49 [+0.47, +0.51] | +0.72 [+0.69, +0.76] |
| b2 | -0.37 [-0.41, -0.34] | -1.19 [-1.22, -1.17] |

This result fits a broader home-square or knight-of-origin preference better than a story about f3 alone. It does **not** isolate a pure file-coordinate bias: the two sides of a real chess position have different pieces, pawn structures, and strategic roles. The compared squares aren’t guaranteed to be neutral controls. In particular b2 also moved the edge contrast substantially.

## 3. Is the preference explained by rating, and does editing help?

- **Rating isn’t a single explanation.** On the same 750 early blitz boards, changing both rating inputs from 900 to 2200 moved the rate of Nf3 outranking Nc3 by **−2.5 pp** for the Blitz checkpoint and **+8.9 pp** for the Rapid checkpoint. The preference is still present in both. This tests model conditioning, not how players of different ratings behave or why either model learned it.
- **Changing the preference isn’t the same as improving prediction.** On those early blitz boards the full g1 edit took Nf3 top choices from **410/750 to 0/750**. It increased the mean negative log-probability of the actual human move by **+0.59** in natural-log units, 95% resampling interval **[+0.45, +0.74]** (higher is worse). A 25% edit went the other way for this probability metric (**−0.07**, interval **[−0.08, −0.06]**), but didn’t show a clear improvement in top-move accuracy. These are exploratory checks, not a tuned fix.

## Scope and reproducibility

4,331 eligible opening positions from 3,531 distinct Phase I games, re-evaluated with official Maia-2 0.11.0 Blitz and Rapid weights on Apple Silicon (MPS). Up to 750 positions per time-control and ply band; 581 eligible distinct Rapid games remained in plies 10–23. The sampling procedure first shuffles positions, then takes at most one eligible position per game within each band. Games may recur across bands. Intervals use 1,200 paired resamples of games within each band, with no multiple-comparison adjustment. This reuses the Phase I corpus, so there may be overlap with the original 128 demo positions. These are not new independent games. Raw scores are logits, not winning chances. The Block 3 edit blends the same channel at one square toward the mean of the other 63 squares, replacing it at 100%, without changing weights.

[Maia-2 official implementation](https://github.com/CSSLab/maia2) · [Phase I dataset and selection](https://github.com/g-tikautz/Ai-Vis-Mittens#dataset)

The companion reproducibility archive contains the scripts and aggregate output, not raw game rows or model weights. Put the Phase I positions file at `positions.parquet`, install `maia2==0.11.0` and `pyarrow` in Python 3.12, then run `python tendencies.py` and `python summarize.py`. The first run downloads and verifies the official weights. Set `MAIA_CPU=1` for CPU inference.

- positions.parquet: 24a1e458b0d75b8fcb8b164e099e060457afae602a2f63111a2b98667743a521
- blitz_model.pt: 5090d5d0d49dc29787c08d13febbed5b2da81a18c2ddcd8a90070cd3b43c44b2
- rapid_model.pt: 65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997
