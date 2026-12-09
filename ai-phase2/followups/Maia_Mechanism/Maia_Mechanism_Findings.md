# What produces Maia-2’s knight preference?

**The best-supported explanation is spatially dependent processing.** At inference time, Maia responds differently to the same change in the internal signal depending on whether we make it at g1 or b1. The preference is not explained by the final output’s additive bias, and it does not simply travel with the activation vector when that vector is moved.

## What to show

1. **Equalize the final output offsets.** The policy head adds a learned constant to each move score. In early Blitz, this term contributes only **+0.0067** to the Nf3-minus-Nc3 gap (the original mean gap is +0.739). Equalizing both pairs’ offsets leaves Nf3 above Nc3 on **583/750** positions, exactly as before. In Rapid the fixed offset is +0.0179 and the ranking rate falls only 0.3 percentage points.
2. **Swap the entire g1 and b1 activation vectors at Block 3.** Nf3 still ranks higher on **81.3%** of Blitz positions. In Rapid the rate goes from **75.5% to 73.3%**, not a reversal. Copying or replacing both vectors with their average, or equating or swapping the two location columns of the learned spatial projection, doesn’t reverse it either. There is no evidence here of a single portable activation vector or one projection column setting the preference.
3. **Apply the exact same change at different locations.** For each board we compute one vector as the mean of the other 62 squares minus the mean of the two home-square vectors. We add half of it once at each test square, in separate passes. In Blitz, **g1: −1.88** on the mean score gap (95% interval −1.92 to −1.84); **b1: +1.82** (+1.80 to +1.85). Nf3 outranks Nc3 on **14.0%** and **91.2%** of boards respectively, versus 77.7% originally. The same change at f3 or c3 moves the mean gap by **0.00 or −0.04**. Rapid shows the same opposite signs at g1 and b1 (**−1.16 / +1.24**). The signs also replicate when injecting at the final CNN map, so spatial sensitivity does not require the CNN blocks after Block 3.

**Slide line:** “The preference didn’t follow the signal when we swapped the knights. When we made exactly the same change at either square, the ranking moved in opposite directions.”

## Did changing the model improve prediction?

| Checkpoint | Test | Nf3 above Nc3 | Mean gap change | Human move ranked first | Log loss ↓ |
|---|---|---:|---:|---:|---:|
| Blitz | Original model | 77.7% | +0.00 | 21.3% | 2.602 |
| Blitz | Equal final knight offsets | 77.7% | -0.01 | 21.2% | 2.602 |
| Blitz | Swap g1/b1 vectors at Block 3 | 81.3% | +0.07 | 20.4% | 2.585 |
| Blitz | Same Block 3 change at g1 | 14.0% | -1.88 | 18.3% | 2.615 |
| Blitz | Same Block 3 change at b1 | 91.2% | +1.82 | 24.4% | 2.566 |
| Blitz | Block 3 Leaky ReLU, 0.01 | 79.3% | +0.07 | 21.6% | 2.564 |
| Blitz | Block 3 GELU, both activation points | 54.9% | -0.69 | 6.8% | 6.136 |
| Blitz | Remove first attention update | 1.2% | -1.62 | 2.9% | 3.724 |
| Blitz | Remove second attention update | 83.7% | +0.30 | 34.8% | 2.177 |
| Blitz | Tie g1/b1 spatial input columns | 79.2% | +0.06 | 21.6% | 2.620 |
| Rapid | Original model | 75.5% | +0.00 | 29.5% | 2.392 |
| Rapid | Equal final knight offsets | 75.2% | -0.02 | 29.2% | 2.392 |
| Rapid | Swap g1/b1 vectors at Block 3 | 73.3% | -0.01 | 28.5% | 2.393 |
| Rapid | Same Block 3 change at g1 | 11.9% | -1.16 | 21.9% | 2.462 |
| Rapid | Same Block 3 change at b1 | 89.1% | +1.24 | 24.8% | 2.425 |
| Rapid | Block 3 Leaky ReLU, 0.01 | 75.3% | +0.07 | 29.1% | 2.203 |
| Rapid | Block 3 GELU, both activation points | 99.6% | +1.54 | 4.5% | 4.004 |
| Rapid | Remove first attention update | 51.2% | -0.24 | 0.1% | 5.622 |
| Rapid | Remove second attention update | 77.2% | +0.07 | 42.3% | 1.985 |
| Rapid | Tie g1/b1 spatial input columns | 77.2% | +0.04 | 28.3% | 2.394 |

The small Leaky ReLU substitution preserves the preference. A larger untuned substitution (both ReLUs in Block 3 to GELU) moves it **down in Blitz and up in Rapid**, while sharply hurting model quality in both. This does not isolate a cause attributable to the activation function.

Removing the first attention update nearly collapses top-1 human prediction, so its preference change is not selective. Removing the second update makes **early** human top-1 matching better in both checkpoints even though Nf3 outranks Nc3 more often. It is not a general improvement: on Rapid plies 10–23, accuracy falls **3.8 percentage points** and log loss increases. Knight ranking alone isn’t a quality metric.

## Scope and reproducibility

4,331 eligible opening positions from the Phase I corpus, 3,531 distinct games overall. Each checkpoint is reported on positions from its own time-control category. Interventions are paired on the same board and real Elo inputs. Tables show the early band, plies 1–3. One sampled position per game per stratum; 1,200 paired within-stratum game resamples for intervals, unadjusted for multiple comparisons. Tests ran at inference time on Apple Silicon MPS. Legal move masking and model weights were otherwise unchanged; no checkpoint was overwritten. The reimplemented ReLU Block 3 agrees with the native model, and unedited predictions agree with the first Mac run. No independent new games, retraining or training-data intervention. These results explain **how the deployed model expresses the tendency**, not how its training produced it.

Use the [Phase I dataset](https://github.com/g-tikautz/Ai-Vis-Mittens#dataset) as positions.parquet and the [official Maia-2 implementation and weights](https://github.com/CSSLab/maia2), Python 3.12 with maia2==0.11.0 and pyarrow. Run tendencies.py, architecture_ablation.py, transport.py, address.py, readout.py, summarize_mechanism.py and draw_mechanism.py in that order. The archive has all scripts and aggregate results, not raw position rows or weights.
