# Nf3 vs. Nc3: Layer correction explorer

Open **knight_explorer.html** in a browser. It works offline and contains the actual intermediate-layer runs, not a live model or a mockup.

- Choose **Starting board** (equal 1500 Elo) or **Early blitz** (128 games, one eligible position per game).
- Select where to add the correction using the layer slider or the layer buttons. Click a square or drag the correction marker to move it. Choose a measured strength from 0% to 100%.
- Read both final move logits and the change in their gap. Blue means the correction reduces the Nf3 lead; orange means it increases it. One fixed scale is used everywhere.
- The final option operates on whole feature-map tokens at the transformer input, not board squares.

## What we found

In the early cohort, Maia's top legal move was Nf3 in **57/128** positions and Nc3 in **12/128**. Players chose each **19/128** times. Across those 128 positions, Nf3 outscored Nc3 in **97/128**, even when neither was first overall. At CNN block 3, a full correction on g1 reduced the mean Nf3−Nc3 gap by **4.70 logits**; a full correction on b1 increased it by **4.32 logits**. Strong opposing effects already appear at the stem. Both knight origin squares matter in opposite directions, so this localizes the pairwise preference but does not explain why Nf3 began ahead or validate a better model.

## Reproduce

From the worktree root with the Phase II environment already installed:

    .venv/Scripts/python.exe ai-phase2/p2_04_knight_explorer.py --positions 128

The run uses the shipped Maia-2 blitz checkpoint, the Phase I Lichess parquet file, and the same mover-relative encoding. It checks legal target moves, instrumented-to-original output equivalence, the 0% no-op, and finite outputs. The shared seed controls sampling and bootstrap. The correction at one selected site adds strength × (reference − current activation); the reference uses the rest of the same feature map or token sequence. No weights are retrained. The early cohort is a diagnostic sample, not the distribution of all games or a controlled estimate of where the bias was learned.
