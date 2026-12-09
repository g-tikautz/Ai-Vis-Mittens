# The right knight: a Phase II visual story

Open **knight_story.html** locally in a browser. All results are embedded. The original full-board **knight_explorer.html** remains available for detailed single-layer checks.

1. **Observe** compares Maia’s top move with the human move when both knights can move to f3 and c3.
2. **Locate** shows ranks 1–4 in the mover frame. The score is the reduction in the Nf3–Nc3 logit gap. Choose the CNN layer and one of five measured strengths; click a square for both final scores.
3. **Stack** lets two edits act at different CNN layers, with an independent square and strength at each layer. It shows each edit alone, both in the same forward pass, and an additive estimate for contrast. Try repeating the g1 edit, then making the edits oppose each other.

### Reproduce

From the worktree root with the existing Phase II environment:

    .venv/Scripts/python.exe ai-phase2/p2_04_knight_explorer.py --positions 128
    .venv/Scripts/python.exe ai-phase2/p2_05_knight_story.py

The second script reuses the same blitz checkpoint, deterministic sample, input encoding and single-layer output. It includes 21 pairs of 7 CNN layers and 8 square–strength options per edit, for 1,344 joint settings per cohort. The two settings are applied in forward-pass order regardless of where they sit in the interface. The second edit uses the actual activations after the first. The no-op check matches a same-batch single edit exactly within 1e-6; cross-batch checks allow 0.015 logits for differences between CUDA kernels. Both moves are verified legal throughout. No weights are retrained.

The half-board is a presentation choice, not a finding that other squares are irrelevant. The sample and interventions establish dependence under these edits, not the cause of the training bias or an improvement in move prediction. Logits are not win probabilities.
