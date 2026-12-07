# Final presentation handoff: the knight story

This is a speaking and visual plan for our Phase II segment, not a replacement for the team's self-contained 10-minute presentation. Open **knight_story_layers.html** to explore the tested layer combinations. Keep the earlier **knight_story.html** for separately chosen squares across two layers.

## What I would show

1. **Bring forward the Phase I question.** A board + two candidate moves makes the model task concrete: Maia predicts the human's next move from the board and Elo inputs. Transition from the bias-by-ply chart to the direct Nf3 vs. Nc3 comparison. On 128 early blitz positions where both moves were legal, Maia's top move was Nf3 in 57 and Nc3 in 12; players chose each 19 times.
2. **Show one annotated heatmap.** Draw g1 → f3 and b1 → c3 on the half-board; display one layer with the same color scale throughout. Switching the selected square from g1 to b1 tests which local activations support each move. On block 3, the edits at the two starting squares moved the Nf3−Nc3 gap strongly in opposite directions. A viewer can see the direction without reading the whole table.
3. **Use one multi-layer example only if it earns its time.** Use the default g1 comparison. Explain that 100% replaces the local activation with the reference average, not 100% removal of the bias. Show the start and end score gap. Keep the interactive controls, extended probe figures and alternative stacks for discussion or proposed supplementary material rather than touring the whole interface.

**One line to say:** “The early knight bias is real, and the two knight origins affect it in opposite directions. The edits show where the preference can be changed, not why Maia learned it.”

**What changed in the visual investigation:** raw attention was a poor candidate for square explanations because Maia attends over feature-map tokens. We used intervention maps on spatial CNN activations instead. As an AI reflection example, AI helped implement candidate charts quickly, while we had to choose the right contrast (Nf3 vs. Nc3), avoid treating attention as a board map, and revise how edit strength was explained. The team should review the code and decide how this compares with the other pair's work; this note does not assume their findings.

The course guide asks for a clean, self-contained story through both phases and both pairs, direct visual evidence, at least two Phase II visualization techniques per pair (not all must be presented), and a reflection on how AI changed the process. Our direct frequency comparison and spatial intervention map play different roles; the team can also use its existing probe curves and matched saliency maps as appropriate. Extra worthwhile visuals can go into a root `suppl.md` only if they add evidence beyond the talk.

## Reproduce the offline explorer

With the existing Phase II environment, regenerate the first explorer and story data if needed, then from the repository root run:

    .venv/Scripts/python.exe ai-phase2/p2_06_knight_layers.py

This writes the raw data to `ai-phase2/knight_layer_maps.json` and builds `knight_story_layers.html` from the template. All seven CNN layers can be toggled. The offline table covers all 128 toggle states, both edited strengths, and 32 displayed squares for both position sets; the no-edit and single-edit values come from the already-verified baseline and first sweep. Each multi-layer map uses real joint passes. Changes are in logits, with a fixed color scale within each view.
