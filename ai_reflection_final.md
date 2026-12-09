# GenAI reflection: Phase II and the two-phase comparison

**AI-assisted synthesis for the team's final review, 9 December 2026.** This uses the committed process records below. It does not replace each member's confirmation of their experience.

## Roles and continuity

| Phase | AI-aided pair | Human-only pair |
|---|---|---|
| I | Pavao Kipson / Gergely Terényi | Gregor Tikautz / Romeo Bhuiyan |
| II | Gregor Tikautz / Romeo Bhuiyan | Pavao Kipson / Gergely Terényi |

The [Phase I midpoint reflection](ai_reflection_midpoint.md) is preserved as the original account. Our common question is when Maia-2 misses the human move and what those misses mean. Phase I identified the opening pattern; Phase II tested representations and interventions.

## What the records support

In Phase I, GenAI scaffolded notebooks, suggested comparisons and helped build the Failure Atlas. The midpoint account describes useful methodological criticism, including game-clustered uncertainty and distinguishing human-move agreement from chess quality. It also records silent evaluation-mode errors, environment problems and more generated analysis than the pair could verify.

In Phase II, the AI-aided records show assistance with inference instrumentation, probes, attribution, perturbations, follow-up controls, visual design and narration. The local runs added output-parity checks and held-out-game evaluation. The interaction record documents a wrong chess piece code caught during analysis, a problematic attribution baseline, stale preset narration, and a one-position count difference caused by near-tied logits under different GPU batching. These examples show why generated explanations and plausible interfaces require numerical checks.

Human direction narrowed the presentation from a dashboard to a drill-down and required actual per-position counts. The important distinction became visible: Nf3 can stop being the top legal move without Nc3 taking its place. Layer-strength settings without measurements must remain visibly unavailable, rather than interpolated.

The human-only Phase II [process notes](non-ai-phase2/process_notes.md) record concrete corrections: a code/Markdown cell error, alphabetically sorted Elo bins and confusion between top-five availability and the probability of e4. They say time limited Q1 to gradient saliency, with the second technique supplied by [Q2](non-ai-phase2/Phase2-Q2-v2.ipynb). These records support a comparison of documented workflows, not a claim that one pair understood every result better or worked faster.

## What we would carry forward

We would state the comparison and denominator before asking AI for code, require smoke checks against untouched inference, keep game-level evaluation, and review one interpretable result before expanding the experiment set. Probes show decodability; interventions show sensitivity under a specified edit. Neither alone establishes why the shipped model learned the preference or that an edit repairs it.

The approved deck is a communication artifact. The measured source of its joint-knight result, plus the reproducer, is in [ai-phase2/joint_knight_edit](ai-phase2/joint_knight_edit/README.md). That run was not repeated for submission. Its remaining open points are listed in [the final handoff](FINAL_SUBMISSION_STATUS.md).

## Sources and confirmation

- [Phase I midpoint reflection](ai_reflection_midpoint.md)
- [Phase I/II interaction index](ai-interactions/README.md)
- [Phase II analysis interactions](ai-interactions/2026-12-06_ai-phase2_claude-code_interpretability-run.md)
- [Explorer decisions and failures](ai-interactions/2026-12-06_ai-phase2_claude-code_presentation-explorer.md)
- [Presentation decisions](ai-interactions/2026-12-07_gregor_phase2_presentation.md)
- [Human-only process notes](non-ai-phase2/process_notes.md)

**Pending:** each pair confirms this account and any personal reflection additions; the team confirms identity consistency. Gregor confirmed the equal Phase II workload separately. No such confirmation is inferred from this file.
