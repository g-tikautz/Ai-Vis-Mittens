# Final recording and live deck

[Final public recording, 10:00](https://drive.google.com/file/d/1jmWeaTY1ZMttWphX14RH4yomO3ahr75k/view?usp=sharing). Corrected duration confirmed by Gregor; linked, not uploaded.

For the live presentation on 10 December 2026, open **[Mittens_Maia2_Both_Knights_Deck.html](Mittens_Maia2_Both_Knights_Deck.html)** locally in Edge/Chrome. It embeds its figures and Explorer and needs no server, model, installation or internet connection.

- [PDF fallback, 21 pages](Mittens_Maia2_Both_Knights_Deck.pdf)
- [Speaking cues](Speaking_Cues_10min.md)
- [Standalone joint-knight Explorer](Knight_Explorer_v6_Both_Knights.html)

Arrow Right / Page Down advances a beat; Arrow Left / Page Up goes back. Home/End jump. N shows notes, F toggles fullscreen, T toggles the timer. The deck has 20 timed frames planned to total 600 seconds plus one backup. Planned beat timestamps do not certify the recording's spoken-word timings.

## Accuracy reminders

At about 8:16 in the corrected recording: **unedited Nf3 outranks Nc3 on 97 of 128 boards**, not 97%.
After the simultaneous g1+b1 edit, **62/66** is the Nf3-versus-Nc3 comparison; **0/0/128** is Nf3/Nc3/other as top legal move. d4 is top on 42 boards.

The approved joint preset is exactly Block 3 at 100%, both squares edited in one forward pass with both references computed from the original tensor. No joint heatmap or unmeasured joint strengths are implied.

## Provenance and review boundary

Copied from the approved local Both Knights package. HTML/PDF visuals are preserved. The ambiguous sweep narration was clarified in the text cues and embedded speaker notes; no measured data or slide graphics changed. The PDF remains the original approved fallback.

The joint numbers come from the measured run in [ai-phase2/joint_knight_edit](../../ai-phase2/joint_knight_edit/README.md), committed unchanged as recovered: the result JSON plus its reproducer. That run was not repeated during packaging. Do not present this packaging check as an independent experiment. The deck's backup note says "batch 32", but the JSON records batch 16; see [the final handoff](../../FINAL_SUBMISSION_STATUS.md).

The cues' statements that saliency proves the board is read correctly, or that error probes demonstrate general difficulty, should be read conservatively: these diagnostics support those interpretations within their tests, without proving a complete mechanism.

[Validation and asset hashes](VALIDATION.md).
