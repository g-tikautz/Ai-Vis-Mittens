# Final submission handoff, 9 December 2026

**Prepared for review; no Moodle submission or merge performed.** The recording link and corrected 10:00 duration were supplied and confirmed by Gregor. They were not independently timed again during packaging.

## Included and provenance
- Base: `origin/main` at `f2c2db93588fd28f9bf339b88387bb7f8be7296d`.
- AI-aided Phase II: [source commit](https://github.com/g-tikautz/Ai-Vis-Mittens/tree/179dffd54510c4971b47a4fc6aaaa9353baa13a4), branch `ai-phase2-maia2-interp`.
- Human-only Phase II: [source commit](https://github.com/g-tikautz/Ai-Vis-Mittens/tree/ba0b10dc352ca202388701a7488fdf99582d9a32), branch `non-ai-phase2`.
- Both source trees are incorporated as files, preserving their authors' text and analysis. This is a packaging commit, not a claim of authorship of either pair's work. Original commit histories remain at the exact source links above.
- Source-tree exceptions: the old cold-open MP4 is omitted; its README links to the original source. One machine-specific path prefix in saved Q2 notebook output is replaced with `<local-project-parent>/`. Existing result tables and notebook code remain intact.
- Approved joint-knight live deck, PDF, cues and standalone Explorer are under [presentation/final](presentation/final/README.md).
- Phase I files and `ai_reflection_midpoint.md` are preserved. The latter is already explicitly labelled Phase I.

## Human review still required
1. Root `team-info.json` is unchanged. The Phase I reflection's student IDs for its pair disagree with that file. We do not choose replacement IDs. The team must confirm the authoritative entries.
2. `workload.json` uses the existing 0.25 shares from the human-only branch, which fixes the original trailing comma. These parse and sum to 1. No fresh Phase II workload approval or all-member final signoff is present in the repository.
3. [End reflection](ai_reflection_final.md) is a source-backed, AI-assisted synthesis for team review. It does not claim interviews or undocumented colleague experiences.
4. The measured joint-knight result and its reproducer were recovered and are committed unchanged in [ai-phase2/joint_knight_edit](ai-phase2/joint_knight_edit/README.md). The JSON matches the deck: head to head 97/31 unedited and 62/66 after the simultaneous g1+b1 edit, top legal 0/0/128, d4 top on 42. It was not rerun for this submission. Its 128-board cohort hash was reproduced from the repository's Phase I parquet without running the model. Open points for the team: the deck's backup note says "batch 32", but the JSON records batch size 16; and the exact Explorer v4 file the script cross-checks against is not in the repository.
5. The human-only Q2 notebook contains its conclusions and outputs, but no separate final owner signoff. Its statistical interpretation remains the authors' responsibility.
6. Existing checkpoint and large data dependencies are intentionally not bundled. Follow the Phase I/II reproduction docs. Historical handoffs may reference local or ignored files; the final presentation needs none of them.

See [validation](presentation/final/VALIDATION.md) for the checks actually run.
