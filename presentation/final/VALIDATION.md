# Final package validation, 9 December 2026

## Repository and metadata
- GitHub metadata confirms repository visibility is public and default branch is main.
- Fresh clone based on `f2c2db93588fd28f9bf339b88387bb7f8be7296d`; both source branch SHAs are recorded in [the final handoff](../../FINAL_SUBMISSION_STATUS.md).
- 38 existing tracked JSON/notebook files parsed successfully; notebooks have v4 structure. Root team data has four members. Existing workload shares sum to 1.0; only syntax/line-ending repair was applied.
- Phase I files and the midpoint reflection retain their original Git blobs. Root identity data is unchanged.
- AI Phase II source tree differs only by the omitted old MP4 and a README link adjustment. Human-only source differs only by removal of one local path prefix from Q2 saved output.
- Relative Markdown links in the imported Phase II docs resolve. Final README, interaction index, reflection and presentation links were also checked.
- No added model weights, raw recordings, credential files, caches or private chat transcripts. The 454 KB Q1 parquet is the source branch's compact public-input result table. The larger Q2 notebook retains the authors' outputs.

## Approved presentation and numbers
- HTML and standalone Explorer have no automatic external asset dependencies; figures and the embedded Explorer are inline.
- The Explorer embedded in the deck is byte-identical to the packaged standalone Explorer.
- The standalone Explorer and PDF are byte-identical to the approved supplied files.
- Deck HTML differs from the approved original only in one speaker-note sentence clarifying 97 of 128. No graphics, data or styles changed.
- Embedded JSON parses. Node syntax checks pass for all executable scripts: one deck script and three Explorer scripts.
- 21 slide sections and 21 private rehearsal cue entries: 20 timed frames with contiguous planned intervals summing to 600 seconds, plus one backup.
- Joint data preserved: top legal Nf3/Nc3/other = 0/0/128; head-to-head = 62/66; d4 top = 42. Baseline = 57/12/59 and head-to-head 97/31.
- PDF: 21 pages, 1440 × 810 points; generic browser producer metadata, no personal author field. Rendered joint-scoreboard page reviewed: labels and both denominators are legible, with no clipping on that page.

## Browser smoke-test limitation
A fresh headless Edge/Playwright launch was attempted with a disposable profile. The restricted Windows session terminated Edge during startup (access-denied elevation-service error). Navigation, click/arrow behavior and runtime console errors therefore could not be revalidated in a live browser here. The approved package reports earlier Edge checks; those are historical evidence, not tests repeated during packaging. Static code, payload, asset checks and PDF rendering passed. No test server was needed or left running.

Open the HTML locally in Edge/Chrome and rehearse arrow-key navigation through the three embedded Explorer frames before the live talk. The corrected recording's 10:00 duration is owner-confirmed, not retimed in this packaging run.

## Artifact hashes (SHA-256)
| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Deck HTML | 8,343,996 | `cc4c55fb78c381783da5d5aef91a4124341014d3b6f94928cf584f017f68ae0e` |
| Standalone Explorer | 4,409,461 | `fe43317f572ec476eba9ba162862f8df5825e89792981de1667512a6cc6c22fd` |
| PDF | 2,250,853 | `19186f846a22c7b1773574c77baa376f2924b95c23254619915bb4a22492265e` |

## Joint-run artifact (added after the first packaging pass)
- [ai-phase2/joint_knight_edit](../../ai-phase2/joint_knight_edit/README.md) holds the recovered result JSON and reproducer, byte-identical to the supplied files (hashes in that README). The JSON parses.
- Its counts equal the deck's: head to head 97/31 unedited and 62/66 joint; top legal 57/12/59 unedited and 0/0/128 joint; d2d4 top on 42; g1 only 5/123 and 0/40/88; b1 only 125/3 and 67/0/61.
- The 128-board cohort hash (`ordered_positions_sha256`) was reproduced exactly from `non-ai-phase1/data/moves_2024-06.parquet` with the script's own selection logic and LF line endings. The model was not run. No experiment was repeated.
- The files were checked for privacy: the only local paths are generic `/tmp/...` inputs, with no user names, e-mail addresses, IDs or keys.

Scientific signoff, metadata inconsistencies, the deck's unverified "batch 32" note and the missing Explorer v4 cross-check file remain in the final handoff.
