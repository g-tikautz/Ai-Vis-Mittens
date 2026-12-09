# Joint knight edit: g1 and b1 at Block 3

This folder holds the measured result behind the final deck's "Both knights edited" frame and backup table, plus the script that produced it. Both files were recovered after the first packaging pass and are committed byte-for-byte as recovered. **They were not rerun for this submission.**

| File | Bytes | SHA-256 |
|---|---:|---|
| [Mittens_Maia2_Joint_Knight_Edit.py](Mittens_Maia2_Joint_Knight_Edit.py) | 16,147 | `4a6266a7f4b2062cf9c6961814d4d7288e0e0d5f140591814eb2c19ed5484fe3` |
| [Mittens_Maia2_Joint_Knight_Edit_Results.json](Mittens_Maia2_Joint_Knight_Edit_Results.json) | 13,184 | `9f1155f57ed6021a50d9824a67b465b857ca56f4d2cc3cd5fe36608baa71dec2` |

## What was measured

The script runs inference only with the shipped Maia-2 Blitz checkpoint in eval mode. One forward hook sits on `chess_cnn.layers[2]` (the Block 3 output). Every replacement vector is computed from the unedited tensor:

- `baseline`: no edit.
- `g1_only`, `b1_only`: that square's vector is replaced by the mean of the other 63 squares.
- `joint_other63` (the deck's main result): g1 and b1 are replaced in the same pass, each by the mean of its own other 63 squares.
- `joint_common62` (sensitivity check): both squares get the same mean of the remaining 62 squares.

The cohort is the Knight Explorer's 128 early Blitz boards: plies 1 to 9, one position per game, both Nf3 and Nc3 legal, seed 20261206. Recorded ratings are used for the cohort; the starting board uses 1500/1500. "Head to head" compares the raw Nf3 and Nc3 logits only. "Top legal" is the argmax after masking illegal moves. Moves are counted mover-relative, so Black's g8f6 counts as g1f3.

| Condition | Head to head Nf3 / Nc3 | Top legal Nf3 / Nc3 / other | Top legal d2d4 | Mean gap Nf3 − Nc3 |
|---|---|---|---:|---:|
| baseline | 97 / 31 | 57 / 12 / 59 | 2 | +0.68 |
| g1_only | 5 / 123 | 0 / 40 / 88 | 19 | −4.02 |
| b1_only | 125 / 3 | 67 / 0 / 61 | 12 | +5.00 |
| **joint_other63** | **62 / 66** | **0 / 0 / 128** | **42** | +0.12 |
| joint_common62 | 63 / 65 | 0 / 0 / 128 | 43 | +0.13 |

There are no ties in any condition. On the starting board (1500/1500), the joint edit moves Nf3 from 11.717 to 5.600 and Nc3 from 10.337 to 5.230, and the top legal move becomes d4. The JSON's `checks` block records that the edit-vector math test passed. It also records that the baseline, g1 and b1 results match the Knight Explorer's archived values within the stated tolerances.

## Inputs and the `/tmp` paths

The script was run on a Unix machine with hard-coded absolute paths. To rerun it, recreate these paths or edit the `ROOT`, `CHECKPOINT` and `EXPLORER` constants at the top of the script. None of these inputs is committed in this folder.

| Path in script | What it is |
|---|---|
| `/tmp/maia-tendency/models/blitz_model.pt` | Official Maia-2 Blitz checkpoint. The JSON records SHA-256 `5090d5d0…44b2`, the same checkpoint listed in the [Phase II README](../README.md#data-and-model-provenance). Download it via `maia2.model.from_pretrained`; it is not redistributed here. |
| `/tmp/maia-tendency/positions.parquet` | The Phase I positions table. The follow-ups use [`non-ai-phase1/data/moves_2024-06.parquet`](../../non-ai-phase1/data/moves_2024-06.parquet) under this name (SHA-256 `24a1e458…a521`). Checked during packaging without running the model: the script's cohort selection on that file reproduces the JSON's `ordered_positions_sha256` exactly. |
| `/tmp/maia-narration-v4/Knight_Explorer_Presentation_v4.html` | The Knight Explorer v4 build. The script reads its embedded `story-data` and `mix-data` blocks only to cross-check the baseline, g1 and b1 results. That exact v4 file is not in the repository. The committed Explorer builds ([desktop](../knight_explorer_presentation.html), [final](../../presentation/final/Knight_Explorer_v6_Both_Knights.html)) contain the same two blocks, but nobody has checked that they are interchangeable for this script. |
| `/tmp/maia-tendency/architecture/*.parquet` | Needed only with `--fallback-750`, an archived 750-position cohort that the recorded run did not use. |

## Prerequisites and command

The recorded run used Python with `maia2==0.11.0` and `torch 2.8.0` on CPU, with 5 torch threads and batch size 16. It also needs `python-chess`, `pandas` and `pyarrow`.

```bash
python Mittens_Maia2_Joint_Knight_Edit.py --batch-size 16
```

The script overwrites `Mittens_Maia2_Joint_Knight_Edit_Results.json` next to itself. On Windows, pandas writes CRLF line endings, so `ordered_positions_sha256` would differ even for an identical cohort.

## Known inconsistency

The deck's backup note says the joint rows were "reproduced with explicit masking and batch 32". This JSON records batch size 16. No batch-32 artifact is in the repository, so the deck note is unverified on that point. The counts in the deck match this JSON.
