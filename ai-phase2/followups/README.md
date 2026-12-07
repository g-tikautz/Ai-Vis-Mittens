# Follow-up experiments

Each folder is a separate reproducibility snapshot with the scripts and available outputs for that study. Start with the study's Markdown report or included README for the run order and interpretation.

| Study folder | What it checks |
| --- | --- |
| [Knight Tendency](Maia_Knight_Tendency) | When the preference appears and its effect on prediction |
| [Mechanism](Maia_Mechanism) | Output bias, spatial edits, transport and activation controls |
| [Opening Context](Maia_Opening_Context) | Legal opening branches and Stockfish reference |
| [Opening Mix](Maia_Opening_Mix) | Exact-opening reweighting and sensitivity |
| [Training Gap](Maia_Training_Gap) | Later-only versus early examples, one held-out opening |
| [Alternative Explanations](Maia_Alternative_Explanations) | Balanced knight labels, reset heads and move families |
| [Hanging Piece Intervention](Maia_Hanging_Piece_Intervention) | Named concept versus non-specific interventions |
| [Stress Tests](Maia_PhaseII_Stress_Tests) | Additional openings, ratings, input flags, layers and capture controls |

Use Python 3.12, Maia-2 0.11.0, PyTorch 2.8 and the dependencies described in the core README. Where a follow-up reads `positions.parquet`, place a local copy of `non-ai-phase1/data/moves_2024-06.parquet` under that name in that study folder. Official checkpoints should be downloaded by Maia-2 or supplied as documented. For the optional Stockfish comparisons set `STOCKFISH` to an official Stockfish 19 executable if you aren't using the original Apple Silicon path. No new raw game tables or checkpoint files are included.
