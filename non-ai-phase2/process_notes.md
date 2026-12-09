05.12. wrote question and expectations first, loaded data, made baseline for move one, Elo table and chart, saved Q1 data for AI pair.

problems: first cell was code cell instead of markdown and gave SyntaxError. Elo categories were sorted alphabetically, fixed with reindex. one sentence had wrong number, 3.5% is accuracy and not Maia's e4 probability. p_e4 of 0 only means e4 is not in Maia's top 5.

06.12. board input check with official maia2 inference. read maia2 source files inference.py, main.py and utils.py to find how board is encoded. model downloaded second time into this folder, but git ignores it.

08.12. gradient saliency on starting position for Nf3 and e4, heatmaps and verdict.

time ran out after one technique, so second technique of the pair comes from Q2.

open observation: in one later position at ply 2 Maia predicts knight moving back with f3g1 at 98%. not part of Q1 and not checked further.
