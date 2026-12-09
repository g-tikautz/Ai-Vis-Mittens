Question 1 data: first moves

q1_first_moves.parquet contains first white move from all 10,000 games, one row per game

Key columns:
move - the move the human played
maia_move - Maia 2 top predicted move is always g1f3
maia_p_top1 - Maia 2 probability for top move
maia_p_e4 - Maia 2 probability for e2e4
maia_elo_cat_self - the player elo category as Maia 2 sees it

moves are in UCI format
