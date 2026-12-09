on move one humans play e4 60.8%, d4 26.3% and Nf3 3.5%. Maia-2 predicts Nf3 in every starting position, so accuracy is 3.5%.

not pipeline bug, official maia2 inference on starting position also gives Nf3 47.5% and e4 is not in top 5.

Elo does not change which move Maia predicts. confidence in Nf3 grows from 0.38 below 1100 to 0.56 at 2000 and above, while human e4 share goes down from 66 to 68% to 53%.

gradient saliency: Nf3 map is brightest around g1 and h1, on the knight and rook next to it. target square f3 is not among brightest. e4 map lights up e2 and e4, which confirms board orientation.

board input expectation: contradicted. model reacts to real board features, not to broken input.

rating input expectation: confirmed for predicted move, but Elo changes confidence.

limitations: only gradient saliency, one Elo of 1500, only starting position and different colour scales on two maps.
