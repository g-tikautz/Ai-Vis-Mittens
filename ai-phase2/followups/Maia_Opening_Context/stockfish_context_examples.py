from pathlib import Path
import chess,chess.engine,json
p=Path(__file__).resolve().parent
eng=chess.engine.SimpleEngine.popen_uci(str(__import__('os').environ.get('STOCKFISH') or p/'stockfish-test/stockfish/stockfish-macos-universal'),timeout=90)
eng.configure({'Threads':1,'Hash':32})
out={}
try:
 for seq in [('e4',),('d4',),('e4','e5'),('e4','d5'),('d4','e5'),('d4','d5')]:
  b=chess.Board()
  for a in seq:b.push_san(a)
  if not b.turn:b=b.mirror()
  targets=['g1f3','b1c3']; results={}
  for n in [300000,2000000]:
   vals=[]
   for m in targets:
    r=eng.analyse(b,chess.engine.Limit(nodes=n),root_moves=[chess.Move.from_uci(m)],game=object())
    vals.append((r['score'].pov(b.turn).score(mate_score=100000),r['depth']))
   results[n]={'scores_and_depths':vals,'gap_cp':vals[0][0]-vals[1][0]}
  out[' '.join(seq)]=results
  print(seq,results,flush=True)
finally:eng.quit()
(p/'context_followup/stockfish_examples.json').write_text(json.dumps(out,indent=2))
