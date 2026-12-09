from pathlib import Path
import concurrent.futures as cf,atexit,threading
import pandas as pd,numpy as np,chess,chess.engine
p=Path(__file__).parent
exe=__import__('os').environ.get('STOCKFISH') or p/'stockfish-test/stockfish/stockfish-macos-universal'
o=p/'context_followup'
co=pd.read_parquet(o/'cohort.parquet')
src=pd.read_parquet(p/'positions.parquet',columns=['game_id','ply','fen'])
assert not src.duplicated(['game_id','ply']).any()
z=co.loc[co.band.eq('1-3')].reset_index(names='row').merge(src,on=['game_id','ply'],validate='one_to_one')
def canonical(fen):
 b=chess.Board(fen)
 if not b.turn:b=b.mirror()
 return ' '.join(b.fen().split()[:4])+' 0 1'
z['normalized']=z.fen.map(canonical)
srcs=sorted(z.normalized.unique())
print('positions',len(z),'unique',len(srcs),flush=True)
rng=np.random.default_rng(20261206)
deep=set(rng.choice(srcs,min(100,len(srcs)),replace=False))
local=threading.local()
engines=[]
def run(fen):
 if not hasattr(local,'engine'):
  eng=chess.engine.SimpleEngine.popen_uci(str(exe),timeout=30)
  eng.configure({'Threads':1,'Hash':16});engines.append(eng);local.engine=eng
 b=chess.Board(fen);target=[chess.Move.from_uci(x) for x in ('g1f3','b1c3')]
 assert all(m in b.legal_moves for m in target)
 def score(move,n):
  result=local.engine.analyse(b,chess.engine.Limit(nodes=n),root_moves=[move],game=object())
  return result['score'].pov(b.turn).score(mate_score=100000)
 def gap(n): return score(target[0],n)-score(target[1],n)
 return fen,gap(12000),gap(60000) if fen in deep else np.nan
try:
 with cf.ThreadPoolExecutor(max_workers=3) as pool:
  scores=list(pool.map(run,srcs))
finally:
 for e in engines:e.quit()
table=pd.DataFrame(scores,columns=['normalized','gap12k','gap60k'])
z=z.merge(table,on='normalized',validate='many_to_one')
z[['row','gap12k','gap60k']].to_parquet(o/'stockfish_scores.parquet',index=False)
print('DONE STOCKFISH',flush=True)
