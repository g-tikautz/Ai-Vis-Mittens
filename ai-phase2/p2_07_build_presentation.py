"""Build the offline presentation explorer from already-measured results (no model run).

Inputs (all measured earlier in Phase II):
  knight_story_layers.html        embedded story data (single-layer sweeps + 128 joint layer subsets)
  results/knight_by_ply.csv       Analysis 1, knight excess by ply (blitz rows used for context)
  results/knight_mixed.json       per-layer strengths from p2_09_knight_mixed.py (separate payload)
  results/knight_counts.json      v2 counts from p2_08 (only used to cross-check the overlap)
Output:
  knight_explorer_presentation.html  (from knight_explorer_presentation.template.html)

The story payload is copied as the exact same JSON text, so every number is byte-identical to the
previous explorer. Run from the worktree root:
  .venv/Scripts/python.exe ai-phase2/p2_07_build_presentation.py
"""
import csv
import json
import re
from pathlib import Path

P2 = Path(__file__).resolve().parent
SRC = P2 / "knight_story_layers.html"
TPL = P2 / "knight_explorer_presentation.template.html"
OUT = P2 / "knight_explorer_presentation.html"
PAT = r'<script type="application/json" id="story-data">(.+?)</script>'


def main():
    raw = re.search(PAT, SRC.read_text(encoding="utf-8-sig"), re.S)
    if not raw:
        raise SystemExit(f"no story-data payload in {SRC}")
    payload = raw[1]
    data = json.loads(payload)
    for k in ("start", "early"):
        c = data["cohorts"][k]
        assert len(c["layerMaps"]) == 128 and len(c["layerMaps"][0]) == 2 and len(c["layerMaps"][0][0]) == 32
        assert all(len(c["layers"][l]["after"]) == 5 for l in data["layers"])
    assert len(data["layers"]) == 7 and data["cohorts"]["early"]["n"] == 128

    rows = [r for r in csv.DictReader((P2 / "results" / "knight_by_ply.csv").open(encoding="utf-8"))
            if r["tc"] == "blitz"]
    ctx = {"source": "results/knight_by_ply.csv (blitz rows)",
           "nGames": int(rows[0]["n"]),
           "byPly": [{"ply": int(r["ply"]), "excess": round(float(r["excess_top1_pp"]), 3),
                      "lo": round(float(r["lo1"]), 3), "hi": round(float(r["hi1"]), 3),
                      "n": int(r["n"])} for r in rows]}
    assert [r["ply"] for r in ctx["byPly"]] == list(range(24))

    # Per-layer strengths from p2_09: a separate payload, checked against the story and the v2 counts.
    mix = json.loads((P2 / "results" / "knight_mixed.json").read_text(encoding="utf-8"))
    v2 = json.loads((P2 / "results" / "knight_counts.json").read_text(encoding="utf-8"))
    assert mix["strengths"] == data["strengths"] and mix["layers"] == data["layers"]
    codes = mix["codes"]
    assert len(codes) == 2863 == len(set(codes)) and 0 not in codes
    idx = {c: i for i, c in enumerate(codes)}
    for k in ("start", "early"):
        cc, ref, chk = mix["cohorts"][k], data["cohorts"][k], mix["checks"][k]
        arr = cc["data"]
        assert cc["n"] == ref["n"] and len(arr) == len(codes) * 32 * 6
        assert cc["base"][0] == ref["headToHead"] and cc["base"][3:5] == ref["top"], k
        assert chk["uniformEqualV2"] == 254
        must = ("g1 Block3 100%", "b1 Block3 100%", "g1 ramp-in", "g1 b3-plus-quarter", "b1 b3-plus-quarter")
        for name, v in chk["guided"].items():   # page cases must match exactly; other checks within one position
            assert v["equal"] or (name not in must and max(abs(x - y) for x, y in zip(v["direct"], v["sweep"])) <= 1), (k, name)
            if not v["equal"]:
                print(f"note: {k} {name}: direct {v['direct']} vs sweep {v['sweep']} (near-tie, batch layout)")
        for mask in range(1, 128):           # independent re-check of the overlap with v2
            for si, d in ((0, 2), (1, 4)):
                i = idx[sum(d * 5 ** j for j in range(7) if mask >> j & 1)]
                for sq in range(32):
                    o = (i * 32 + sq) * 6
                    above, to_nc3, nf3_top, nc3_top = arr[o:o + 4]
                    to_nf3 = above - cc["base"][0] + to_nc3
                    assert [above, to_nc3, to_nf3, nf3_top, nc3_top] == v2["cohorts"][k]["counts"][mask][si][sq], (k, mask, si, sq)
    mix_text = json.dumps(mix, separators=(",", ":"), allow_nan=False)

    tpl = TPL.read_text(encoding="utf-8")
    assert tpl.count("__STORY_DATA__") == 1 and tpl.count("__CONTEXT_DATA__") == 1 and tpl.count("__MIX_DATA__") == 1
    for bad in ("\u2014", "http://", "https://", "<link", "@import"):
        assert bad not in tpl, f"template contains forbidden token {bad!r}"
    html = tpl.replace("__STORY_DATA__", payload).replace(
        "__CONTEXT_DATA__", json.dumps(ctx, separators=(",", ":"), allow_nan=False)).replace(
        "__MIX_DATA__", mix_text)
    OUT.write_text(html, encoding="utf-8")

    # Round-trip check: embedded text is byte-identical to the source payload.
    back = re.search(PAT, OUT.read_text(encoding="utf-8"), re.S)[1]
    assert back == payload and json.loads(back) == data
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes); story payload identical "
          f"({len(payload):,} chars); mix payload {len(mix_text):,} chars, {len(codes):,} settings; context {len(ctx['byPly'])} plies, {ctx['nGames']} games")


if __name__ == "__main__":
    main()
