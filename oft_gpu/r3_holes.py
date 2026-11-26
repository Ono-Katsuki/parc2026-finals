#!/usr/bin/env python3
"""10/30 手本の穴の一覧(records/2026-10-30/r3x.md の 2)。

採点と同じ init 0・seed 42 の手本(collect_dpo の npz、r3gen/<作り手>_i0)を作り手ごとに読み、
どれか 1 つでも成功(success かつ非衝突)した課題を「埋まった」とする。tc.json の T1/T2 の全課題から、まだ埋まっていない課題を書き出す。
  $P/r3holes_<Track>.txt  … 穴(どの作り手も成功していない、または未収集)
  標準出力 … カテゴリ別の 埋まった / 試して失敗 / 未収集 と、作り手ごとの成功数・ほかの作り手に無い成功
usage: r3_holes.py <tc.json> <$P> [--gens dgte_i0 fill_r1raw_i0 ...]
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CAT = {"T1": ("Background Textures", "Light Conditions"),
       "T2": ("Robot Initial States", "Sensor Noise", "Camera Viewpoints", "Objects Layout")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tc"); ap.add_argument("p")
    ap.add_argument("--gens", nargs="+", default=["dgte_i0"])
    a = ap.parse_args()
    P = Path(a.p)
    cat = {r["name"]: r["category"] for rows in json.load(open(a.tc)).values() for r in rows}
    ok, tried = defaultdict(set), set()   # 課題 → 成功した作り手
    for g in a.gens:
        n = 0
        for f in sorted((P / "r3gen" / g).glob("*.npz")):
            try:
                m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
            except Exception as e:  # 壊れた npz は数えて飛ばす(黙って 0 にしない)
                print(f"  ★ 読めない {g}/{f.name}: {type(e).__name__}")
                continue
            assert int(m.get("init_off") or 0) == 0 and int(m["seed0"]) == 42, (g, f.name, m.get("init_off"), m["seed0"])
            e = m["episodes"][0]; t = m["task_id"]; n += 1
            tried.add(t)
            if e.get("success") and not e.get("collided"):
                ok[t].add(g)
        own = Counter(next(iter(v)) for v in ok.values() if len(v) == 1)
        print(f"{g}: {n} 本・成功 {sum(g in v for v in ok.values())}・ほかの作り手に無い成功 {own.get(g, 0)}")
    for tr, cs in CAT.items():
        holes = []
        print(f"-- {tr}")
        for c in cs:
            xs = sorted(t for t, cc in cat.items() if cc == c)
            fill = sum(t in ok for t in xs); fail = sum(t in tried and t not in ok for t in xs); left = sum(t not in tried for t in xs)
            print(f"   {c}: {len(xs)} 課題 → 埋まった {fill}({fill / max(len(xs), 1):.1%})・試して失敗 {fail}・未収集 {left}")
            holes += [t for t in xs if t not in ok]
        (P / f"r3holes_{tr}.txt").write_text("\n".join(holes) + "\n")
        print(f"   穴 {len(holes)} 課題 → {P / f'r3holes_{tr}.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
