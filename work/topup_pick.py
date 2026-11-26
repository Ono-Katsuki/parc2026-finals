#!/usr/bin/env python
"""足し増しの選抜(2026-09-28、ユーザーの指示)。
40 本未満のセル(カテゴリ×基タスク)のうち、この教師系統で未収集の候補 id が 0 のものを、
既存タスクの init 5 番目以降(PARC_INIT_OFF)で追加収集するためのタスク一覧を書く。
選ぶ順: 元ファイルの成功本数が多いタスク(歩留まり優先)。接尾辞付きファイルが既にあるタスクは飛ばす。"""
import argparse, json, re, hashlib, os, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "oft_gpu"))
from rp_pick_tasks import base_of
fold = lambda b: re.sub(r"_moved$", "", b)
ap = argparse.ArgumentParser()
ap.add_argument("--gap", required=True); ap.add_argument("--pools", required=True, help="この系統のプール(カンマ区切り。先頭が出力先)")
ap.add_argument("--suffix", required=True); ap.add_argument("--per-cell", type=int, default=8); ap.add_argument("--target", type=int, default=40)
ap.add_argument("--tc", default="work/evalcfg/tc.json"); ap.add_argument("--out", required=True)
ap.add_argument("--skip-base", default="work/evalcfg/unsolvable_base.txt")
ap.add_argument("--spread", type=int, default=0, help="★ 09/28 配置を散らす: カテゴリごとに N タスク、init ブロックが最も少ないセルから、未使用ブロック(4,8,…,44)で集め直す。出力は <out>.off<k>")
ap.add_argument("--spread-cats", default="Background Textures,Light Conditions,Camera Viewpoints,Robot Initial States,Sensor Noise")
a = ap.parse_args()
gap = json.load(open(a.gap)); tc = json.load(open(a.tc))
excl = set()
for f in ("t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt"):
    excl |= {l.strip() for l in open(R / "work/evalcfg" / f) if l.strip()}
skip = {l.strip() for l in open(a.skip_base) if l.strip()} if Path(a.skip_base).is_file() else set()
pools = [Path(p) for p in a.pools.split(",")]
stem = lambda t: f"{t[:72]}_{hashlib.sha1(t.encode()).hexdigest()[:8]}"
have = {}   # stem -> path(元ファイル)
for p in pools:
    for f in p.glob("*.npz"):
        if f.name.endswith(f"{a.suffix}.npz"): continue
        have.setdefault(f.name[:-4], f)
done = {f.name[:-4 - len(a.suffix)] for p in pools for f in p.glob(f"*{a.suffix}.npz")}
cells = {}
for its in tc.values():
    for it in its:
        t = it["name"]; c = it["category"]
        if c == "Language Instructions" or t in excl: continue
        cells.setdefault((c, fold(base_of(t))), []).append(t)
def score(t):
    try:
        m = json.loads(str(np.load(have[stem(t)], allow_pickle=True)["meta"]))
        return -sum(1 for e in m["episodes"] if e.get("success") and not e.get("collided"))
    except Exception:
        return 0
out = []
for (c, b), ids in sorted(cells.items()):
    g = gap.get(c, {}).get(b)
    if b in skip or g is None or g["succ"] >= a.target or (g["att"] >= 40 and g["succ"] == 0): continue
    fresh = [t for t in ids if stem(t) not in have]
    if fresh: continue                          # まだ普通に集められる → 通常 pass に任せる
    cand = [t for t in ids if stem(t) in have and stem(t) not in done]
    cand.sort(key=lambda t: (score(t), t))
    take = cand[:a.per_cell]
    print(f"[{c}] {b[-50:]} succ {g['succ']}/{a.target} 候補 {len(cand)} → {len(take)} タスク", flush=True)
    out += take
Path(a.out).write_text("\n".join(out) + ("\n" if out else ""))
print(f"合計 {len(out)} タスク → {a.out}")
for f in Path(a.out).parent.glob(Path(a.out).name + ".off*"): f.unlink()   # 前回の残りを必ず消す(--spread 0 でも)
if a.spread > 0:
    # 既存タスクを別 init ブロックで集め直す。セルの順位 = 使用済みブロック数、同点は succ 少ない順
    blocks = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
    per_off = {}
    for c in a.spread_cats.split(","):
        rank = []
        for (cc, b), ids in cells.items():
            g = gap.get(cc, {}).get(b)
            if cc != c or b in skip or g is None or (g["att"] >= 40 and g["succ"] == 0): continue
            used = set(g.get("offs", [0])); nxt = [k for k in blocks if k not in used]
            if not nxt: continue
            rank.append((len(used), g["succ"], b, nxt[0], ids))
        rank.sort(key=lambda x: (x[0], x[1], x[2]))
        n = 0
        for used_n, su, b, k, ids in rank:
            if n >= a.spread: break
            sfx = f"_i{k}"
            done_k = {f.name[:-4 - len(sfx)] for p in pools for f in p.glob(f"*{sfx}.npz")}
            cand = [t for t in ids if stem(t) in have and stem(t) not in done_k]
            if not cand: continue
            cand.sort(key=lambda t: (score(t), t))
            per_off.setdefault(k, []).append(cand[0]); n += 1
            print(f"  spread [{c}] {b[-40:]} ブロック済 {used_n} → +{k}: {cand[0][-40:]}")
    for k, ts in per_off.items():
        Path(f"{a.out}.off{k}").write_text("\n".join(ts) + "\n")
    print("spread 合計", sum(len(v) for v in per_off.values()), "タスク / ブロック", sorted(per_off))
