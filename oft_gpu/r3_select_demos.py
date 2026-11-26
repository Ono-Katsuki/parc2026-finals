#!/usr/bin/env python3
"""★ 10/30 夜 暗記させる手本を 1 課題 1 本に選ぶ(次の T2 暗記 r3t2m 用。T1 にも使える)。記録 records/2026-10-30/r3x.md。
r3gen の下の作り手(平均化 OFT・gvSS・先生・移植・最短路の先生・平滑化)を横断して、採点の条件(init 0・seed 42・成功・非衝突・300 step 未満)の手本から
課題ごとに 1 本: 平滑化した手本(ppds*)を優先 → 残りは手先の jerk(採点の滑らかさの項と同じ定義)が小さいもの。
出力は r3gen/<出力名>/ への symlink(名前は <作り手>__<元の名前>)。make_mix は meta の task_id で読むので名前は自由。
  usage: r3_select_demos.py $P <tc.json> --cats "<カテゴリ,…>" --out dgte_t2sel [--dry]
"""
import argparse, collections, glob, json, os
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("P"); ap.add_argument("tc")
ap.add_argument("--cats", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--skip", default="_smooth_src,evr1gv_i0", help="使わない置き場(カンマ区切り)")
ap.add_argument("--dry", action="store_true")
ap.add_argument("--prefer", default="", help="平滑化(ppds*)よりも先に選ぶ置き場(カンマ区切り、先頭ほど優先。★ 10/31 速い手本の移植 tplfast_i0・典型に揃えた移植 tplcan_i0)")
a = ap.parse_args()
P = Path(a.P); G = P / "r3gen"
cat = {r["name"]: r["category"] for rows in json.load(open(a.tc)).values() for r in rows}
cats = set(c.strip() for c in a.cats.split(","))
skip = set(a.skip.split(",")) | {a.out}
prefer = [x for x in a.prefer.split(",") if x]   # 並びが優先順(先頭ほど先)
best = {}; n_cand = collections.Counter(); why = collections.Counter()
for d in sorted(x for x in G.iterdir() if x.is_dir()):
    if d.name in skip or "90" in d.name:
        continue
    for f in d.glob("*.npz"):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            why["読めない"] += 1; continue
        t = m["task_id"]
        if cat.get(t) not in cats:
            continue
        if int(m.get("init_off") or 0) != 0 or int(m.get("seed0", 42)) != 42 or int(e.get("seed", 42)) != 42:
            why["採点の条件でない"] += 1; continue
        if not e.get("success") or e.get("collided"):
            continue
        st = np.asarray(z["state_0"], np.float64)
        if len(st) >= 300 or len(st) < 4:
            why["長さ"] += 1; continue
        ej = float(np.linalg.norm(np.diff(st[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean())
        key = (prefer.index(d.name) if d.name in prefer else len(prefer) if d.name.startswith("ppds") else len(prefer) + 1, ej)
        n_cand[d.name] += 1
        if t not in best or key < best[t][0]:
            best[t] = (key, f, d.name)
src = collections.Counter(v[2] for v in best.values())
ej = [v[0][1] for v in best.values()]
print(f"課題 {len(best)}(カテゴリ {dict(collections.Counter(cat[t] for t in best))})")
print(f"選んだ作り手: {dict(src.most_common())}")
print(f"手先 jerk の中央 {np.median(ej):.2f}・90% {np.percentile(ej, 90):.2f}  除外 {dict(why)}")
if not a.dry:
    out = G / a.out; out.mkdir(parents=True, exist_ok=True)
    real = [f for f in out.glob("*.npz") if not f.is_symlink()]
    if real:
        raise SystemExit(f"★ {out} に実体のファイルが {len(real)} 本ある(symlink の置き場でない)→ 何も消さずに止める")
    for f in out.glob("*.npz"):
        f.unlink()   # 自分が作った symlink だけ(実体は元の置き場)
    for t, (k, f, dn) in best.items():
        os.symlink(f, out / f"{dn}__{f.name}")
    print(f"→ {out}({len(best)} 本の symlink)")
