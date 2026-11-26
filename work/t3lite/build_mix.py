#!/usr/bin/env python3
"""★ 11/03 t3lite(T3 の小さいモデル)を Mac で。box の r3t3m_data.sh と同じ規則で T3 の配合を Mac に組み直す(box の /work と S3 は失った)。
  プール: HF_DATA2_USER に上げていた Mac 産(work/pool_t3*、r3t3m_data.sh の ONSWO の一覧)+ katsukiono の t3pools(box 産、work/t3lite/t3pools_hf と Mac にある d7m・m1・m2)。
  box にだけあった pool_t3g1101_p5*・d9*・rim* などは退避しておらず無い。
  群: pool_t3lang → t3lang(間引き 6)・R2 の 8 プール → t3r2(間引き 3)・ほか → t3grid(1)。GROUPS.json に書き、t3lite.py feats がコマの間引きに掛ける。
  除く: work/evalcfg/r2t3f_exclude.txt・*_black・300 step 超・失敗/衝突・box 産プールの真っ黒(先頭・中央・最後の正面/手首の画素平均 < 3)。
usage: ./venv/bin/python work/t3lite/build_mix.py [出力 既定 work/t3lite/mix]
"""
import glob
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "work/t3lite/mix"
ONSWO = ("pool_t3s pool_t3s2 pool_t3s3 pool_t3v pool_t3v2 pool_t3x2 pool_t3b pool_t3b2 pool_t3lang pool_t3c1019 pool_t3c1020 pool_t3u1019 pool_t3u1020 "
         "pool_t3u1020h pool_t3u1020i pool_t3g1028_p1a pool_t3g1028_p1b pool_t3g1028_p1d pool_t3g1028_p2a pool_t3g1028_p2b pool_t3g1028_p3a pool_t3g1028_p3b "
         "pool_t3art1028 pool_t3g1031_p4a pool_t3g1031_p4b pool_t3g1101_d6ma pool_t3g1101_d6mb").split()
KATSU_LOCAL = "pool_t3g1101_d7ma pool_t3g1101_d7mb pool_t3g1102_m1 pool_t3g1102_m2".split()   # katsukiono にもあるが Mac に元がある
R2 = {"pool_t3s", "pool_t3s2", "pool_t3s3", "pool_t3v", "pool_t3v2", "pool_t3x2", "pool_t3b", "pool_t3b2"}
pools = [R / "work" / n for n in ONSWO + KATSU_LOCAL] + sorted(Path(p) for p in glob.glob(str(R / "work/t3lite/t3pools_hf/pool_t3*")))
exf = R / "work/evalcfg/r2t3f_exclude.txt"
ex = {l.strip() for l in open(exf) if l.strip()} if exf.exists() else set()


def frames(z, k):
    a = z[k]
    if a.dtype == object:
        return [bytes(x) for x in a]
    b = a.tobytes(); out = []; i = 0
    while i + 4 <= len(b):
        n = int.from_bytes(b[i:i + 4], "little"); out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


if OUT.exists():
    sys.exit(f"★ {OUT} が既にある(作り直すなら消してから)")
for g in ("t3grid", "t3r2", "t3lang"):
    (OUT / g).mkdir(parents=True)
cnt = Counter(); steps = Counter(); drop = Counter(); cells = {}; missing = []
for d in pools:
    pn = d.name
    if not d.is_dir():
        missing.append(pn); continue
    g = "t3lang" if pn == "pool_t3lang" else ("t3r2" if pn in R2 else "t3grid")
    check = "t3pools_hf" in str(d)
    for f in sorted(d.glob("*.npz")):
        if f.name.endswith(".objpos.npz"):
            continue
        if f"{pn}/{f.name}" in ex:
            drop["除外の一覧"] += 1; continue
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            drop["読めない"] += 1; continue
        T = int(e.get("steps") or len(z["action_0"]))
        if T > 300 or not e.get("success", True) or e.get("collided"):
            drop["300 超・失敗"] += 1; continue
        if check:
            try:
                fr, wr = frames(z, "front_0"), frames(z, "wrist_0"); idx = [0, len(fr) // 2, len(fr) - 1]
                if any(np.asarray(Image.open(io.BytesIO(x[i])).convert("RGB")).mean() < 3 for x in (fr, wr) for i in idx):
                    drop["真っ黒"] += 1; continue
            except Exception:
                drop["画像が読めない"] += 1; continue
        os.symlink(f.resolve(), OUT / g / f"{pn}__{f.name}")
        cnt[g] += 1; steps[g] += T
        if g == "t3grid":
            cells[m["task_id"]] = cells.get(m["task_id"], 0) + 1
st = {"t3grid": 1, "t3r2": 3, "t3lang": 6}
json.dump(st, open(OUT / "GROUPS.json", "w"))
for g in st:
    print(f"  {g:7s} {cnt[g]:5d} 本・step 計 {steps[g]:9,d} → 間引き {st[g]}")
print(f"  除いた {dict(drop)}  無いプール {missing}")
v = sorted(cells.values())
print(f"  格子のマス {len(cells)}・1 マスの手本 中央 {v[len(v) // 2] if v else 0}")
json.dump({"cells": cells, "count": cnt, "steps": steps, "missing": missing}, open(OUT / "MIX.json", "w"), ensure_ascii=False)
print("BUILD_MIX_DONE", OUT)
