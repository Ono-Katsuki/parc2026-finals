#!/usr/bin/env python3
"""11/02 Mac で作った T3 の手本のプールを HF に上げる前に点検する(r3t3m_data.sh は HF 経由のプールの真っ黒を見ないため)。
前・手首の最初・中央・最後のコマの画素平均が 3 未満なら黒 → <pool>_black/ へ移す。300 step 超・失敗・衝突も移す。
usage: python t3pool_black_check.py work/pool_t3g1102_m1"""
import glob, io, json, os, shutil, sys
import numpy as np
from PIL import Image
d = sys.argv[1].rstrip("/"); bad_dir = d + "_black"


def frames(z, k):
    b = z[k].tobytes(); out = []; i = 0
    while i + 4 <= len(b):
        n = int.from_bytes(b[i:i + 4], "little"); out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


n = ok = 0; why = {}
for f in sorted(glob.glob(d + "/*.npz")):
    n += 1; w = None
    try:
        z = np.load(f, allow_pickle=True); e = json.loads(str(z["meta"]))["episodes"][0]
        T = int(e.get("steps") or len(z["action_0"]))
        fr, wr = frames(z, "front_0"), frames(z, "wrist_0")
        if T > 300 or not e.get("success") or e.get("collided"):
            w = "300 超・失敗・衝突"
        elif len(fr) != T or len(wr) != T:
            w = "コマ数が step と違う"
        elif any(np.asarray(Image.open(io.BytesIO(x[i])).convert("RGB")).mean() < 3 for x in (fr, wr) for i in (0, len(x) // 2, len(x) - 1)):
            w = "真っ黒"
    except Exception as ex:
        w = f"読めない {type(ex).__name__}"
    if w:
        os.makedirs(bad_dir, exist_ok=True); shutil.move(f, os.path.join(bad_dir, os.path.basename(f))); why[w] = why.get(w, 0) + 1
    else:
        ok += 1
print(f"{d}: {n} 本中 {ok} 本が通過、外した {why}")
