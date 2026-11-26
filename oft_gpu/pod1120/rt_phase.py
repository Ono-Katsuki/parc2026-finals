#!/usr/bin/env python3
"""★ 11/21 2 つの評価結果で、名前に合う課題の「指の指令が切り替わった step」と「止まっていた step(0.1cm/step 未満)の場所」を並べる(長い課題でどの段で時間を失ったかを見る)。
   usage: rt_phase.py <置き場 A> <置き場 B> <課題名の正規表現> [最大本数]   印 RT_PHASE_DONE"""
import json, re, sys
from pathlib import Path

import numpy as np


def L(d, pat):
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        except Exception: continue
        if not re.search(pat, m["task_id"]): continue
        e = m["episodes"][0]; s = np.asarray(z["state_0"], np.float64); a = np.asarray(z["action_0"], np.float64); g = a[:, 6] > 0
        sw = [int(i) + 1 for i in np.nonzero(np.diff(g.astype(int)))[0]]; v = np.linalg.norm(np.diff(s[:, :3], axis=0), axis=1); st = v < .001
        runs = []; i = 0
        while i < len(st):
            if st[i]:
                j = i
                while j < len(st) and st[j]: j += 1
                if j - i >= 5: runs.append((i, j - i))
                i = j
            else: i += 1
        out[m["task_id"]] = (bool(e["success"]) and not bool(e["collided"]), int(e["steps"]), sw, runs, int(st.sum()))
    return out


A, B = L(sys.argv[1], sys.argv[3]), L(sys.argv[2], sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
for t in sorted(set(A) & set(B))[:n]:
    print(t[:100])
    for nm, r in (("A", A[t]), ("B", B[t])): print(f"   {nm} {'成功' if r[0] else '失敗'} {r[1]:3d} step  指の切替 {r[2]}  止まり計 {r[4]}  5 step 以上の止まり(開始, 長さ) {r[3]}")
print("RT_PHASE_DONE")
