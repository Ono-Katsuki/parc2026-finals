#!/usr/bin/env python3
"""★ 11/06 「見て次を答える」Qwen のデータ(ユーザーの指示)。mix の手本 → 1 コマ = 正面+手首+指示文+手先 → 次の開閉と位置の差。
   新しい sim は使わない。試験は元課題(source)ごと学習から外す。画像は npz のバイトをそのまま置く(読むときに 180° 回す)。
   ラベル: kind = 次の事象 close/open/done、at = 事象の手先 − 今の手先(m)、yaw = 事象での z 回り − 今(度)、via = min(t+H, 事象) の手先 − 今、grip = t+G の開閉。
   usage: see_data.py [出力 work/t3lite/see_ds] [--train 8000] [--test 500] [--H 20] [--G 4]"""
import argparse, glob, hashlib, json, os, random
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation as Rt
ap = argparse.ArgumentParser(); ap.add_argument("out", nargs="?", default="work/t3lite/see_ds"); ap.add_argument("--train", type=int, default=8000); ap.add_argument("--test", type=int, default=500); ap.add_argument("--H", type=int, default=20); ap.add_argument("--G", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out + "/img", exist_ok=True)
def frames(z, k):
    x = z[k]
    if x.dtype == object: return [bytes(v) for v in x]
    b = x.tobytes(); o = []; i = 0
    while i + 4 <= len(b):
        n = int.from_bytes(b[i:i + 4], "little"); o.append(b[i + 4:i + 4 + n]); i += 4 + n
    return o
def events(act):
    g = np.where(act[:, 6] > 0, 1, -1); ch = np.where(np.diff(g))[0] + 1
    return g, [c for i, c in enumerate(ch) if not ((i + 1 < len(ch) and ch[i + 1] - c < 3) or (i > 0 and c - ch[i - 1] < 3))]
byt = defaultdict(list); holdout = set(); tsrc = {}
for f in sorted(glob.glob("work/t3lite/mix/*/*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); s = m.get("source") or m["task_id"]; tsrc[m["task_id"]] = s
    if int(hashlib.sha1(s.encode()).hexdigest(), 16) % 8 == 0: holdout.add(s)
    byt[m["task_id"]].append(f)
print("試験の元課題", len(holdout), sorted(holdout), flush=True)
tr = sorted(t for t in byt if tsrc[t] not in holdout); te = sorted(t for t in byt if tsrc[t] in holdout)
print("学習の課題", len(tr), "試験の課題", len(te), flush=True)
PH = [("far", .25), ("near", .2), ("far2", .25), ("near2", .15), ("after", .15)]  # 閉じるまで・閉じる直前(直後を含む)・開くまで・開く直前(直後を含む)・開いたあと
rng = random.Random(0)
def make(tasks, n, split, f):
    k = 0; order = []
    while len(order) < n: order += rng.sample(tasks, len(tasks))
    for t in order[:n]:
        for _ in range(5):
            p = rng.choice(byt[t]); z = np.load(p, allow_pickle=True); m = json.loads(str(z["meta"])); s = z["state_0"]; ac = z["action_0"]; g, ev = events(ac)
            if len(ev) >= 2 and len(s) == len(ac): break
        else: continue
        e0, e1 = ev[0], ev[1]; T = len(ac); ph = rng.choices([x[0] for x in PH], [x[1] for x in PH])[0]
        tt = {"far": rng.randrange(0, max(1, e0 - 12)), "near": rng.randrange(max(0, e0 - 12), min(T, e0 + 6)), "far2": rng.randrange(min(e0 + 6, e1 - 1), max(e0 + 7, e1 - 12)), "near2": rng.randrange(max(0, e1 - 12), min(T, e1 + 6)), "after": rng.randrange(min(e1 + 6, T - 1), T)}[ph]
        nx = next((c for c in ev if c > tt), None); kind = "done" if nx is None else ("close" if g[nx] > 0 else "open"); ek = T - 1 if nx is None else nx
        F = frames(z, "front_0"); W = frames(z, "wrist_0"); q = Rt.from_quat(s[:, 3:7]); home = q[0]
        yw = lambda i: float((q[i] * home.inv()).as_rotvec()[2])
        via = min(tt + a.H, ek); ex = dict(id=f"{split}{k:05d}", task=t, src=tsrc[t], ins=m["instruction"], t=int(tt), T=T, ph=ph, vis=m.get("vis", ""), eef=[round(float(v), 4) for v in s[tt, :3]], finger=round(float(s[tt, 7]), 4), yaw=round(np.degrees(yw(tt)), 1),
                  kind=kind, at=[round(float(v), 4) for v in s[ek, :3] - s[tt, :3]], dyaw=round(np.degrees(yw(ek) - yw(tt)), 1), via=[round(float(v), 4) for v in s[via, :3] - s[tt, :3]], grip="close" if g[min(tt + a.G, T - 1)] > 0 else "open", tilt=round(float(np.degrees(np.linalg.norm((q[ek] * q[tt].inv()).as_rotvec()[:2]))), 1))
        open(f"{a.out}/img/{ex['id']}_f.jpg", "wb").write(F[tt]); open(f"{a.out}/img/{ex['id']}_w.jpg", "wb").write(W[tt])
        f.write(json.dumps(ex, ensure_ascii=False) + "\n"); k += 1
    print(split, k, flush=True)
with open(a.out + "/train.jsonl", "w") as f: make(tr, a.train, "tr", f)
with open(a.out + "/test.jsonl", "w") as f: make(te, a.test, "te", f)
print("SEE_DATA_DONE")
