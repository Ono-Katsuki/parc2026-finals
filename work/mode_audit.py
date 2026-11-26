#!/usr/bin/env python
"""モード混在の監査(2026-09-19)。同じ場面(task_id、人手再生は基タスク)に解き方が何通りあるかを、
把持時点の「接近方位(把持前 10 step の EE 変位の水平角)」と「手先 yaw」で粗く数える。
モード = 方位 45° 刻みのビンに 20% 以上の質量がある山。OFT(L1 回帰)はモードを平均するので、混在は迷いの元。"""
import sys, json, glob, re, collections, numpy as np
SUF = re.compile(r"(_table_\d+|_light_\d+|_noise_\d+|_language_\d+.*|_level\d+_sample\d+|_view_\d+_\d+_\d+_\d+_\d+_initstate_\d+|_add_\d+|_moved_.*)$")
def base(n):
    for _ in range(3): n = SUF.sub("", n)
    return n
def feats(st, ac):
    g = np.argmax(ac[:, 6] > 0) if (ac[:, 6] > 0).any() else None
    if g is None or g < 12: return None
    d = st[g, :3] - st[g - 10, :3]; az = np.degrees(np.arctan2(d[1], d[0]))
    x, y, z, w = st[g, 3:7]; yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return az, yaw, g
for pool in sys.argv[1:]:
    groups = collections.defaultdict(list); n = 0
    for f in glob.glob(pool + "/*.npz"):
        d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"]))
        key = base(m["task_id"])   # 基タスク単位(収集は 1 変種 4 本しか無いので変種をまとめる。Objects/RIS は init が違う点に注意)
        for i, e in enumerate(m["episodes"]):
            if not e.get("success") or e.get("collided") or f"state_{i}" not in d.files: continue
            r = feats(np.asarray(d[f"state_{i}"], np.float32), np.asarray(d[f"action_{i}"], np.float32))
            if r: groups[key].append(r); n += 1
    multi = 0; tot = 0; spread = []
    for k, v in groups.items():
        if len(v) < 6: continue
        tot += 1; az = np.array([x[0] for x in v])
        h, _ = np.histogram(az, bins=8, range=(-180, 180)); modes = int((h / len(az) >= 0.2).sum())
        multi += modes >= 2; spread.append(np.std(np.array([x[1] for x in v])))
    print(f"{pool}: 成功 {n} 本 / 場面 {tot}(6 本以上) / 方位 2 モード以上 {multi} ({100*multi/max(tot,1):.0f}%) / yaw の標準偏差 中央 {np.median(spread) if spread else 0:.1f}°")
