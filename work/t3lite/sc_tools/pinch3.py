#!/usr/bin/env python3
"""縁つまみ: 指の閉じる向き(手先の y 軸)と、物の中心→手の向き(半径)のなす角(0 = 壁をまたいで半径方向に閉じる)。支えの動き・引きずりと並べる。
   usage: pinch3.py <版> <組_k…> [-v]"""
import sys, json, numpy as np, collections
from scipy.spatial.transform import Rotation as Rt
V = sys.argv[1]; A = [a for a in sys.argv[2:] if a != "-v"]; VB = "-v" in sys.argv; D = "work/t3lite/fxh/"; T = []
for s in A:
    for r in (json.loads(l) for l in open(f"{D}rp_{V}_{s}.jsonl")):
        gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); n = len(gw)
        if not r.get("obj") or len(op) != n: continue
        cl = [k for k in range(1, n) if gw[k] < gw[k - 1] - 5e-4 and gw[k - 1] > .036]; best = None
        for t0 in cl:
            lf = next((k for k in range(t0, min(t0 + 30, n)) if op[k, 2] - op[t0, 2] > .004), None)
            if lf is not None and op[min(lf + 12, n - 1), 2] - op[t0, 2] > .02: best = (t0, lf); break
        if best is None: continue
        t0, lf = best
        if gw[lf] >= .012: continue
        tj = np.load(f"{D}rq_{V}_{s.rsplit('_', 1)[0]}_tj/{r['task']}_ep{r['rec']['ep']}.npz")["traj"]
        if lf >= len(tj): continue
        e = tj[t0, :3]; R = Rt.from_quat(tj[t0, 3:7]); ax = R.apply([0, 1.0, 0])[:2]; ax /= np.linalg.norm(ax) + 1e-9; rd = e[:2] - op[t0, :2]; h0 = float(np.linalg.norm(rd)); rd /= h0 + 1e-9
        ang = float(np.degrees(np.arccos(np.clip(abs(ax @ rd), 0, 1)))); yaw = float(R.as_euler("xyz", degrees=True)[2])
        ser = dict(r.get("oser", {})); ser.update(r["ser"]); sup = {nm: max(v[t0:min(lf + 8, n)]) for nm, v in ser.items() if nm != r["obj"] and v}; sm = max(sup.values()) if sup else 0.0
        T.append(dict(s=s, task=r["task"], ep=r["rec"]["ep"], obj=r["obj"].rsplit("_", 1)[0], ok=r["done"] and not r["collided"], done=r["done"], ang=ang, yaw=yaw, h0=h0, drag=float(np.linalg.norm(op[lf, :2] - op[t0, :2])), sm=sm, steps=r["steps"], rd=np.degrees(np.arctan2(rd[1], rd[0]))))
print(V, "縁つまみ", len(T), "本")
a = np.array([t["ang"] for t in T]); sm = np.array([t["sm"] for t in T]) * 1000; dr = np.array([t["drag"] for t in T]) * 1000
for lo, hi in ((0, 10), (10, 20), (20, 35), (35, 91)):
    k = (a >= lo) & (a < hi)
    if k.sum(): print(f"  角 {lo:2d}〜{hi:2d}度: {int(k.sum()):3d} 本・支えが 1mm 超 {int((sm[k] > 1).sum())}・0.3mm 超 {int((sm[k] > .3).sum())}・引きずり 中央 {np.median(dr[k]):4.1f}mm・成功 {sum(T[i]['ok'] for i in np.where(k)[0])}")
G = collections.defaultdict(list)
for t in T: G[t["obj"]].append(t)
for k, v in sorted(G.items(), key=lambda kv: -len(kv[1])): print(f"  {k[:22]:22s} {len(v):3d} 本 角 中央 {np.median([t['ang'] for t in v]):4.1f}(最大 {max(t['ang'] for t in v):4.1f}) 手の yaw 中央 {np.median([t['yaw'] for t in v]):+6.1f} 半径の向き 中央 {np.median([t['rd'] for t in v]):+6.1f}")
if VB:
    for t in sorted(T, key=lambda t: -t["sm"])[:40]: print(f"  {t['s']:9s} {t['task'][:44]:44s} ep{t['ep']} {'ok ' if t['ok'] else ('衝d' if t['done'] else '-- ')}{t['steps']:3d} 角 {t['ang']:4.1f} yaw {t['yaw']:+6.1f} 半径の向き {t['rd']:+6.1f} 手−物 {t['h0']*1000:5.1f} 引きずり {t['drag']*1000:5.1f} 支え {t['sm']*1000:5.1f}mm")
