#!/usr/bin/env python3
"""閉じ切ったあとの持ち上げ: 手の高さが閉じた時から dz 上がるまでに手が水平に何 mm 動いたか・その間の支えの動き。 usage: rp_lift.py <版> <組_k> [支えの名前の一部=plate]"""
import json, sys, glob, numpy as np
nm, s = sys.argv[1], sys.argv[2]; key = sys.argv[3] if len(sys.argv) > 3 else "plate"; D = "work/t3lite/fxh/"
R = [json.loads(l) for l in open(f"{D}rp_{nm}_{s}.jsonl")]; st = s.rsplit("_", 1)[0]
for i, r in enumerate(R):
    ser = dict(r.get("oser", {})); ser.update(r["ser"]); sup = {n: np.asarray(v) * 1000 for n, v in ser.items() if key in n and len(v)}
    if not sup or not r["done"]: continue
    f = glob.glob(f"{D}rq_{nm}_{st}_tj/{r['task'][:120]}_ep{r['ep']}.npz")
    if not f: continue
    T = np.load(f[0], allow_pickle=True)["traj"]; gw = np.asarray(r["gw"]); op = np.asarray(r["op"]); n = min(len(T), len(gw))
    c0 = next((t for t in range(1, n) if gw[t] < gw[t - 1] - 5e-4), None)
    if c0 is None: continue
    c1 = next((t for t in range(c0, n - 1) if abs(gw[t + 1] - gw[t]) < 1e-4), c0 + 8)   # 閉じ切り
    e = T[:n, :3]; a = T[:n, 14:21]
    def lat(dz):
        t = next((t for t in range(c1, n) if e[t, 2] - e[c1, 2] >= dz), None); return (t, 1000 * float(np.linalg.norm(e[t, :2] - e[c1, :2]))) if t is not None else (None, -1)
    l1, l3 = lat(.01), lat(.03); o1 = 1000 * float(np.linalg.norm(op[min(c1 + 6, n - 1), :2] - op[c0, :2]))
    print(f"ep{i:2d} {r['task'][:44]:44s} {'ok ' if not r['collided'] else '衝d'}{r['steps']:3d} 閉じ t{c0}〜{c1} 幅 {gw[c1]:.4f} | 閉じる間の物 {1000*np.linalg.norm(op[c1,:2]-op[c0,:2]):4.1f}mm | 手が +1cm まで 水平 {l1[1]:5.1f}mm(t{l1[0]}) +3cm まで {l3[1]:5.1f}mm | 行動 xy/z(閉じ切り後 4 step) {np.round(np.abs(a[c1:c1+4,:2]).max(1),2)} / {np.round(a[c1:c1+4,2],2)} | " + " ".join(f"{k[:10]} 最大 {v.max():.1f} 閉じ切り時 {v[min(c1,len(v)-1)]:.1f}" for k, v in sup.items()))
