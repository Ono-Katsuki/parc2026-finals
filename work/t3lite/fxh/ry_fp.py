#!/usr/bin/env python3
"""ry 網の誤り(誤って回す・見落とし)を 1 枚ずつ出す。usage: ry_fp.py <ry.pt> <dir,dir,...> [見当のずれ m=0]"""
import sys, glob, json, os, numpy as np, torch
sys.path.insert(0, "work/t3lite"); from yaw_net import Enc, GMU, GSD; import ry_net as R
W = torch.load(sys.argv[1], weights_only=False, map_location="cpu"); dev = "mps"; enc = Enc(W["ref"], dev); m = R.RyNet(W["d"]).to(dev).eval(); m.load_state_dict(W["net"]); s = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0; rng = np.random.default_rng(1)
RIM = lambda n: ("bowl" in n or "plate" in n or "mug" in n)
for d in sys.argv[2].split(","):
    fs = sorted(glob.glob(f"work/t3lite/{d}/*.npz")); I, P, K, N = [], [], [], []
    for f in fs:
        try: z = np.load(f, allow_pickle=True); mt = json.loads(str(z["meta"])); p = mt["world"]["obj"]; n = mt["obj_name"]
        except Exception: continue
        if not n or p is None: continue
        I.append(z["image"]); P.append(p); K.append(R.kind(mt.get("task", os.path.basename(f)), n, p)); N.append((os.path.basename(f)[:70], mt.get("task", "?")[:58], n.lower(), mt.get("init"), mt.get("cond") or mt.get("pert")))
    I = np.stack(I); P = np.asarray(P, np.float32); K = np.asarray(K)
    with torch.no_grad():
        F = torch.cat([enc(I[k:k + 32]).cpu() for k in range(0, len(I), 32)])
        g = torch.as_tensor(((P + rng.normal(0, 1, P.shape).astype(np.float32) * np.array([s, s, s * .6], np.float32)) - GMU) / GSD)
        y = torch.cat([m(F[k:k + 256].float().to(dev), g[k:k + 256].to(dev)).cpu() for k in range(0, len(F), 256)]).numpy()
    on = y[:, 0] > 0; rim = np.array([RIM(t[2]) for t in N]); print(d, len(I), "枚 | 誤って回す(縁の型)", int((on & (K == 0) & rim).sum()), "見落とし", int((~on & (K > 0)).sum()))
    for i in np.where((on & (K == 0) & rim) | (~on & (K > 0)))[0]:
        print("  %s %s | %s | 物 %s 位置 [%+.3f %+.3f %.3f] | 回す %+.1f 側 %+.1f | init %s" % ("誤回" if K[i] == 0 else "見落", N[i][1], N[i][2][:22], "", P[i][0], P[i][1], P[i][2], y[i, 0], y[i, 1], N[i][3]))
