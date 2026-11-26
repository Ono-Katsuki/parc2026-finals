#!/usr/bin/env python3
"""★ 11/20 向きの網(本 yaw・モカ yawmk = 180 度で畳む / フライパン fpn = 全周 + 中心の直し)を、学習せずに npz(F/P/Y/N)で測る。
   見当(物の位置)のずれ 0・3・6cm で、向きの誤差の 中央・15 度内・25 度内・25 度超の本数(課題ごと)。fp は中心の直しの残りも。
   usage: yaw_err.py <ref(yaw.pt)> <yaw|full|fp> <網.pt,...> <npz,...>"""
import sys, io, collections, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import yaw_net as YN, fp_net as FP
from PIL import Image
ref, kind, nets, files = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(",")
dev = "cuda" if torch.cuda.is_available() else "mps"; enc = YN.Enc(ref, dev); dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"))
D = {}
for f in files:
    z = np.load(f, allow_pickle=True)
    if not len(z["F"]): continue
    ims = np.stack([dec(b) for b in z["F"]]); D[f.split("/")[-1][:-4]] = (torch.cat([enc(ims[k:k + 32]).cpu() for k in range(0, len(ims), 32)]), z["P"].astype(np.float32), z["Y"].astype(np.float32), [str(t)[:46] for t in z["N"]])
for nf in nets:
    ck = torch.load(nf, map_location="cpu", weights_only=False); m = (FP.FPNet(ck["d"], no=ck.get("no", 4)) if kind == "fp" else YN.YawNet(ck["d"])).to(dev); m.load_state_dict(ck["net"]); m.eval()
    for dn, (F, P, Y, N) in D.items():
        for s in (.0, .03, .06):
            rng = np.random.default_rng(1); nz = rng.normal(0, 1, P.shape).astype(np.float32) * np.array([s, s, s * (.3 if kind == "fp" else .6)], np.float32); g = torch.as_tensor(((P + nz) - YN.GMU) / YN.GSD, device=dev)
            with torch.no_grad(): y = torch.cat([m(F[k:k + 256].to(dev), g[k:k + 256]).cpu() for k in range(0, len(F), 256)]).numpy()
            th = np.radians(Y if kind in ("full", "fp") else 2 * (Y + 90)); d = np.arctan2(y[:, 1], y[:, 0]) - th; e = np.degrees(np.abs(np.arctan2(np.sin(d), np.cos(d)))) / (1 if kind in ("full", "fp") else 2)
            x = ""
            if kind == "fp": c = np.linalg.norm(y[:, 2:4] * ck.get("osc", FP.OSC) + nz[:, :2], axis=1) * 100; x = " | 中心の残り 中央 %.1fcm 2cm 超 %d" % (np.median(c), int((c > 2).sum()))
            print("%s %s[%d] 見当 %dcm: 向き 中央 %.1f 度 15 度内 %.2f 25 度内 %.2f 25 度超 %d%s %s" % (nf.split("/")[-1][:-3], dn, len(e), s * 100, np.median(e), (e < 15).mean(), (e < 25).mean(), int((e >= 25).sum()), x, dict(collections.Counter(N[i] for i in np.where(e >= 25)[0]).most_common(5)) if s == .03 else ""), flush=True)
print("YAW_ERR_DONE")
