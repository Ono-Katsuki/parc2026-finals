#!/usr/bin/env python3
"""★ 11/20 切り出し版の向きの網(yaw_crop.py)が外した画を並べて見る。緑 = 本当の向き(画面の上)・赤 = 網の答え。
   usage: yc_show.py <c7 の dir> <物の正規表現> <網.pt> <出力.png> [並べる枚数 40] [all = 誤差の順に全体から等間隔]"""
import sys, json, glob, re, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import yaw_crop as YC
from PIL import Image, ImageDraw
d, rx, wt, out = sys.argv[1:5]; nshow = int(sys.argv[5]) if len(sys.argv) > 5 else 40; dev = "cuda" if torch.cuda.is_available() else "cpu"
H = torch.load(wt, map_location="cpu"); K = 1 if H["full"] else 2; m = YC.Head(no=4 if H["ctr"] else 2); m.load_state_dict(H["net"]); m.to(dev).eval(); enc = YC.Enc(dev)
v = YC.load(d, {}, rx); c, A = YC.proj(v["CM"], v["P"]); n = len(c); M = np.tile(np.eye(2), (n, 1, 1)); h = np.full(n, H["half"]); conds = []
for p in sorted(glob.glob(f"{d}/*.npz")):
    z = np.load(p, allow_pickle=True); me = json.loads(str(z["meta"])); nm = me.get("obj_name") or ""
    if not re.search(rx, nm) or me.get("yaw") is None or "obj" not in me["world"]: continue
    rc = me["pix_rowcol"]["obj"]
    if not (4 <= rc[0] < 124 and 4 <= rc[1] < 124 and me["pix_depth"]["obj"] > 0): continue
    conds.append(me["cond"])
x = torch.as_tensor(v["IM"], device=dev).permute(0, 3, 1, 2).float() / 255; cr = enc.crop(x, torch.as_tensor(c, device=dev, dtype=torch.float32), torch.as_tensor(h, device=dev, dtype=torch.float32), torch.as_tensor(M, device=dev, dtype=torch.float32))
with torch.no_grad(): y = m(enc.feat(cr)).cpu().numpy()
ph = np.arctan2(y[:, 1], y[:, 0]) / K; dt = np.einsum("nij,nj->ni", A, np.stack([np.cos(np.radians(v["Y"])), np.sin(np.radians(v["Y"]))], 1)); pt = np.arctan2(dt[:, 1], dt[:, 0])
wd = np.linalg.solve(A, np.stack([np.cos(ph), np.sin(ph)], 1)[:, :, None])[:, :, 0]; dd = np.radians(np.degrees(np.arctan2(wd[:, 1], wd[:, 0])) - v["Y"]) * K; e = np.degrees(np.abs(np.arctan2(np.sin(dd), np.cos(dd)))) / K
o = np.argsort(-e); o = o[np.linspace(0, n - 1, nshow).astype(int)] if (len(sys.argv) > 6 and sys.argv[6] == "all") else o[:nshow]; tiles = []
for i in o:
    im = Image.fromarray((cr[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
    for a_, col in ((pt[i], (0, 255, 0)), (ph[i], (255, 0, 0))): dr.line([112 - 60 * np.cos(a_), 112 - 60 * np.sin(a_), 112 + 60 * np.cos(a_), 112 + 60 * np.sin(a_)], fill=col, width=2)
    dr.text((3, 3), "%.0f" % e[i], fill=(255, 255, 0)); tiles.append(np.asarray(im)); print("%.0f" % e[i], v["N"][i][:50], conds[i])
W = 8; rows = [np.concatenate(tiles[k:k + W] + [np.zeros_like(tiles[0])] * (W - len(tiles[k:k + W])), 1) for k in range(0, len(tiles), W)]; Image.fromarray(np.concatenate(rows, 0)).save(out); print("25 度超", int((e >= 25).sum()), "/", n)
