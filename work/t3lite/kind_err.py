"""★ 11/18 種類の網 kind4 の学習外の誤りを 1 枚ずつ出す(どの課題・掴み点が画のどこ・切り出しに何が写るか)。usage: kind_err.py <dir>"""
import sys, glob, json, collections, numpy as np, torch
sys.path.insert(0, "work/t3lite"); from kind_net2 import KindNet2, crop; from kind_net import label; from yaw_net import Enc, GMU, GSD
dev = "mps"; ck = torch.load("work/t3lite/kindd/kind4_s0.pt", map_location="cpu"); enc = Enc(ck["ref"], dev); m = KindNet2(ck["d"]).to(dev); m.load_state_dict(ck["net"]); m.eval(); rows = []; tot = collections.Counter()
for f in sorted(glob.glob(f"work/t3lite/{sys.argv[1]}/*.npz")):
    z = np.load(f, allow_pickle=True); me = json.loads(str(z["meta"])); n = me.get("obj_name"); rc = (me.get("pix_rowcol") or {}).get("obj"); w = me.get("world"); w = eval(w) if isinstance(w, str) else w
    if not n or rc is None or z["image"].shape != (128, 128, 3): continue
    im = np.asarray(z["image"], np.uint8); t = np.array(label(n)); g = torch.as_tensor((np.array(w["obj"], np.float32) - GMU) / GSD, device=dev)[None].float()
    with torch.no_grad(): y = m(enc(im[None]).float(), enc(crop(im, 127 - rc[0], rc[1])[None]).float(), g)[0].cpu().numpy()
    bad = [k for k, nm in ((1, "本"), (2, "モカ"), (3, "柄"), (4, "縁")) if (y[k] > 0) != bool(t[k])] + ([0] if abs(y[0] - t[0]) * 10 > 2 else []); tot[n] += 1
    if bad: rows.append((n, bad, [round(float(y[k]), 1) for k in bad], rc, me["task"][:70], me.get("view"), "外" if not (0 <= rc[0] < 128 and 0 <= rc[1] < 128) else ""))
for r in rows: print(r)
print("誤り", len(rows), "/", sum(tot.values()), {n: f"{sum(1 for r in rows if r[0] == n)}/{tot[n]}" for n in sorted({r[0] for r in rows})})
