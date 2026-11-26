#!/usr/bin/env python3
"""★ 11/18 Qwen の位置当ての学習例にノイズつきの写しを足す(sim なし)。根拠: ft20v はノイズありで掴む点 中央 2.5cm・3cm 以内 57%(無し 0.6cm・89%)、
   弱いのは 動き・ぼかし・ズーム(中央 2.7/3.3/4.3cm)。gt_view.py は 128 の画にそのまま noisy を掛けるので、ノイズ無しの例の画だけ差し替えれば同じ形式(正解の画素は不変)。
   usage: gt_nz.py <出力> <元の dir,...> [何本おき=3]   印 GTNZ_DONE"""
import sys, glob, json, random, numpy as np
from pathlib import Path
from PIL import Image
from libero.libero.envs import env_wrapper as W
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); st = int(sys.argv[3]) if len(sys.argv) > 3 else 3
F = [W.motion_blur, W.gaussian_blur, W.zoom_blur, W.fog, W.glass_blur]; r = random.Random(1118); n = k = 0; cnt = [0] * 5
for d in sys.argv[2].split(","):
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        if m.get("noise"): continue
        k += 1
        if k % st: continue
        nz = r.randint(1, 30) if r.random() < 0.75 else r.randint(31, 50); t = (nz - 1) // 10
        np.random.seed(k)
        try: o = np.asarray(F[t](Image.fromarray(np.asarray(z["image"], np.uint8)), severity=nz - 10 * t))
        except Exception: continue
        if o.shape[:2] != (128, 128): continue
        m["noise"] = nz
        np.savez_compressed(out / (Path(f).stem[:150] + f"_nz{nz}.npz"), image=np.clip(o, 0, 255).astype(np.uint8)[..., :3], cm=z["cm"], meta=json.dumps(m)); n += 1; cnt[t] += 1
print("GTNZ_DONE", n, "種類別", cnt)
