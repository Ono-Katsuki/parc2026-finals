#!/usr/bin/env python3
"""★ 10/30 夜 手本の後からの平滑化(ユーザーの採点は成功 × 滑らかさ)。記録 records/2026-10-30/r3x.md。
最短路の先生(ppd・mokad)の手本は手先の jerk が平均化 OFT の約 2.6 倍(中央 5.3 vs 2.0)。
→ 行動列の腕 6 次元を時間方向にガウスで均し(グリッパはそのまま)、同じ課題で再生して確かめる(collect_dpo の PARC_REPLAY = 成否・衝突・300 step・画像の撮り直しは普段どおり)。
ここでは再生の元(meta + action_0 だけの npz)と一覧を作る。回すのは r3_transplant.sh <名前>。
  usage: r3_smooth.py $P <名前> --src ppd_i0 mokad_i0 --sigma 2.5 [--limit N]
  出力: $P/r3gen/_smooth_src/<名前>/*.npz・$P/<名前>.json・.txt
"""
import argparse, glob, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("P"); ap.add_argument("name")
ap.add_argument("--src", nargs="+", required=True); ap.add_argument("--sigma", type=float, default=2.5)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--skip-dirs", nargs="*", default=[], help="ここ(r3gen の下)に滑らかにした成功がある課題は飛ばす(σ を下げて段々に試す)")
a = ap.parse_args()
P = Path(a.P); out = P / "r3gen/_smooth_src" / a.name; out.mkdir(parents=True, exist_ok=True)
r = int(np.ceil(3 * a.sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / a.sigma) ** 2); k /= k.sum()


def smooth(x):
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], 1)


def jerk(a6):
    return float(np.sqrt((np.diff(a6, n=3, axis=0) ** 2).mean()) / 0.05 ** 3) if len(a6) >= 4 else float("nan")


done = set()
for d in a.skip_dirs:
    for f in glob.glob(str(P / "r3gen" / d / "*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        if e.get("success") and not e.get("collided"):
            done.add(m["task_id"])
rep = {}; js = []
for g in a.src:
    for f in sorted(glob.glob(str(P / "r3gen" / g / "*.npz"))):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        if not e.get("success") or e.get("collided") or m["task_id"] in rep or m["task_id"] in done:
            continue
        act = np.asarray(z["action_0"], np.float32).copy()
        sm = act.copy(); sm[:, :6] = smooth(act[:, :6].astype(np.float64)).astype(np.float32)
        js.append((jerk(act[:, :6].astype(np.float64)), jerk(sm[:, :6].astype(np.float64))))
        dst = out / Path(f).name
        np.savez_compressed(dst, meta=json.dumps({"task_id": m["task_id"], "smooth_of": f"{g}/{Path(f).name}", "sigma": a.sigma}), action_0=sm)
        rep[m["task_id"]] = [str(dst), 0]
        if a.limit and len(rep) >= a.limit:
            break
    if a.limit and len(rep) >= a.limit:
        break
(P / f"{a.name}.json").write_text(json.dumps(rep)); (P / f"{a.name}.txt").write_text("\n".join(rep) + "\n")
j = np.array(js) if js else np.zeros((1, 2))
print(f"{len(rep)} 本 → {P / a.name}.json(行動の jerk 中央 {np.median(j[:, 0]):.0f} → {np.median(j[:, 1]):.0f}、σ={a.sigma})")
