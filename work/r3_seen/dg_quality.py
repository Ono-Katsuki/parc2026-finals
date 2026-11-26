#!/usr/bin/env python3
"""10/29 平均化 OFT で作ったデータ(r3gen/dgte_i<k>)を、π の学習に使う前に点検する。records/2026-10-29/r3_datagen.md「使う前の点検」。

  1. カテゴリ別の成功(非衝突)・衝突・step
  2. 滑らかさ(meta の jerk・sparc・path_len)を π の学習データ(mix_r3pa の成功 17,371 本)と並べる
  3. 行動 7 次元を π の学習データに対して z 化する(T3 で yaw 12.9σ が損失を独占した教訓)。
     平均の z・標準偏差の比・π の 1〜99% 区間の外に出る割合(同じ分布なら約 2%)
  4. 画像の抜き取り: 正面 ≠ 手首、真っ黒でない、枚数 = 状態 = 行動

usage: dg_quality.py <dgte_dir> <pi_ref_stats.json> [抜き取り本数]
  pi_ref_stats.json は Mac で mix_r3pa の成功エピソードから作る(mean/std/q01/q99/ep 中央値)
"""
import glob, io, json, os, random, sys, collections
import numpy as np

D, REF = sys.argv[1], json.load(open(sys.argv[2]))
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 24
mean_r, std_r, q01, q99 = (np.array(REF[k]) for k in ("mean", "std", "q01", "q99"))
DIM = ["x", "y", "z", "roll", "pitch", "yaw", "grip"]

fs = sorted(glob.glob(os.path.join(D, "*.npz")))
cat = collections.defaultdict(lambda: {"n": 0, "ok": 0, "col": 0, "steps": [], "jerk": [], "sparc": [], "path": []})
acts, bad = [], 0
for f in fs:
    try:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
    except Exception:
        bad += 1; continue
    for i, e in enumerate(m["episodes"]):
        c = cat[m["category"]]; c["n"] += 1; c["col"] += bool(e.get("collided"))
        if not (e.get("success") and not e.get("collided")):
            continue
        c["ok"] += 1; c["steps"].append(e["steps"])
        for k, key in (("jerk", "jerk"), ("sparc", "sparc"), ("path", "path_len")):
            if e.get(key) is not None: c[k].append(float(e[key]))
        acts.append(np.asarray(z[f"action_{i}"], dtype=np.float64))

print(f"== {D}: {len(fs)} ファイル(読めない {bad})")
print(f"{'カテゴリ':<22} {'本':>5} {'成功':>11} {'衝突':>4} | 成功の中央: step  jerk(π {REF['ep']['jerk']['median']:.0f})  sparc(π {REF['ep']['sparc']['median']:.2f})  path(π {REF['ep']['path_len']['median']:.2f})")
for k in sorted(cat):
    c = cat[k]; md = lambda v: float(np.median(v)) if v else float("nan")
    print(f"{k[:22]:<22} {c['n']:>5} {c['ok']:>5}({c['ok'] / max(c['n'], 1):.0%}) {c['col']:>4} | {md(c['steps']):>13.0f} {md(c['jerk']):>9.0f} {md(c['sparc']):>11.2f} {md(c['path']):>10.2f}")

A = np.concatenate(acts)
zm = (A.mean(0) - mean_r) / std_r
sr = A.std(0) / std_r
out = ((A < q01) | (A > q99)).mean(0)
print(f"\n== 行動 7 次元(成功 {len(acts)} 本・{len(A)} step)を π の学習データ(成功 {REF['n_ep']} 本)に対して")
print("  次元    平均の z   標準偏差の比   π の 1〜99% の外   |a| の 99.9%(π の |a| 最大)")
for d in range(7):
    print(f"  {DIM[d]:<6} {zm[d]:+9.2f} {sr[d]:12.2f} {out[d]:15.1%} {np.quantile(np.abs(A[:, d]), .999):14.3f}({REF['absmax'][d]:.3f})")
zz = np.abs((A - mean_r) / std_r)
print(f"  1 step でも |z|>5 を含む本: {sum(bool((np.abs((a - mean_r) / std_r) > 5).any()) for a in acts)} / {len(acts)}"
      f"(全 step の |z| 最大 {zz.max():.1f}、次元 {DIM[int(zz.max(0).argmax())]})")

# 画像の抜き取り
random.seed(0)
from PIL import Image
def frames(buf):
    b, i, out = bytes(buf), 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little"); out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out
probs = []
for f in random.sample(fs, min(NS, len(fs))):
    z = np.load(f, allow_pickle=True)
    fr, wr, st, ac = frames(z["front_0"]), frames(z["wrist_0"]), z["state_0"], z["action_0"]
    lens = (len(fr), len(wr), len(st), len(ac))
    idx = [0, len(fr) // 2, len(fr) - 1]
    F = [np.asarray(Image.open(io.BytesIO(fr[j])).convert("RGB"), dtype=np.float32) for j in idx]
    W = [np.asarray(Image.open(io.BytesIO(wr[j])).convert("RGB"), dtype=np.float32) for j in idx]
    diff = min(float(np.abs(a - b).mean()) for a, b in zip(F, W))
    bright = min(min(float(a.mean()) for a in F), min(float(b.mean()) for b in W))
    if len(set(lens[:2])) > 1 or not (lens[0] in (lens[2], lens[2] + 1)) or diff < 5 or bright < 5:
        probs.append((os.path.basename(f)[:60], lens, round(diff, 1), round(bright, 1)))
print(f"\n== 画像の抜き取り {min(NS, len(fs))} 本: 問題 {len(probs)} 本(正面と手首の差 < 5・明るさ < 5・枚数の不一致)")
for p in probs[:10]:
    print("  ", p)
